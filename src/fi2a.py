"""We evaluate the secondary Brier contrast on the reused FI2 pairs."""
from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from prc_ss import progress
from ss_followup import data as D
from ss_followup.common import (
    Blocked, Run, SRC, derived_seed, load_npz, read_json, sha256_array,
    sha256_file, sha256_json, stage, write_json,
)
from ss_followup.evaluate import lock_path, verify_lock
from ss_followup.legacy import Legacy

ROOT = SRC.parent
SOURCE = "ss_overlap_followup_v1"
STUDY = "fi2_h2_a_v1"
NAME = "FI2A"
N, C = 50_000, 38
DECODE, EXTRACT = 6, 12
SPAN = (80_000, 180_000)
GIB = 1024 ** 3
OUTPUTS = ("predictions_FI2A_J.npz", "rows_FI2A.npz", "evaluation.json", "report.md")


def require(ok, message):
    if not ok:
        raise Blocked(message)


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise Blocked("FI2A requires local model files and caches. Network downloads are disabled.")


def locked_parent(parent, lg):
    for st in ("score", "score-h2", "report"):
        require(parent.status(st) == "COMPLETE", f"Source run is not complete: {st}")
    parent.require("design", "make-data", "lock", "lock-explainer")
    lock = verify_lock(parent, lg)
    hd = parent.dir / "h2"
    ep = parent.dir / "lock" / "explainer_lock.json"
    ex = read_json(ep)
    require(ex["eligible"] and ex["judge"] == "J_s11" and
            ex["judge_model_sha"] == lock["models"]["J_s11"] and
            ex["tau"] == lock["taus"]["J_s11"] and
            ex["evaluation_lock_sha"] == sha256_file(lock_path(parent)) and
            ex["fit_sha"] == sha256_file(hd / "explainer_fit.json") and
            ex["development_sha"] == sha256_file(hd / "development.json") and
            ex["coefficients_sha"] == sha256_json(read_json(hd / "explainer_fit.json")),
            "The frozen H2d2 fit, judge, threshold or parent lock is inconsistent")
    require(lg.M == 1024 and lg.L == 32 and parent.cfg["seeds"]["primary_model_seed"] == 11,
            "Unexpected registry, candidate count or judge")
    require(parent.cfg["splits"]["FI2"] == N, "Expected 50,000 FI2 pairs")
    idx = read_json(parent.dir / "data" / "data_index.json")
    seal = read_json(parent.dir / "data" / "seal_index.json")
    info = read_json(idx["summary"]["path"])
    require(tuple(info["ranges"]["FI2"]) == SPAN and info["tables_sha"] == lock["tables_sha"],
            "FI2 source allocation differs from the locked run")
    return lock, ex, idx, seal


def source_file(idx, part, path):
    rec = idx["parts"][part]
    require(rec["status"] == "COMPLETE" and rec["outputs"].get(str(path)) == sha256_file(path),
            f"Source artifact missing or different from the locked data index: {path}")


def fi2_grid(parent, lg, seal):
    proto = parent.protocol()
    conds = proto["h2_conditions"]
    grid = [(t, i / 20) for t in ("jpeg35", "resize05_jpeg50") for i in range(1, 20)]
    require(len(conds) == C and sha256_json(conds) == proto["h2_conditions_sha"] and
            all(j == c["cond_id"] and t == c["T"] and abs(a - c["alpha"]) < 1e-7
                for j, (c, (t, a)) in enumerate(zip(conds, grid))),
            "Expected the original ordered 19 x 2 H2 grid")
    pairs = load_npz(seal["files"]["pairs_FI2"]["path"])
    seq = np.arange(N, dtype=np.int32)
    u = SPAN[0] + 2 * seq
    require(np.array_equal(pairs["pair"], seq) and np.array_equal(pairs["uid_a"], u)
            and np.array_equal(pairs["uid_b"], u + 1), "FI2 pair ordering/UID mismatch")
    keys = np.column_stack((pairs["ka"], pairs["kb"]))
    require(keys.shape == (N, 2) and np.all((keys >= 0) & (keys < lg.M))
            and np.all(keys[:, 0] != keys[:, 1]), "FI2 requires two distinct registered keys")


    jobs = D.Jobs()
    table = D.grid_table(parent.cfg, proto, "FI2", SPAN[0], keys, jobs)
    jobs = jobs.array()
    require(len(jobs) == 2*N and len(table["pair"]) == N*C, "Unexpected FI2A table size")
    schedule = D.KeySchedule(jobs, {NAME: table})
    return jobs, table, schedule


def open_latents(parent, idx):
    folder = parent.dir / "data" / "latents"
    meta = folder / "blocks.json"
    source_file(idx, "latents", meta)
    lp = folder / "latents.npy"
    require(Path(idx["parts"]["latents"]["latents_file"]) == lp, "Latent file path mismatch")
    lat = np.load(lp, mmap_mode="r", allow_pickle=False)
    done = np.load(folder / "latents.done.npy", mmap_mode="r", allow_pickle=False)
    require(lat.shape == (228000, 4, 64, 64) and lat.dtype == np.float32 and
            done.shape == (len(lat),) and done.dtype == bool and done[slice(*SPAN)].all(),
            "Source FI2 latent array is incomplete")
    size = int(parent.cfg["data"]["latent_block"])
    blocks = read_json(meta)
    required = range(SPAN[0] // size, (SPAN[1] - 1) // size + 1)
    for k in progress.bar(required, desc="FI2 latent blocks", unit="block"):
        rec = blocks[str(k)]
        lo, hi = k * size, min(len(lat), (k + 1) * size)
        require(rec["rows"] == [lo, hi] and sha256_array(lat[lo:hi]) == rec["output_sha"],
                f"Source FI2 latent block {k} differs from its original record")
    return lat


def freeze(run, parent, lock, ex, idx, seal, jobs, table, schedule, scratch):
    from ss_followup.gpu_transforms import BACKEND

    require(idx["transform_backend"] == BACKEND, "CUDA transform backend differs from parent")
    parent_steps = parent.dir / "data" / "decode" / "key_steps.json"
    source_file(idx, "decode", parent_steps)
    seed = parent.cfg["seeds"]["bootstrap"]
    plan = {
        "id": STUDY, "source": SOURCE, "role": "secondary reuse of FI2 under H2 conditions",
        "formal_claim_update": False, "source_uid_half_open": SPAN,
        "parent_lock_sha": ex["evaluation_lock_sha"],
        "explainer_lock_sha": sha256_file(parent.dir / "lock" / "explainer_lock.json"),
        "source_data_index_sha": lock["data_index_sha"],
        "pair_sha": seal["files"]["pairs_FI2"]["sha256"],
        "fit_sha": ex["fit_sha"], "judge": ex["judge"], "tau": ex["tau"],
        "pair_count": N, "queries": N*C, "conditions": parent.protocol()["h2_conditions"],
        "order": "cond * 50000 + pair", "decodes": len(jobs), "new_latents": 0,
        "jobs_sha": sha256_array(jobs), "table_sha": {k: sha256_array(v) for k, v in table.items()},
        "batch": {"decode": DECODE, "features": EXTRACT}, "backend": BACKEND,
        "keys": len(schedule.keys) - 1, "peak_pngs": schedule.peak_pngs,
        "scratch_root": str(scratch),
        "h2": parent.cfg["h2f"], "unit": "source pair, mean of 38 rows",
        "contrast": ["B", "B_rho_eps"], "raw_two_sided_alpha": 0.05,
        "seeds": {k: derived_seed(seed, "FI2A", k) for k in ("skill", "studentized")},
        "code": {f: sha256_file(SRC / f) for f in ("fi2a.py", "fi2a_score.py")},
    }
    path = run.dir / "plan.json"
    if path.exists():
        require(sha256_json(read_json(path)) == sha256_json(plan),
                "FI2A inputs or code changed after the plan was frozen")
    else:
        require(not (run.dir / "data" / "decode" / "key_steps.json").exists(),
                "An existing journal cannot be adopted without its original plan")
        write_json(path, plan)
    progress.log(f"FI2 50,000 pairs x 38 = 1,900,000 queries. "
                 f"{len(jobs):,} decodes, {plan['keys']} registered keys, zero new latents")
    return sha256_file(path)


def continue_features(run, lg, jobs, table, schedule, lat, plan_sha, root):
    import torch
    from prc_ss import ss_official
    from ss_followup.gpu_transforms import CudaJpeg, cuda_vq_image

    journal = run.dir / "data" / "decode" / "key_steps.json"
    active = journal.with_name("active_step.json")
    checkpoint = journal.with_name("active_decoder.pt")
    for folder in (journal.parent, run.dir / "data" / "features"):
        require(folder.resolve() == folder.absolute() and folder.resolve().is_relative_to(run.dir),
                f"Unexpected FI2A output path {folder}")
        folder.mkdir(parents=True, exist_ok=True)
    require(root.resolve() == root.absolute(), f"Unexpected scratch path {root}")
    root.mkdir(parents=True, exist_ok=True)
    fp = D.feature_path(run, NAME)
    spec = {"plan_sha": plan_sha, "decode_batch": DECODE}
    if not journal.exists():
        require(not any(p.exists() for p in (fp, active, checkpoint)),
                "Scratch files without the FI2A journal")
        write_json(journal, {"inputs": spec, "feature_batch": EXTRACT, "steps": []})
    state = read_json(journal)
    require(state["inputs"] == spec and state["feature_batch"] == EXTRACT,
            "FI2A checkpoint inputs changed")
    steps = state["steps"]
    completed = len(steps)
    require([s["key"] for s in steps] == schedule.keys[:completed],
            "Invalid FI2A checkpoint key order")
    if active.exists():
        part = read_json(active)
        if part["index"] == completed:
            require(completed < len(schedule.keys) and part["key"] == schedule.keys[completed],
                    "Active key is out of order")
            dec = part["decode"].get(str(part["key"]), {})
            if dec.get("blocks") and "record" not in dec:
                require(checkpoint.is_file(), "Partial decode lacks its active weights")
            for name, rec in part["features"].items():
                require(name == NAME and 0 <= rec["units"] <= len(schedule.queries[NAME][completed])
                        and rec["rows"] == C * rec["units"], "Partial feature count mismatch")
        else:
            require(completed and part["index"] == completed - 1 and part["key"] == steps[-1]["key"],
                    "Invalid partial journal")
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        key = saved["key"]
        del saved
        if completed and key == steps[-1]["key"]:
            checkpoint.unlink()
        else:
            require(active.is_file() and completed < len(schedule.keys) and
                    key == schedule.keys[completed], "Unexpected active decoder checkpoint")
    if completed:

        D._release_images(root, jobs, schedule.release[completed - 1])
    if not fp.exists():
        require(not steps and not active.exists(), "Missing committed FI2A features")
        feat = np.lib.format.open_memmap(fp, mode="w+", dtype=np.float32, shape=(N*C, 48))
    else:
        feat = np.lib.format.open_memmap(fp, mode="r+")
    require(feat.shape == (N*C, 48) and feat.dtype == np.float32, "Feature layout mismatch")
    ranges = {NAME: SPAN}
    for ix, rec in enumerate(steps):
        rows = D._scheduled_feature_rows(NAME, schedule.queries[NAME][ix], ranges, C)
        require(rec["feature_rows"] == len(rows) and
                (not len(rows) or rec["feature_sha"].get(NAME) == sha256_array(feat[rows])),
                f"FI2A saved features differ at key step {ix}")

    if completed < len(schedule.keys):

        occupied = sum(p.stat().st_size for p in root.rglob("*.png"))
        png_budget = max(0, (schedule.peak_pngs + 1) * (D.PNG_RAW_BYTES + 65536) - occupied)
        scratch_free = shutil.disk_usage(root).free
        output_free = shutil.disk_usage(run.dir).free
        if root.drive.casefold() == run.dir.drive.casefold():
            need = png_budget + 3 * GIB
            progress.log(f"Scratch and output allowance {need/GIB:.1f} GiB, free {output_free/GIB:.1f} GiB")
            require(output_free >= need, "Insufficient disk space for temporary PNGs and outputs")
        else:
            scratch_need = png_budget + GIB
            progress.log(f"Scratch {root}: {scratch_need/GIB:.1f} GiB needed, {scratch_free/GIB:.1f} GiB free")
            progress.log(f"Outputs {run.dir.drive}: 3.0 GiB allowance, {output_free/GIB:.1f} GiB free")
            require(scratch_free >= scratch_need and output_free >= 3 * GIB,
                    "Insufficient space on the FI2A scratch or output drive")
        for item in ("ss_repo", "ss_train_dir", "ss_val_dir", "sd_ckpt", "extractor"):
            require(Path(lg.cfg["paths"][item]).exists(), f"Missing local asset: {item}")
        dev = torch.device("cuda")
        torch.backends.cudnn.deterministic = True
        size = lg.cfg["ss_official"]["img_size"]
        official = ss_official.Official(lg.cfg, dev, root / "training", cuda_optimizer=True,
                                        vq_transform=lambda image: cuda_vq_image(image, size, dev))
        ext = ss_official.Extractor(lg.cfg, dev)
        progress.log(f"Resuming at {completed}/{len(schedule.keys)} committed steps, "
                     f"decode batch {DECODE}, feature batch {EXTRACT}")

        with CudaJpeg(dev) as jpeg:
            ok = D._execute_key_schedule(
                run, official, ext, lg, lg.keys01(), jobs, lat, root, DECODE,
                checkpoint, schedule, journal, state, {NAME: table}, {NAME: feat},
                ranges, C, jpeg, EXTRACT, D.TimeSlice(float("inf")))
        require(ok, "FI2A extraction interrupted")
    elif active.exists():

        active.unlink()
    feat.flush()
    require(len(steps) == len(schedule.keys) and sum(s["feature_rows"] for s in steps) == N*C
            and sum(r["n_decodes"] for s in steps for r in s["decode"]) == 2*N,
            "FI2A has not completed all source pairs")
    return fp, journal


def decoder_record(parent, journal, dest):
    def sha_map(path):
        return {r["key"]: r["decoder_sha256"] for s in read_json(path)["steps"] for r in s["decode"]
                if 0 <= r["key"] < 1024}
    previous = sha_map(parent.dir / "data" / "decode" / "key_steps.json")
    current = sha_map(journal)
    changed = sorted(key for key, digest in current.items() if previous.get(key) != digest)
    path = write_json(dest / "decoder_provenance.json", {
        "registered_keys_used": len(current), "matching_sha256": len(current) - len(changed),
        "different_or_missing_keys": changed, "exact_reproduction": not changed})
    if changed:
        progress.log(f"WARNING: {len(changed)} regenerated decoder hashes differ. "
                     "Report as regenerated under the same seeds, not identical weights.")
    return path, len(changed)


def run_study(run, parent, scratch):
    import torch
    from fi2a_score import score

    lg = Legacy()
    progress.log("Opening the original locks and FI2 assignment for secondary analysis")
    lock, ex, idx, seal = locked_parent(parent, lg)
    jobs, table, schedule = fi2_grid(parent, lg, seal)
    plan_sha = freeze(run, parent, lock, ex, idx, seal, jobs, table, schedule, scratch)
    D._limit_cuda_allocator()
    progress.log(f"CUDA {torch.cuda.get_device_name()} | VRAM "
                 f"{torch.cuda.get_device_properties(0).total_memory/GIB:.1f} GiB")
    dest = run.d("results")
    if run.status("extract") == "COMPLETE":
        run.verify_outputs("extract")
        progress.log("FI2A features already committed. Continuing with the fixed models.")
        fp = D.feature_path(run, NAME)
        provenance = dest / "decoder_provenance.json"
        changes = len(read_json(provenance)["different_or_missing_keys"])
    else:
        lat = open_latents(parent, idx)
        fp, journal = continue_features(run, lg, jobs, table, schedule, lat, plan_sha, scratch)
        del lat
        provenance, changes = decoder_record(parent, journal, dest)
        run.set_status("extract", "COMPLETE", [run.dir / "plan.json", journal, fp, provenance],
                       pairs=N, rows=N*C, images=2*N)
    gc.collect()
    torch.cuda.empty_cache()
    progress.log("Scoring the full FI2A grid with locked J_s11 and H2d2 coefficients")
    feat = np.load(fp, mmap_mode="r", allow_pickle=False)
    score(parent, lg, dest, feat, table, lock)
    from ss_followup.common import write_text
    report = dest / "report.md"
    notice = (f"기존 기록과 가중치 해시가 다르거나 원본 해시가 없는 키가 {changes}개입니다. "
              "해당 키는 같은 설정으로 다시 생성한 복호기로 해석합니다."
              if changes else "사용한 등록 키의 복호기 가중치 해시가 기존 기록과 일치했습니다.")
    write_text(report, report.read_text(encoding="utf-8").rstrip()
               + "\n\n## 복호기 재생성 기록\n\n" + notice + "\n")
    files = [dest / name for name in OUTPUTS]
    require(all(f.is_file() for f in files), "Missing FI2A result file")
    run.set_status("fi2a", "COMPLETE", [*files, provenance, run.dir / "plan.json"],
                   pairs=N, rows=N*C, formal_claim_update=False)
    progress.log(f"FI2A COMPLETE | {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true", required=True,
                        help="Run the FI2 secondary analysis continuously, resuming if interrupted")
    parser.add_argument("--local-scratch", action="store_true",
                        help="Temporary PNG storage in the local application data directory")
    args = parser.parse_args()
    sys.addaudithook(offline)
    parent, run = Run(str(ROOT), SOURCE), Run(str(ROOT), STUDY)
    scratch = run.dir / "data" / "key_png"
    if args.local_scratch:
        scratch = Path(os.environ["LOCALAPPDATA"]) / "Temp" / "PRC_Neural_Reliability" / STUDY / "key_png"
    require(scratch.is_absolute() and scratch.resolve() == scratch.absolute(),
            f"Unexpected scratch path {scratch}")
    if not (run.dir / "plan.json").exists():
        require(not scratch.exists() or not any(scratch.iterdir()),
                f"Existing scratch contents without a FI2A plan: {scratch}")
    require(run.dir.resolve() == run.dir.absolute() and run.dir.resolve() != parent.dir.resolve(),
            "Unsafe FI2A output path")
    for name in ("data", "results", "state", "logs"):
        folder = run.dir / name
        require(folder.resolve() == folder.absolute(), f"Redirected output path: {folder}")
    if run.status("fi2a") == "COMPLETE":
        print(f"FI2A already COMPLETE | {run.dir / 'results' / 'report.md'}", flush=True)
        return
    run.d("state")
    unlimited = D.TimeSlice(float("inf"))
    with stage(run, "fi2a", "FI2 / H2 secondary analysis", boundary=unlimited.check):
        if run.status("fi2a") == "COMPLETE":
            return
        started = time.monotonic()
        run.set_status("fi2a", "PLANNED", note="Active FI2 secondary analysis", pid=os.getpid())
        try:
            run_study(run, parent, scratch)
        finally:
            progress.log(f"Elapsed this invocation: {(time.monotonic() - started)/3600:.3f} h")


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    main()
