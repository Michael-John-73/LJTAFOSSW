"""Regenerate the four FI3 feature arrays from the original WIT rows and COCO images.

We repeat the published assignments. This is a new local reconstruction, not
another independent sample. The packaged S1 and S2 records remain read-only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import gzip
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parent
PIPELINE = ROOT / "pipeline"
RECIPE = ROOT / "regeneration"
KEYS = ROOT / "weights" / "keys.npy"
WORKFLOW = PIPELINE / "work_followup" / "hybrid_fi3_b_v1"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True, help="Local model tree and caches")
    p.add_argument("--wit-shard", type=Path, required=True, help="WIT v1 train.all-00001-of-00010.tsv.gz")
    p.add_argument("--coco-val", type=Path, required=True, help="COCO val2017 JPEG directory")
    p.add_argument("--out", type=Path, required=True, help="New scratch directory outside FI3")
    p.add_argument("--resume", action="store_true", help="Continue an interrupted local reconstruction")
    args = p.parse_args()
    for attr in ("data_root", "wit_shard", "coco_val"):
        setattr(args, attr, getattr(args, attr).resolve(strict=True))
    args.out = args.out.resolve()
    if args.out.is_relative_to(ROOT) or args.out.is_relative_to(args.coco_val):
        p.error("--out must be outside the release and COCO input tree")
    if args.resume:
        if not (args.out / "reconstruction.json").is_file():
            p.error("--resume requires an existing reconstruction.json from this program")
    elif args.out.exists():
        p.error("--out already exists. Use a new directory or --resume.")
    return args


@contextmanager
def writer(out):
    import msvcrt
    with (out / "writer.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("Another reconstruction is using the output directory") from error
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def sources(shard, gen):
    """We follow the one-based TSV record index after the header, not physical lines."""
    wanted = {}
    with (RECIPE / "wit_rows.csv").open(encoding="utf-8-sig", newline="") as f:
        for uid, entry in enumerate(csv.DictReader(f)):
            index = int(entry["row"])
            require(int(entry["uid"]) == uid and index > 0 and index not in wanted,
                    "Invalid WIT row map")
            wanted[index] = (uid, int(entry["seed"]))
    require(len(wanted) == 2 * gen.N, "Incomplete row map")
    records = [None] * len(wanted)
    csv.field_size_limit(64 * 1024 * 1024)
    with gzip.open(shard, "rt", encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        header = next(rows)
        require(header[6] == "caption_reference_description" and header[2] == "image_url",
                "Unexpected WIT schema")
        for i, row in enumerate(rows, 1):
            target = wanted.pop(i, None)
            if target is None:
                continue
            require(len(row) == len(header) and row[0] == "en", f"Unexpected WIT record {i}")
            uid, seed = target
            records[uid] = dict(
                dataset=gen.WIT, version="wit_v1", license="CC-BY-SA-3.0",
                source_id=row[2].strip(), caption_id=f"train-00001:{i}",
                caption=" ".join(row[6].split()), seed=seed, uid=uid,
                split="FI3", pair=uid // 2, side="ab"[uid % 2],
            )
            if not wanted:
                break
    require(not wanted, "Incomplete WIT shard")
    return records


def restore_tables(shard, gen):
    import numpy as np
    summary = gen.read_json(RECIPE / "summary.json")
    pairs = gen.load_npz(RECIPE / "pairs_FI3.npz")
    jobs = np.load(RECIPE / "decode_jobs.npy", allow_pickle=False)
    tables = {}
    for name in gen.NAMES:
        q = gen.load_npz(ROOT / "queries" / f"{name}.npz")
        require(len(q["pair"]) == gen.N, f"Wrong query count for {name}")
        tables[name] = q
    records = sources(shard, gen)

    def hashes(table):
        return {k: gen.sha256_array(v) for k, v in table.items()}

    calculated = dict(sources=gen.sha256_json(records), jobs=gen.sha256_array(jobs),
                      pair=hashes(pairs), queries={k: hashes(v) for k, v in tables.items()})
    for key, value in calculated.items():
        require(summary["hashes"][key] == value, f"Published FI3 recipe mismatch: {key}")
    require(gen.sha256_json(calculated) == summary["tables_sha"], "Changed FI3 table digest")
    require(summary["ranges"]["FI3"] == [0, 2 * gen.N], "Wrong FI3 range")
    require(jobs.shape == (summary["n_jobs"], 3) and np.all(jobs[:, 2] == 0)
            and np.all((0 <= jobs[:, 0]) & (jobs[:, 0] < 2 * gen.N))
            and np.all((-1 <= jobs[:, 1]) & (jobs[:, 1] < 1152)), "Invalid decode jobs")
    for col in ("source_id", "caption", "seed"):
        vals = {gen.engine.norm_text(r[col]) if col == "caption" else r[col] for r in records}
        require(len(vals) == len(records), f"Duplicate {col}")
    return dict(summary=summary, jobs=jobs, pairs={"FI3": pairs}, sources=records, tables=tables)



def coco_manifest(args, cfg, gen):
    split = {}
    seen = set()
    for name in ("train", "val"):
        text = (RECIPE / f"coco_{name}.txt").read_text(encoding="utf-8-sig")
        names = [line.strip() for line in text.splitlines() if line.strip()]
        require(len(names) == cfg["ss_official"][name + "_images"], "Unexpected COCO count")
        fingerprints = {}
        for filename in names:
            require(re.fullmatch(r"\d{12}\.jpg", filename) and filename not in seen,
                    f"Invalid COCO basename {filename}")
            seen.add(filename)
            fingerprints[filename] = gen.sha256_file(args.coco_val / filename)
        split[name] = fingerprints
    return split


def stage_coco(args, split, paths, gen):
    for name, files in split.items():
        folder = args.out / "coco" / name
        images = folder / "0"
        images.mkdir(parents=True, exist_ok=True)
        require({p.name for p in folder.iterdir()} == {"0"}, "Unexpected COCO class directory")
        require({p.name for p in images.iterdir()} <= set(files), "Unexpected COCO images in output")
        for filename, digest in files.items():
            target = images / filename
            require(target.resolve() == target, f"Unexpected link in {target}")
            if not target.exists() or gen.sha256_file(target) != digest:
                tmp = args.out / "staging.jpg"
                shutil.copyfile(args.coco_val / filename, tmp)
                require(gen.sha256_file(tmp) == digest, f"Changed source {filename}")
                tmp.replace(target)
        paths[f"ss_{name}_dir"] = str(folder)


def asset_manifest(paths, gen):
    repo = Path(paths["ss_repo"])
    snapshot = Path(paths["sd_diffusers"])
    items = [repo / "finetune_ldm_decoder.py", repo / "src/loss/losses/rgb_watson_vgg_trial0.pth",
             Path(paths["sd_ckpt"]), Path(paths["extractor"]), snapshot / "model_index.json"]
    items += list(repo.rglob("*.py"))
    items += [p for p in snapshot.rglob("*") if p.is_file()]
    return {str(p): gen.sha256_file(p) for p in sorted(set(items))}


def signature(args, gen, cfg):
    import torch
    from study import PROTOCOL
    from prc_ss import progress, ss_official, sd_gen
    for module in (progress, ss_official, sd_gen):
        require(Path(module.__file__).resolve().parent == PIPELINE / "cuda_adapters",
                f"Expected CUDA adapter {module.__name__}")
    tracked = [Path(__file__).resolve(), PROTOCOL, KEYS]
    tracked.extend(p for p in RECIPE.iterdir() if p.is_file())
    tracked.extend(PIPELINE.rglob("*.py"))
    tracked.extend((PIPELINE / "src" / "configs").glob("*.json"))
    print("Reading local model, image, recipe and source checksums", flush=True)
    return dict(
        purpose="FI3 regeneration from fixed assignments",
        out=str(args.out), data_root=str(args.data_root), coco_val=str(args.coco_val),
        wit_shard=str(args.wit_shard), wit_sha256=gen.sha256_file(args.wit_shard),
        files={p.relative_to(ROOT).as_posix(): gen.sha256_file(p) for p in sorted(set(tracked))},
        models=asset_manifest(cfg["paths"], gen), coco=coco_manifest(args, cfg, gen),
        torch=str(torch.__version__), cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
    )


def local_seal(run, gen, lock):
    """We bind the reconstructed features to the released assignments.

    The historical exclusion corpus is not part of the public record. We check
    the entire ordered source digest instead of selecting new sources or claiming
    an independent audit of the original exclusion pass.
    """
    import numpy as np
    engine = gen.engine
    engine._need_parts(run, "manifests", "latents", "decode", "features")
    summary = gen.read_json(engine.summary_path(run))
    require(gen.sha256_json(gen.read_json(engine.sources_path(run))) == summary["hashes"]["sources"],
            "Reconstructed source identities or ordering changed")
    sealed = {}
    for name in gen.NAMES:
        q = gen.load_npz(engine.query_path(run, name))
        for field in ("lat_a", "lat_b"):
            require(np.all((q[field] >= -1) & (q[field] < 2 * gen.N)), f"Bad {field} in {name}")
        path = engine.feature_path(run, name)
        f = np.load(path, mmap_mode="r", allow_pickle=False)
        require(f.shape == (gen.N, 48) and f.dtype == np.float32 and np.isfinite(f).all(),
                f"Invalid feature array for {name}")
        sealed[name] = dict(rows=gen.N, queries_sha256=gen.sha256_file(engine.query_path(run, name)),
                            features_sha256=gen.sha256_file(path))
    report = dict(kind="local FI3 feature reconstruction", inputs=gen.sha256_file(lock),
                  tables_sha=summary["tables_sha"], files=sealed,
                  parts=gen.sha256_file(run.dir / "data" / "parts.json"))
    gen.freeze(run.dir / "reconstruction_seal.json", report)
    dest = run.dir / "features"
    dest.mkdir(exist_ok=True)
    for name, item in sealed.items():
        path = dest / f"{name}.npy"
        if not path.exists():
            tmp = path.with_suffix(".npy.part")
            shutil.copyfile(engine.feature_path(run, name), tmp)
            gen.checked(tmp, item["features_sha256"])
            tmp.replace(path)
        gen.checked(path, item["features_sha256"])
    print("Regenerated FI3 features:", dest, flush=True)



def generate(args, gen):
    import numpy as np
    require(gen.OUT == args.out, "The FI3 pipeline must use the requested isolated output")
    run = gen.Run()
    lg = gen.legacy(args.data_root)
    paths = lg.cfg["paths"]
    package = signature(args, gen, lg.cfg)
    lock = args.out / "reconstruction.json"
    gen.freeze(lock, package)
    stage_coco(args, package["coco"], paths, gen)
    keys = np.load(KEYS, allow_pickle=False)
    require(keys.shape == (1152, 48) and np.isin(keys, [0, 1]).all(),
            "Generation requires the complete published binary keybook")
    lg.man = KEYS.parent
    paths["manifests"] = str(lg.man)
    paths["images"] = str(args.out / "data" / "key_png")
    engine = gen.engine
    plan_path = args.out / "reconstruction_plan.json"
    if plan_path.is_file():
        plan = gen.read_json(plan_path)
        require(plan["inputs"] == gen.sha256_file(lock), "Changed reconstruction input")
        engine._need_parts(run, "manifests")
        require(plan["manifest_outputs"] == engine._parts(run)["manifests"]["outputs"],
                "Changed manifests")
    else:
        print("Restoring the fixed WIT rows and FI3 query assignments", flush=True)
        inputs = restore_tables(args.wit_shard, gen)
        schedule = engine.KeySchedule(inputs["jobs"], inputs["tables"])
        storage = engine.storage_plan(run, lg, inputs, schedule)
        decoders = engine.decoder_plan(lg, inputs["jobs"])
        blockers = storage["blockers"] + decoders["blockers"]
        require(not blockers, " | ".join(blockers))
        gen.write_inputs(run, inputs)
        plan = dict(inputs=gen.sha256_file(lock), storage=storage, decoders=decoders,
                    tables_sha=inputs["summary"]["tables_sha"],
                    manifest_outputs=engine._parts(run)["manifests"]["outputs"])
        gen.freeze(plan_path, plan)
        del inputs, schedule
    print(f"Storage estimate with reserve: {plan['storage']['need_gb_with_margin']:.2f} GiB", flush=True)
    for stage in ("latents", "decode", "features"):
        print(f"Reconstruction: {stage}", flush=True)
        gen.progress.init("fi3_" + stage, run.dir / "logs", boundary=lambda: None)
        try:
            gen.generate(run, lg, plan, stage)
        finally:
            gen.progress.init("fi3_idle", None)
    local_seal(run, gen, lock)


def main():
    args = arguments()
    if os.name != "nt":
        raise SystemExit("The original FI3 CUDA generation stack requires Windows.")
    sys.dont_write_bytecode = True
    os.environ["FI3_OUTPUT"] = str(args.out)
    os.environ["HF_HOME"] = str(args.data_root / "hf_cache")
    os.environ["TORCH_HOME"] = str(args.data_root / "torch_cache")
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE",
                "PIP_NO_INDEX", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[key] = "1"
    sys.path.insert(0, str(WORKFLOW))
    import generation as gen
    import torch

    require(torch.cuda.is_available(), "CUDA is required for image generation")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True

    def offline(*args, **kwargs):
        raise RuntimeError("A required local Torch cache entry is missing")

    torch.hub.download_url_to_file = offline
    if not args.resume:
        args.out.mkdir(parents=True, exist_ok=False)
    with writer(args.out):
        generate(args, gen)


if __name__ == "__main__":
    main()
