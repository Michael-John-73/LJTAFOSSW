"""One CA2-only calibration, followed by feature-only inference on the FI3 seal."""
from __future__ import annotations

import math
import numpy as np
import torch

from study import (B, REF, NEW, RAW, ALL, ORIGIN, SEEDS, JOINT, N, K, GROUPS, LOCK,
                   OUT, ROOT, DESIGN, V2CAL, ca_label, ca_file, weight, need,
                   progress, checked, read_json, sha256_file, sha256_json, freeze,
                   code_index, historical_index, validate_archive, read_lock)
from generation import PLAN, MANIFEST, SEAL, engine, check_seal
from hybrid_model import Hybrid, prepare
from hybrid_data import gpu, registry, r0, original_cutoffs, save_arrays
from hybrid_stats import wrong_scores
from prc_ss import judges, cands

PRED = OUT/"predictions"
PRED_INDEX = OUT/"predictions.json"


def validate_raw(ids, scores, n, name):
    need(ids.shape == (n,2) and scores.shape == (n,), f"{name} shape mismatch")
    need(bool(((ids >= -1) & (ids < 1024)).all()), f"{name} invalid ID")
    need(not bool(((ids[:,0] >= 0) & (ids[:,0] == ids[:,1])).any()), f"{name} duplicate ID")
    need(bool(scores.isfinite().all()), f"{name} nonfinite score")


@torch.no_grad()
def calibrate():
    # Only CA2 proposals enter the threshold calculation, never accepted FI2 outputs.
    old = read_json(V2CAL)["methods"]
    original = original_cutoffs()
    wrong = {m:{} for m in RAW}
    for g in progress.bar(GROUPS, desc="CA2 fixed proposals", unit="group"):
        with np.load(ca_label(g), allow_pickle=False) as labels:
            y = {k:gpu(labels[k], torch.long) for k in ("id1","id2","pair")}
        need(torch.equal(y["pair"], torch.arange(40000, device="cuda")), f"{g} row order")
        with np.load(ca_file(g), allow_pickle=False) as data:
            for m in RAW:
                name = m.replace("B_", "H1_")
                ids = gpu(data[name+"_ids"], torch.long)
                score = gpu(data[name+"_score"], torch.float64)
                inv = gpu(data[name+"_invalid"], torch.bool)
                validate_raw(ids, score, 40000, name)
                need(inv.shape == score.shape and not bool(inv.any()), f"{g}/{name} invalid CA2")
                wrong[m][g] = wrong_scores(dict(ids=ids, score=score, invalid=inv), y)
    policies = {}
    for policy in ALL:
        name = ORIGIN[policy]
        rows = wrong[name]
        matched = policy in B or policy in NEW
        rank8 = {g:float(v.topk(K+1).values[-1]) for g,v in rows.items()}
        tau = max(rank8.values()) if matched else float(original[name])
        need(math.isfinite(tau), f"No finite threshold for {policy}")
        if policy in RAW:
            need(tau == float(old[policy]["tau"]), f"Archive cutoff mismatch {policy}")
        passed = {g:int((v > tau).sum()) for g,v in rows.items()}
        if matched:
            need(max(passed.values()) <= K, f"CA2 error budget exceeded {policy}")
        policies[policy] = dict(source=name, tau=tau, ca2_false_returns=passed,
                                mode="matched_k7" if matched else "original_lock",
                                rank8=rank8 if matched else None)
    return policies


def runtime(lg):
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
                judge_batch=lg.judge_batch(), study=lg.cfg)


def lock(run, lg, plan):
    need(not SEAL.exists() and not PRED_INDEX.exists(), "Evaluation has already started")
    if LOCK.exists():
        if not (OUT/"lock_receipt.json").exists():
            need("latents" not in engine._parts(run), "Missing receipt after generation")
            freeze(OUT/"lock_receipt.json", {"sha256":sha256_file(LOCK)})
        return locked_settings(lg, plan)
    need(not (OUT/"lock_receipt.json").exists() and not (OUT/"data/latents").exists(),
         "Lock required before generation")
    files = historical_index()
    validate_archive(files)
    need(files == plan["archive"], "Inputs changed since planning")
    policies = calibrate()
    digest = freeze(LOCK, dict(design=DESIGN, code=code_index(), archive=files,
                               plan=sha256_file(PLAN), manifest=sha256_file(MANIFEST),
                               runtime=runtime(lg), policies=policies))
    freeze(OUT/"lock_receipt.json", {"sha256":digest})
    print("Locked B, original J/R0 and CA2-matched J/R0", digest)
    return policies


def locked_settings(lg, plan):
    data = read_lock()
    checked(PLAN, data["plan"])
    checked(MANIFEST, data["manifest"])
    need(data["archive"] == plan["archive"] and data["runtime"] == runtime(lg),
         "Runtime or planned inputs changed")
    need(set(data["policies"]) == set(ALL), "Expected eleven policies")
    return data["policies"]


def load_models(lg):
    models = {}
    for m in B:
        obj = Hybrid(1, False)
        state = torch.load(weight(m), weights_only=True, map_location="cpu")
        need(state["name"] == m.replace("B_", "H1_"), f"Wrong seed for {m}")
        obj.load_state_dict(state["weights"], strict=True)
        models[m] = obj.to("cuda:0").eval()
    for m in JOINT:
        obj = judges.build("J", lg.cfg["judges"])
        obj.load_state_dict(torch.load(weight(m), weights_only=True, map_location="cpu"), strict=True)
        models[m] = obj.to("cuda:0").eval()
    return models


@torch.no_grad()
def proposals(f, keys, models, jb):
    batch = DESIGN["batch"]
    need(f.shape == (N,48) and bool(f.isfinite().all()), "Invalid feature matrix")
    arrays = {}
    for name in RAW:
        arrays[name+"_ids"] = torch.empty((N,2), device="cuda", dtype=torch.int16)
        arrays[name+"_score"] = torch.empty(N, device="cuda", dtype=torch.float64)
    arrays["top1"] = torch.empty((N,2), device="cuda", dtype=torch.int16)
    for start in range(0, N, batch):
        sl = slice(start, start+batch)
        pack = prepare(f[sl], keys)
        need(not bool(pack["invalid"].any()), "Invalid least-squares candidate")
        arrays["top1"][sl] = pack["pairs"][:,0]
        for m in B:
            raw = models[m].propose(pack)
            need(not bool(raw["invalid"].any()), f"Invalid pair score in {m}")
            arrays[m+"_ids"][sl] = raw["ids"]
            arrays[m+"_score"][sl] = raw["score"]
        del pack
    for start in range(0, N, jb):
        sl = slice(start, start+jb)
        pack = cands.pack(f[sl], keys, 32)
        for m in JOINT:
            raw = models[m].propose(pack)
            need(torch.equal(raw["score"][:,0], raw["score"][:,1]), "J set score mismatch")
            arrays[m+"_ids"][sl] = raw["ids"]
            arrays[m+"_score"][sl] = raw["score"][:,0]
        del pack
    ids, score = r0(f, keys)
    arrays["R0_ids"], arrays["R0_score"] = ids.short(), score
    for m in RAW:
        validate_raw(arrays[m+"_ids"], arrays[m+"_score"], N, m)
    return arrays


def pred_path(g):
    return PRED/f"FI3_{g}.npz"


def check_predictions():
    obj = read_json(PRED_INDEX)
    checked(LOCK, obj["lock"])
    checked(SEAL, obj["seal"])
    need(set(obj["groups"]) == set(GROUPS), "Incomplete prediction index")
    for g in GROUPS:
        checked(pred_path(g), obj["groups"][g])


@torch.no_grad()
def predict(run, lg, settings):
    check_seal(run)
    if PRED_INDEX.exists():
        check_predictions()
        return
    PRED.mkdir(exist_ok=True)
    need(PRED.resolve() == PRED, "Unexpected prediction link")
    models, keys = load_models(lg), registry()
    stamps = {"lock":sha256_file(LOCK), "seal":sha256_file(SEAL)}
    hashes = {}
    for g in progress.bar(GROUPS, desc="FI3 frozen decisions", unit="group"):
        path = pred_path(g)
        marker = path.with_suffix(".json")
        if marker.exists():
            rec = read_json(marker)
            need(rec["inputs"] == stamps, "Prediction lock mismatch")
            checked(path, rec["sha256"])
        else:
            x = gpu(np.load(engine.feature_path(run, "FI3_"+g), allow_pickle=False), torch.float32)
            arrays = proposals(x, keys, models, lg.judge_batch())
            for policy, rule in settings.items():
                src = rule["source"]
                ok = arrays[src+"_score"] > rule["tau"]
                arrays[policy+"_out"] = arrays[src+"_ids"].masked_fill(~ok[:,None], -1)
            save_arrays(path, arrays)
            freeze(marker, dict(inputs=stamps, sha256=sha256_file(path)))
            del arrays, x
        hashes[g] = sha256_file(path)
    freeze(PRED_INDEX, dict(**stamps, groups=hashes))
