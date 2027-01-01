"""Local FI2 data adapters. Only the new results directory is writable."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "work"
BASE = HERE.parent / "ss_overlap_followup_v1"
LS = HERE.parent / "c6f_lambda_dev_v1"
OUT = HERE / "results"
sys.path.insert(0, str(ROOT / "src"))
from prc_ss import cands, judges
from hybrid_model import prepare

SEEDS = (11, 22, 33)
VARIANTS = {"H1": (1, False), "H8_base": (8, True), "H8": (8, False)}
GROUPS = ("G0", "G1", "G2", "G3")
SIZES = {"BANK": 240000, "CA": 20000, "DV": 2000, "CA2": 40000, "FI2": 50000}
LEARNED = {f"{v}_s{s}": (v, s) for s in SEEDS for v in VARIANTS}
JOINT = [f"J_s{s}" for s in SEEDS]
ALL = [*LEARNED, *JOINT, *(f"J_pair_s{s}" for s in SEEDS), "R0"]
DEVICE = "cuda:0"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def serializable(x):
    if isinstance(x, dict):
        return {k: serializable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [serializable(v) for v in x]
    if isinstance(x, float) and x == -math.inf:
        return "-inf"
    return x


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(serializable(obj), ensure_ascii=False, indent=2,
                              allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_arrays(path, tensors):
    tmp = path.with_suffix(".npz.partial")
    with tmp.open("wb") as f:
        np.savez(f, **{k: v.detach().cpu().numpy() for k, v in tensors.items()})
    tmp.replace(path)


def gpu(array, dtype=None):
    return torch.as_tensor(array, device=DEVICE, dtype=dtype)


def locations(split, g=None):
    name = split if g is None else f"{split}_{g}"
    if split in ("BANK", "CA", "DV"):
        f, q = OLD / "data/features/open", OLD / "data/manifests"
    elif split == "CA2":
        f, q = BASE / "data/features", BASE / "data/manifests"
    elif split == "FI2":
        f, q = BASE / "data/sealed/features", BASE / "data/sealed/queries"
    else:
        raise ValueError(split)
    return f / (name + ".npy"), q / ("queries_" + name + ".npz")


def j_path(split, name):
    folder = {"CA2": "calibration", "FI2": "evaluation"}[split]
    return BASE / folder / "predictions" / f"{split}_{name}.npz"


def schedule_path(seed):
    return OLD / "models_judges" / f"schedule_s{seed}.npy"


def schedules():
    return {s: gpu(np.load(schedule_path(s), allow_pickle=False), torch.long) for s in SEEDS}


def inputs():
    # FI2 observations are opened only after the new settings and CA2 thresholds are frozen.
    files = [OLD / "data/manifests/keys.npy", *locations("BANK"),
             BASE / "lock/evaluation_lock.json", LS / "selection_lock.json",
             *(schedule_path(s) for s in SEEDS), *(j_path("CA2", m) for m in JOINT)]
    for split in ("CA", "DV", "CA2"):
        for g in GROUPS:
            files.extend(locations(split, g))
    files.extend([ROOT / "src/prc_ss/cands.py", ROOT / "src/prc_ss/judges.py",
                  ROOT / "src/ss_followup/cuda_analysis.py"])
    files.extend(sorted(HERE.glob("*.py")))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def original_cutoffs():
    j = read(BASE / "lock/evaluation_lock.json")["taus"]
    r = read(LS / "selection_lock.json")["record"]
    if float(r["penalty"]) != 0.0:
        raise ValueError("Expected the archived G2-selected zero penalty.")
    return {**{m: float(j[m]) for m in JOINT}, "R0": float(r["threshold"])}


def registry():
    k = np.load(OLD / "data/manifests/keys.npy", allow_pickle=False)[:1024]
    if k.shape != (1024, 48):
        raise ValueError("Expected a 1024 x 48 registry")
    return cands.keys_pm(gpu(k, torch.float32))


def features(split, g=None):
    file, _ = locations(split, g)
    x = gpu(np.load(file, allow_pickle=False), torch.float32)
    if x.shape != (SIZES[split], 48):
        raise ValueError(f"Unexpected input dimensions {file}: {tuple(x.shape)}")
    return x


def labels(split, g=None):
    _, file = locations(split, g)
    fields = ("id1", "id2", "w1") if split == "BANK" else ("id1", "id2", "pair", "t")
    with np.load(file, allow_pickle=False) as data:
        q = {k: gpu(data[k], torch.float32 if k == "w1" else torch.long) for k in fields}
    if any(v.shape != (SIZES[split],) for v in q.values()):
        raise ValueError(f"Unexpected label rows {file}")
    return q


def cached_inputs(features_gpu, keys, batch, progress=None):
    # Preallocate one compact CUDA cache. The 496-pair solver workspace is batch-local.
    n = len(features_gpu)
    result = {}
    for start in range(0, n, batch):
        sl = slice(start, min(start + batch, n))
        p = prepare(features_gpu[sl], keys)
        if not result:
            result = {k: v.new_empty((n, *v.shape[1:])) for k, v in p.items()}
        for k in p:
            result[k][sl].copy_(p[k])
        if progress:
            progress(sl.stop, n)
    return result


def r0(f, keys):
    # Match the original grid script's batch shape, set enumeration and tie handling.
    ids, scores = [], []
    for i in range(0, len(f), 4096):
        p = cands.pack(f[i:i+4096], keys, 32)
        o = judges.rule_ls(p, 0.0)
        ids.append(o["ids"])
        scores.append(o["score"][:, 0].double())
    return torch.cat(ids), torch.cat(scores)


def add_archived(split, g, features_gpu, keys, predictions):
    for s in SEEDS:
        name = f"J_s{s}"
        with np.load(j_path(split, name), allow_pickle=False) as d:
            ids = gpu(d[g + "_ids"], torch.long)
            score = gpu(d[g + "_score"], torch.float64)[:, 0]
            out = gpu(d[g + "_out"], torch.long) if split == "FI2" else None
        if ids.shape != (len(features_gpu), 2) or score.shape != (len(features_gpu),):
            raise ValueError(f"Unexpected {name} {split}/{g} predictions")
        if not torch.isfinite(score[ids.ge(0).any(1)]).all():
            raise ValueError(f"Non-finite archived {name} proposal")
        empty = torch.zeros_like(score, dtype=torch.bool)
        predictions[name] = dict(ids=ids, score=score, invalid=empty, archived=out)
        only = ids.masked_fill(~ids.ge(0).all(1, keepdim=True), -1)
        predictions[f"J_pair_s{s}"] = dict(ids=only, score=score, invalid=empty)
    ids, score = r0(features_gpu, keys)
    if not score.isfinite().all():
        raise ValueError("Non-finite R0 scores")
    predictions["R0"] = dict(ids=ids, score=score, invalid=torch.zeros_like(score, dtype=torch.bool))


@torch.no_grad()
def infer(split, group, keys, models, batch, progress):
    f = features(split, group)
    pack = cached_inputs(f, keys, batch)
    predictions = {}
    for i, (name, model) in enumerate(models.items(), 1):
        rows = []
        for a in range(0, len(f), batch):
            rows.append(model.propose({k: v[a:a+batch] for k, v in pack.items()}))
        pred = {k: torch.cat([r[k] for r in rows]) for k in ("ids", "score", "invalid")}
        pred["score"] = pred["score"].double()
        predictions[name] = pred
        progress(i, len(models))
    if split in ("CA2", "FI2"):
        add_archived(split, group, f, keys, predictions)
    return predictions, pack["idx"], pack["pairs"]


def accept(pred, tau):
    if pred.get("archived") is not None:
        return pred["archived"]
    ok = ~pred["invalid"] & pred["score"].isfinite() & (pred["score"] > tau)
    return pred["ids"].masked_fill(~ok[:, None], -1)


def save_predictions(split, group, preds, idx, pairs, path, taus=None):
    arrays = {"top32": idx.short(), "top8_pairs": pairs.short()}
    for name, pred in preds.items():
        arrays[name + "_ids"] = pred["ids"].short()
        arrays[name + "_score"] = pred["score"]
        arrays[name + "_invalid"] = pred["invalid"]
        if taus is not None:
            arrays[name + "_out"] = accept(pred, taus[name]).short()
    save_arrays(path / f"{split}_{group}.npz", arrays)
