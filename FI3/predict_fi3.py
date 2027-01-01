"""We calibrate on CA2 and reconstruct all eleven policies from frozen FI3 features.

We extract S1 and S2 together, then run from FI3/:
    python predict_fi3.py --root . --out ../fi3-replay --device cuda
We use the original CUDA batches of 4096 for B/R0 and 8192 for J. For smaller
GPUs we can reduce --batch-size and --judge-batch-size independently. CPU replay
uses --device cpu and batches of 128. Floating-point differences can affect ties.
We reserve FI3 labels for the separate analysis step. We never read archived
FI3 predictions or results as inputs to inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE / "source"))
from hybrid_model import Hybrid, prepare
from prc_ss import cands, judges


GROUPS = ("G0", "G1", "G2", "G3")
SEEDS = (11, 22, 33)
B = tuple(f"B_s{s}" for s in SEEDS)
J = tuple(f"J_s{s}" for s in SEEDS)
PREVIOUS = (*J, "R0")
RAW = (*B, *PREVIOUS)
POLICIES = (*RAW, *(f"{m}_k7" for m in PREVIOUS))
N = 45_000
CA_N = 40_000
K = 7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def design_record(root):
    record = json.loads((root / "design.json").read_text(encoding="utf-8-sig"))
    design = record["design"]
    ca = design["calibration"]
    require(design["n"] == N and tuple(design["groups"]) == GROUPS
            and tuple(design["seeds"]) == SEEDS, "Unexpected FI3 sample")
    require(ca["split"] == "CA2" and ca["per_group"] == CA_N and ca["k"] == K,
            "Unexpected CA2 specification")
    require(set(record["policies"]) == set(POLICIES), "Expected eleven fixed policies")
    receipt = json.loads((root / "lock_receipt.json").read_text(encoding="utf-8-sig"))
    require(record["original_lock_sha256"] == receipt["sha256"], "Lock identity mismatch")
    return record


def validate(ids, scores, n, name):
    require(ids.shape == (n, 2) and scores.shape == (n,), f"{name}: invalid shape")
    require(((ids >= -1) & (ids < 1024)).all(), f"{name}: invalid ID")
    require(not ((ids[:, 0] >= 0) & (ids[:, 0] == ids[:, 1])).any(), f"{name}: duplicate ID")
    require(scores.isfinite().all(), f"{name}: nonfinite score")


def calibrate(root, fixed, device):
    """We use the archived original cutoffs and derive the matched cutoffs from CA2."""
    wrong = {m: {} for m in RAW}
    for group in GROUPS:
        with np.load(root / "calibration" / f"CA2_{group}.npz", allow_pickle=False) as ca:
            indexes = torch.as_tensor(ca["pair"], device=device, dtype=torch.long)
            require(torch.equal(indexes, torch.arange(CA_N, device=device)), group + ": CA2 row order")
            a, b = (torch.as_tensor(ca[key], device=device, dtype=torch.long) for key in ("id1", "id2"))
            require(a.shape == b.shape == (CA_N,), group + ": invalid CA2 labels")
            for m in RAW:
                ids = torch.as_tensor(ca[m + "_ids"], device=device, dtype=torch.long)
                scores = torch.as_tensor(ca[m + "_score"], device=device, dtype=torch.float64)
                validate(ids, scores, CA_N, group + "/" + m)
                bad = ((ids >= 0) & (ids != a[:, None]) & (ids != b[:, None])).any(1)
                wrong[m][group] = scores.masked_fill(~bad, -torch.inf)
    policies = {}
    for policy in POLICIES:
        source = policy.removesuffix("_k7")
        rows = wrong[source]
        matched = policy not in PREVIOUS
        rank = {g: float(x.topk(K + 1).values[-1]) for g, x in rows.items()} if matched else None
        tau = max(rank.values()) if matched else float(fixed[policy]["tau"])
        require(math.isfinite(tau), f"{policy}: nonfinite cutoff")
        counts = {g: int((x > tau).sum()) for g, x in rows.items()}
        require(max(counts.values()) <= (K if matched else 1), f"{policy}: CA2 allowance exceeded")
        policies[policy] = dict(source=source, tau=tau, ca2_false_returns=counts,
                                mode="matched_k7" if matched else "original_lock", rank8=rank)
        require(policies[policy] == fixed[policy], f"{policy}: CA2 calibration differs from the lock")
        print(f"{policy}: cutoff {tau!r}, CA2 false returns {counts}", flush=True)
    return policies


def models_and_registry(root, device):
    weights = root / "weights"
    bits = np.load(weights / "keys.npy", allow_pickle=False)[:1024]
    require(bits.shape == (1024, 48), "Expected 1,024 registered 48-bit keys")
    registry = torch.as_tensor(bits, device=device, dtype=torch.float32)
    require(((registry == 0) | (registry == 1)).all(), "Nonbinary key")
    models = {}
    paths = [weights / "keys.npy"]
    for m in (*B, *J):
        name = m.replace("B_", "H1_")
        path = weights / (name + ".pt")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if m in B:
            model = Hybrid(k=1, mask_extra=False)
            require(state["name"] == name, f"{m}: unexpected checkpoint")
            state = state["weights"]
        else:
            model = judges.JointJudge(width=128, out=64, pair_hidden=128,
                                      ratio=True, ratio_hidden=32, L=32)
        model.load_state_dict(state, strict=True)
        models[m] = model.to(device).eval()
        paths.append(path)
    return models, cands.keys_pm(registry), {p.name: sha256(p) for p in paths}


def infer_group(features, keys, models, policies, batch_size, judge_batch_size):
    require(features.shape == (N, 48) and features.isfinite().all(), "Invalid FI3 features")
    device = features.device
    ids = {m: torch.empty((N, 2), dtype=torch.int16, device=device) for m in RAW}
    scores = {m: torch.empty(N, dtype=torch.float64, device=device) for m in RAW}
    top1 = torch.empty_like(ids["R0"])

    for start in range(0, N, batch_size):
        block = slice(start, start + batch_size)
        pack = prepare(features[block], keys)
        require(not pack["invalid"].any(), "Invalid least-squares candidate")
        top1[block] = pack["pairs"][:, 0]
        for m in B:
            raw = models[m].propose(pack)
            require(not raw["invalid"].any(), f"{m}: invalid pair score")
            ids[m][block] = raw["ids"]
            scores[m][block] = raw["score"]
        del pack
        # We retain R0's own set enumeration and tie handling.
        margin = judges.rule_ls(cands.pack(features[block], keys, 32), 0.0)
        ids["R0"][block] = margin["ids"]
        scores["R0"][block] = margin["score"][:, 0]

    for start in range(0, N, judge_batch_size):
        block = slice(start, start + judge_batch_size)
        pack = cands.pack(features[block], keys, 32)
        for m in J:
            raw = models[m].propose(pack)
            require(torch.equal(raw["score"][:, 0], raw["score"][:, 1]), f"{m}: set score mismatch")
            ids[m][block] = raw["ids"]
            scores[m][block] = raw["score"][:, 0]
        del pack

    arrays = {}
    for m in RAW:
        validate(ids[m], scores[m], N, m)
        arrays[m + "_ids"] = ids[m]
        arrays[m + "_score"] = scores[m]
    arrays["top1"] = top1
    for policy, rule in policies.items():
        source = rule["source"]
        passed = scores[source] > rule["tau"]
        arrays[policy + "_out"] = ids[source].masked_fill(~passed[:, None], -1)
    return {k: v.cpu().numpy() for k, v in arrays.items()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE, help="FI3 directory containing S1 and S2")
    parser.add_argument("--out", type=Path, required=True, help="new replay directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, help="B and R0 inference batch")
    parser.add_argument("--judge-batch-size", type=int, help="J inference batch, independent of --batch-size")
    parser.add_argument("--features", type=Path, help="Directory with four reconstructed FI3 feature arrays")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. CPU replay requires --device cpu.")
    device = torch.device(args.device)
    root, out = args.root.resolve(), args.out.resolve()
    if out.exists():
        parser.error("--out must name a new directory to preserve previous records")
    record = design_record(root)
    batch = args.batch_size
    if batch is None:
        batch = int(record["design"]["batch"]) if device.type == "cuda" else 128
    judge_batch = args.judge_batch_size
    if judge_batch is None:
        judge_batch = 8192 if device.type == "cuda" else 128
    if min(batch, judge_batch) < 1:
        parser.error("Batch sizes must be positive")
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    runtime = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                   device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                   batch_size=batch, judge_batch_size=judge_batch)
    print(runtime, flush=True)
    files = {g: (args.features or root / "features") / f"FI3_{g}.npy" for g in GROUPS}
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing feature array {path}. S2 contains the FI3/features directory.")
    policies = calibrate(root, record["policies"], device)
    models, keys, weights = models_and_registry(root, device)
    out.mkdir(parents=True, exist_ok=False)
    pred_dir = out / "predictions"
    pred_dir.mkdir()
    write_json(out / "calibration.json", policies)
    index = dict(lock=record["original_lock_sha256"], runtime=runtime, weights=weights,
                 calibration_sha256=sha256(out / "calibration.json"), features={}, groups={})
    for i, (group, path) in enumerate(files.items(), 1):
        print(f"[{i}/{len(GROUPS)}] {group}: {N:,} queries", flush=True)
        index["features"][group] = sha256(path)
        x = torch.as_tensor(np.load(path, allow_pickle=False), device=device, dtype=torch.float32)
        arrays = infer_group(x, keys, models, policies, batch, judge_batch)
        result = pred_dir / f"FI3_{group}.npz"
        np.savez(result, **arrays)
        index["groups"][group] = sha256(result)
        del arrays, x
    write_json(out / "predictions.json", index)
    print(f"Predictions complete: {out}", flush=True)


if __name__ == "__main__":
    main()
