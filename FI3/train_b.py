"""We fit new one-pair verifiers on the published training bank (CUDA only).

From the FI3 directory, after extracting Stable_Signature_review_inputs.zip:
    python train_b.py --bank-root ../review-inputs --out ../fresh-fits

We use the historical H1 checkpoint names because A and B share weights.
New fits require new CA2 proposals and calibration before evaluation. We
never use these fits in the frozen prediction replay or replace its weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE / "source"))
from hybrid_model import Hybrid, prepare
from hybrid_train import QUERY, STEPS, SUPPORT, TASKS, train
from prc_ss.cands import keys_pm

SEEDS = (11, 22, 33)
ROWS = 240_000
DEVICE = "cuda:0"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor(path, dtype):
    return torch.as_tensor(np.load(path, allow_pickle=False), device=DEVICE, dtype=dtype)


def inputs(root, bank_root):
    data = bank_root / "work" / "data"
    paths = {
        "keys": root / "weights" / "keys.npy",
        "features": data / "features" / "open" / "BANK.npy",
        "labels": data / "manifests" / "queries_BANK.npz",
    }
    for seed in SEEDS:
        paths[f"s{seed}"] = root / "training" / f"schedule_s{seed}.npy"
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def task_data(paths):
    with np.load(paths["labels"], allow_pickle=False) as labels:
        truth = {
            key: torch.as_tensor(labels[key], device=DEVICE,
                                 dtype=torch.float32 if key == "w1" else torch.long)
            for key in ("id1", "id2", "w1")
        }
    if any(v.shape != (ROWS,) for v in truth.values()):
        raise ValueError("Expected 240,000 entries per training label")
    schedules = {}
    for seed in SEEDS:
        path = paths[f"s{seed}"]
        arr = np.load(path, allow_pickle=False)
        if arr.shape != (STEPS, TASKS, SUPPORT + QUERY) or arr.dtype.kind not in "iu":
            raise ValueError(f"Invalid episodic schedule: {path}")
        index = torch.as_tensor(arr, device=DEVICE, dtype=torch.long)
        if not ((index >= 0) & (index < ROWS)).all():
            raise ValueError(f"Schedule index outside the training bank: {path}")
        schedules[seed] = index
    return truth, schedules


@torch.no_grad()
def cache_bank(paths, batch_size):
    bits = tensor(paths["keys"], torch.float32)[:1024]
    if bits.shape != (1024, 48) or not ((bits == 0) | (bits == 1)).all():
        raise ValueError("Expected the registered binary keys in the first 1,024 rows")
    keys = keys_pm(bits)
    features = tensor(paths["features"], torch.float32)
    if features.shape != (ROWS, 48):
        raise ValueError("Expected BANK.npy of shape (240000, 48)")
    bank = {}
    for start in range(0, ROWS, batch_size):
        block = slice(start, min(start + batch_size, ROWS))
        sample = prepare(features[block], keys)
        if not bank:
            bank = {k: v.new_empty((ROWS, *v.shape[1:])) for k, v in sample.items()}
        for k, v in sample.items():
            bank[k][block].copy_(v)
        if block.stop == ROWS or start // batch_size % 10 == 0:
            print(f"Training bank {block.stop:,}/{ROWS:,}", flush=True)
    if bank["invalid"].any():
        raise FloatingPointError("Nonfinite training examples. We retain the full denominator.")
    return bank


def progress(done, total, loss):
    if done == 3 or done % 250 == 0 or done == total:
        print(f"Update {done:,}/{total:,}   direct query loss {loss:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE, help="FI3 directory with keys and schedules")
    parser.add_argument("--bank-root", type=Path, required=True,
                        help="directory containing work/ from Stable_Signature_review_inputs.zip")
    parser.add_argument("--out", type=Path, required=True, help="new directory for independent fits")
    parser.add_argument("--batch-size", type=int, default=4096,
                        help="candidate preparation batch only, independent of the episodic schedule")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    out = args.out.resolve()
    if out.exists():
        parser.error("--out must be new. We keep all archived and earlier weights intact.")
    if not torch.cuda.is_available():
        parser.error("The original training procedure requires CUDA and CUDA graphs.")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    paths = inputs(args.root.resolve(), args.bank_root.resolve())
    metadata = {
        "scope": "Independent retraining only. New CA2 proposals and calibration required.",
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "candidate_batch_size": args.batch_size,
        "ratio_weight": 0.1,
        "inputs_sha256": {k: digest(p) for k, p in paths.items()},
        "fits": {},
    }
    out.mkdir(parents=True, exist_ok=False)
    folder = out / "models"
    folder.mkdir()
    print(metadata["gpu"], flush=True)
    bank = None
    for seed in SEEDS:
        name = f"H1_s{seed}"
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = Hybrid(k=1, mask_extra=False).to(DEVICE)
        if bank is None:
            bank = cache_bank(paths, args.batch_size)
            truth, schedules = task_data(paths)
        print(f"New fit {name}", flush=True)
        result = train(model, bank, truth, schedules[seed], progress)
        training = dict(result, seed=seed, variant="H1")
        checkpoint = folder / (name + ".pt")
        tmp = checkpoint.with_suffix(".pt.partial")
        torch.save(dict(name=name, weights=model.state_dict(), training=training), tmp)
        tmp.replace(checkpoint)
        metadata["fits"][name] = dict(training, sha256=digest(checkpoint))
        (out / "training.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        del model
    print(f"New checkpoints: {folder}. We have not calibrated these fits.", flush=True)


if __name__ == "__main__":
    main()
