"""We partition FI2 outcomes and resample CA2 thresholds at fixed FI2 scores."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "ss_overlap_followup_v1"
TABLES = HERE.parents[1] / "replay_outputs" / "tables"
sys.path.insert(0, str(HERE.parents[1] / "src"))

from ss_followup.common import read_json, sha256_file, write_json
from ss_followup import cuda_analysis
from prc_ss.manifests import TRANSFORMS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 20261218
REPLICATES = 2000
CHUNK = 256
RULES = ("J_s11", "I_s11", "R_LS", "J_s22", "I_s22", "J_s33", "I_s33")
GROUPS = ("G0", "G1", "G2", "G3")
FIELDS = ("n", "correct_pair", "correct_single", "empty", "wrong_pair", "wrong_single")


def tensor(data, dtype=None):
    return torch.as_tensor(data, dtype=dtype, device=DEVICE)


def wrong_scores(ids, score, id1, id2):
    if DEVICE == "cuda":
        return cuda_analysis.wrong_scores(ids, score, id1, id2)
    ids = tensor(ids)
    wrong = (ids >= 0) & (ids != id1[:, None]) & (ids != id2[:, None])
    return tensor(score, torch.float64).masked_fill(~wrong, -torch.inf).amax(1)


def outcomes(ids, id1, id2):
    if DEVICE == "cuda":
        return cuda_analysis.outcomes(ids, id1, id2)
    ids = tensor(ids)
    wrong = ((ids >= 0) & (ids != id1[:, None]) & (ids != id2[:, None])).any(1)
    truth = torch.stack((id1, id2), dim=1)
    full = (ids.sort(dim=1).values == truth.sort(dim=1).values).all(1)
    return {"full": full, "mis": wrong}


def gpu_status():
    if DEVICE == "cpu":
        return "GPU/VRAM unavailable: CPU statistics on archived predictions only"
    result = subprocess.run([
        "nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits"
    ], capture_output=True, text=True)
    if result.returncode:
        return f"GPU utilization unavailable, allocated VRAM {torch.cuda.memory_allocated() / 2 ** 20:.0f} MiB"
    line = result.stdout.strip().splitlines()[0]
    usage, used, total = (item.strip() for item in line.split(","))
    return f"GPU {usage}% VRAM {used}/{total} MiB"


def load_queries(split):
    folder, n = ("manifests", 40000) if split == "CA2" else ("sealed/queries", 50000)
    groups = {}
    for group in GROUPS:
        name = f"{split}_{group}"
        path = ARCHIVE / "data" / folder / f"queries_{name}.npz"
        with np.load(path, allow_pickle=False) as q:
            labels = {k: tensor(q[k]) for k in ("pair", "id1", "id2", "alpha", "t", "job_b")}
        if not torch.equal(labels["pair"], torch.arange(n, device=DEVICE)):
            raise ValueError(f"Expected one ordered row per source pair in {name}")
        groups[group] = labels
    return groups


def strata(labels):
    a = labels["alpha"]
    masks = {("all", "all", "all"): torch.ones_like(a, dtype=torch.bool)}
    alphas = {f"{r:.2f}": a == r for r in (0.20, 0.35, 0.50, 0.65, 0.80)}
    if (labels["job_b"] < 0).any():
        alphas["single"] = labels["job_b"] < 0
    transforms = {name: labels["t"] == i for i, name in enumerate(TRANSFORMS[:4])}
    if not (torch.stack(list(alphas.values())).sum(0) == 1).all():
        raise ValueError("Unexpected mixture weight")
    if not (torch.stack(list(transforms.values())).sum(0) == 1).all():
        raise ValueError("Unexpected transform")
    for name, mask in transforms.items():
        masks["processing", "all", name] = mask
    for r, mask in alphas.items():
        masks["ratio", r, "all"] = mask
        for name, trans in transforms.items():
            masks["cell", r, name] = mask & trans
    return list(masks), torch.stack(list(masks.values()))


def cp_upper(errors, n, tail):
    errors = errors[:, None]
    n = n[:, None].double()
    k = torch.arange(int(errors.max()) + 1, device=DEVICE, dtype=torch.float64)
    select = k <= errors
    logcoef = torch.lgamma(n + 1) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1)
    logcoef = logcoef.masked_fill(~select, -torch.inf)
    lo, hi = torch.zeros_like(n), torch.ones_like(n)
    target = tensor(tail, torch.float64).log()
    for _ in range(56):
        p = (lo + hi) / 2
        logcdf = torch.logsumexp(logcoef + k * p.log() + (n - k) * (-p).log1p(), dim=1, keepdim=True)
        lo, hi = torch.where(logcdf > target, p, lo), torch.where(logcdf > target, hi, p)
    return torch.where(errors == n, 1.0, (lo + hi) / 2).flatten()


def bootstrap_thresholds(scores):
    generator = torch.Generator(device=DEVICE).manual_seed(SEED)
    size = scores.shape[1]
    draws = []
    for start in range(0, REPLICATES, CHUNK):
        batch = min(CHUNK, REPLICATES - start)
        idx = torch.randint(size, (batch, size), device=DEVICE, generator=generator)
        second = scores[:, idx].topk(2, dim=-1).values[:, :, 1]
        draws.append(second.amax(dim=0))
    return torch.cat(draws)


def percentiles(x):
    q = tensor([.025, .5, .975], torch.float64)
    return torch.quantile(x.double(), q, interpolation="nearest").tolist()


def calibration(rule, ca, fi, qc, qf, tau):
    scores = torch.stack([
        wrong_scores(ca[g+"_ids"], ca[g+"_score"], qc[g]["id1"], qc[g]["id2"]) for g in GROUPS
    ])
    if scores.topk(2, dim=1).values[:, 1].max().item() != tau:
        raise ValueError(f"CA2 threshold mismatch for {rule}")
    draws = bootstrap_thresholds(scores)
    result = {"config": rule, "tau": tau, "finite_ca2_wrong": dict(zip(GROUPS, scores.isfinite().sum(1).tolist())),
              "nonfinite_draws": int((~draws.isfinite()).sum()), "tau_quantiles": percentiles(draws)}


    eligible = outcomes(fi["G2_ids"], qf["G2"]["id1"], qf["G2"]["id2"])["full"]
    weaker = tensor(fi["G2_score"], torch.float64).amin(1)[eligible].sort().values
    counts = len(weaker) - torch.searchsorted(weaker, draws, right=True)
    result["fi2_exact_count_quantiles"] = percentiles(counts)
    result["fi2_wrong_count_quantiles"] = {}
    for g in GROUPS:
        wrong = wrong_scores(fi[g+"_ids"], fi[g+"_score"], qf[g]["id1"], qf[g]["id2"]).sort().values
        num_wrong = len(wrong) - torch.searchsorted(wrong, draws, right=True)
        result["fi2_wrong_count_quantiles"][g] = percentiles(num_wrong)
    return result


def summarize(rule, group, fi, labels, cuts, tau, reference):
    ids = tensor(fi[group+"_ids"])
    scores = tensor(fi[group+"_score"], torch.float64)
    outputs = tensor(fi[group+"_out"])
    expected = torch.where((ids >= 0) & (scores > tau), ids, -1)
    if not torch.equal(outputs, expected):
        raise ValueError(f"Locked outputs mismatch for {rule}/{group}")
    size = (outputs >= 0).sum(1)
    wrong = outcomes(outputs, labels["id1"], labels["id2"])["mis"]
    correct_pair = (size == 2) & ~wrong
    events = torch.stack((torch.ones_like(wrong), correct_pair, (size == 1) & ~wrong,
                          size == 0, (size == 2) & wrong, (size == 1) & wrong))
    if not (events[1:].sum(0) == 1).all():
        raise ValueError("Final outcomes must be mutually exclusive and exhaustive")
    if int(wrong.sum()) != reference[group]["errors"]:
        raise ValueError(f"Expected published FAR count for {rule}/{group}")
    if group == "G2" and int(correct_pair.sum()) != reference["G2_full_recovery"]:
        raise ValueError(f"Expected published recovery count for {rule}")
    names, masks = cuts
    counts = (masks[:, None] & events[None]).sum(2)
    errors = counts[:, 4] + counts[:, 5]
    far = errors.double() / counts[:, 0]
    upper = cp_upper(errors, counts[:, 0], 0.05)
    rows = []
    for key, values, e, rate, bound in zip(names, counts.tolist(), errors.tolist(), far.tolist(), upper.tolist()):
        axis, alpha, transform = key
        rows.append({"config": rule, "group": group, "stratum": axis, "alpha": alpha, "processing": transform,
                     **dict(zip(FIELDS, values)), "far_errors": e, "far": rate, "far_upper95": bound})
    return rows


def pair_precision(records):
    rows = [dict(r) for r in records if r["group"] == "G2" and r["stratum"] == "all"]
    wrong = tensor([r["wrong_pair"] for r in rows])
    pairs = wrong + tensor([r["correct_pair"] for r in rows])
    lower = 1.0 - cp_upper(wrong, pairs, 0.025)
    upper = torch.ones_like(lower)
    positive = wrong > 0
    if positive.any():
        upper[positive] = 1.0 - cp_upper(wrong[positive] - 1, pairs[positive], 0.975)
    precision = 1.0 - wrong.double() / pairs
    for i, row in enumerate(rows):
        row.update(returned_pairs=int(pairs[i]), precision=float(precision[i]),
                   precision_lower95=float(lower[i]), precision_upper95=float(upper[i]))
    return rows


def save_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@torch.no_grad()
def main():
    from release_io import verify_inputs
    verify_inputs("SHA256SUMS")
    lock_path = ARCHIVE / "lock" / "evaluation_lock.json"
    lock = read_json(lock_path)
    qc, qf = load_queries("CA2"), load_queries("FI2")
    masks = {g: strata(qf[g]) for g in GROUPS}
    ca_dir = ARCHIVE / "calibration" / "predictions"
    fi_dir = ARCHIVE / "evaluation" / "predictions"
    ref = read_json(ARCHIVE / "evaluation" / "far_bounds.json")["configs"]
    records, stability = [], []
    progress = tqdm(RULES, desc="Post hoc CA2/FI2", unit="rule", ascii=True, ncols=100)
    for rule in progress:
        tau = lock["taus"][rule]
        ca_path, fi_path = ca_dir / f"CA2_{rule}.npz", fi_dir / f"FI2_{rule}.npz"
        with np.load(ca_path, allow_pickle=False) as ca, np.load(fi_path, allow_pickle=False) as fi:
            if float(fi["tau"]) != tau:
                raise ValueError(f"Locked threshold mismatch for {rule}")
            for g in GROUPS:
                records.extend(summarize(rule, g, fi, qf[g], masks[g], tau, ref[rule]))
            stability.append(calibration(rule, ca, fi, qc, qf, tau))
        progress.set_postfix_str(f"{rule} {gpu_status()}")
    TABLES.mkdir(parents=True, exist_ok=True)
    save_csv(TABLES / "fi2_strata.csv", records)
    save_csv(TABLES / "fi2_g2_outputs.csv", pair_precision(records))
    write_json(TABLES / "ca2_sensitivity.json", {
        "status": "Post hoc description only. Original thresholds and verdicts remain locked.",
        "evaluation_lock_sha256": sha256_file(lock_path),
        "portable_manifest_sha256": sha256_file(HERE.parents[1] / "SHA256SUMS"),
        "generator": f"PyTorch {torch.__version__} {DEVICE} randint, seed {SEED}, chunks of {CHUNK}",
        "units": "Counts or fractions. Every label group contributes one row per source pair. "
                 "Single-source G0/G1 queries are identified separately for ratio and cell strata.",
        "intervals": "FAR per query uses pointwise one-sided 95% Clopper-Pearson upper limits. "
                     "Precision uses two-sided 95% Clopper-Pearson intervals among returned pairs in G2. "
                     "Neither analysis is simultaneous. Original family decisions are independent of these summaries.",
        "resampling": f"{REPLICATES} ordinary bootstrap samples of 40000 CA2 pairs, sharing each draw across "
                      "groups and configurations. The replicate tau is the maximum of the four second-largest "
                      "wrong scores. FI2 scores are held fixed and compared strictly above each tau. "
                      "Nearest empirical 2.5th, 50th and 97.5th percentiles describe sensitivity only. "
                      "The resampled upper tail cannot cover scores beyond the observed maximum.",
        "rules": stability,
    })
    print(f"Tables saved to {TABLES}")


if __name__ == "__main__":
    if DEVICE == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    start = time.perf_counter()
    print("Started", datetime.now().isoformat(timespec="seconds"), gpu_status())
    try:
        main()
    finally:
        print("Ended", datetime.now().isoformat(timespec="seconds"),
              f"elapsed {time.perf_counter() - start:.2f}s", gpu_status())
