"""We reconstruct the 36 rows of Supplementary Table S5 from the stored FI2 decisions."""
import csv
from pathlib import Path
import numpy as np
import torch

from release_io import ROOT, verify_inputs

BASE = ROOT / "work_followup/ss_overlap_followup_v1"
SEEDS = (11, 22, 33)
CONDITIONS = ("none", "jpeg80", "jpeg50", "resize05")
HEADER = ("processing", "n", "seed", "comparator", "lambda", "joint_exact", "comparator_exact",
          "joint_only", "comparator_only", "difference_pp", "pointwise_lower95_pp", "pointwise_upper95_pp")


def read_columns(path, *fields):
    with np.load(path, allow_pickle=False) as data:
        return tuple(torch.as_tensor(data[field], device="cuda", dtype=torch.long) for field in fields)


def exact(rule, target):
    (out,) = read_columns(BASE / "evaluation/predictions" / f"FI2_{rule}.npz", "G2_out")
    return (out.sort(dim=1).values == target).all(dim=1)


def rows():
    pair, first, second, processing = read_columns(
        BASE / "data/sealed/queries/queries_FI2_G2.npz", "pair", "id1", "id2", "t")
    ids, hits = read_columns(ROOT / "controls/c6/fi2_outcomes.npz", "G2_pair", "R_LS_dev_G2_exact")
    if not torch.equal(pair, ids) or pair.numel() != 50000 or pair.unique().numel() != 50000:
        raise ValueError("Unaligned FI2 pair IDs")
    target = torch.stack([first, second], dim=1).sort(dim=1).values
    locked = exact("R_LS", target)
    contrasts = []
    for seed in SEEDS:
        joint = exact(f"J_s{seed}", target)
        independent = exact(f"I_s{seed}", target)
        for name, penalty, baseline in (("I", "", independent), ("locked_LS", "0.20", locked),
                                        ("G2_selected_LS", "0", hits.bool())):
            contrasts.append((seed, name, penalty, joint, baseline))
    for t, condition in enumerate(CONDITIONS):
        mask = processing == t
        n = int(mask.sum())
        diffs = torch.stack([a[mask].long() - b[mask].long() for _, _, _, a, b in contrasts])
        generator = torch.Generator(device="cuda").manual_seed(20261218 + t)
        samples = []
        for _ in range(50):
            draw = torch.randint(n, (400, n), device="cuda", generator=generator)
            samples.append(torch.stack([col[draw].sum(1) for col in diffs], dim=1))
        q = torch.tensor([0.025, 0.975], device="cuda", dtype=torch.float64)
        intervals = torch.quantile(torch.cat(samples).double() * 100 / n, q, dim=0, interpolation="linear")
        for k, (seed, name, penalty, a, b) in enumerate(contrasts):
            u, v = int((diffs[k] == 1).sum()), int((diffs[k] == -1).sum())
            ci = [f"{float(x):.6f}" for x in intervals[:, k]] if u + v else ["", ""]
            yield [condition, n, seed, name, penalty, int(a[mask].sum()), int(b[mask].sum()),
                   u, v, f"{100 * (u - v) / n:.6f}", *ci]


if __name__ == "__main__":
    verify_inputs("SHA256SUMS")
    destination = ROOT / "replay_outputs/tables/fi2_processing_contrasts.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    results = list(rows())
    with destination.open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(results)
    print(destination)
