"""We recompute the secondary Brier contrast from the saved pair-level losses."""
from argparse import ArgumentParser
from pathlib import Path
import json
import math

import numpy as np


def bootstrap_cuda(lb, le, contrast):
    """We replay the percentile interval and studentized test with the recorded CUDA seeds."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the bootstrap replay")
    base, ext = [torch.as_tensor(v, dtype=torch.float64, device="cuda") for v in (lb, le)]
    n = len(base)
    draws = contrast["bootstrap_replicates_requested"]
    rng_ci = torch.Generator(device="cuda").manual_seed(contrast["ci_seed"])
    rng_p = torch.Generator(device="cuda").manual_seed(contrast["p_seed"])
    d = base - ext
    centered = d - d.mean()
    t_observed = d.mean().abs() * math.sqrt(n) / d.std(unbiased=True)
    skills = []
    exceedances = 0
    for start in range(0, draws, 500):
        m = min(500, draws - start)
        rows = torch.randint(n, (m, n), generator=rng_ci, device="cuda")
        base_mean, ext_mean = base[rows].mean(1), ext[rows].mean(1)
        ok = base_mean > contrast["thresholds"]["loss_floor"]
        skills.append((1 - ext_mean / base_mean)[ok])
        rows = torch.randint(n, (m, n), generator=rng_p, device="cuda")
        sample = centered[rows]
        sd = sample.std(1, unbiased=True)
        t = torch.where(sd > 0, sample.mean(1) / (sd / math.sqrt(n)), 0.0)
        exceedances += int((t.abs() >= t_observed).sum())
    values = torch.cat(skills)
    ci = torch.quantile(values, values.new_tensor([.025, .975])).tolist()
    return ci, (1 + exceedances) / (draws + 1)


def main():
    parser = ArgumentParser()
    parser.add_argument("--bootstrap-cuda", action="store_true",
                        help="replay the 20,000 bootstrap replicates with PyTorch CUDA")
    args = parser.parse_args()
    data = Path(__file__).resolve().parent / "fi2a"
    contrast = json.loads((data / "summary.json").read_text(encoding="utf-8"))
    with np.load(data / "paired_losses.npz", allow_pickle=False) as z:
        lb, le = z["baseline"], z["expanded"]
    skill = 1 - le.mean() / lb.mean()
    expected = [contrast["L_B"], contrast["L_E"], contrast["skill"]]
    if not np.allclose([lb.mean(), le.mean(), skill], expected, rtol=1e-10, atol=1e-14):
        raise ValueError("The paired losses disagree with the recorded contrast")
    result = {"pairs": len(lb), "baseline_brier": lb.mean(), "expanded_brier": le.mean(),
              "relative_improvement": skill, "recorded_ci95": contrast["ci95"],
              "recorded_p": contrast["p_raw"]}
    if args.bootstrap_cuda:
        interval, p_value = bootstrap_cuda(lb, le, contrast)
        if not np.allclose(interval, contrast["ci95"], rtol=1e-9, atol=1e-10) or p_value != contrast["p_raw"]:
            raise ValueError("The bootstrap results disagree with the recorded contrast")
        result.update(replayed_ci95=interval, replayed_p=p_value)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
