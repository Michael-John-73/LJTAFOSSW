"""We replay the exploratory pair-only rule and recount both control comparisons."""
from pathlib import Path
import json

import numpy as np

from recount import BASE, GROUPS, upper, wrong


def pair_only(root, seed, threshold_record):
    """We apply the calibrated minimum-logit rule to the original independent proposals."""
    study = root / BASE
    limits = {}
    for group in GROUPS:
        with np.load(study / "data/manifests" / f"queries_CA2_{group}.npz", allow_pickle=False) as q:
            truth = np.column_stack((q["id1"], q["id2"]))
        with np.load(study / "calibration/predictions" / f"CA2_I_s{seed}.npz", allow_pickle=False) as p:
            ids, scores = p[group + "_ids"], p[group + "_score"].min(axis=1)
        bad = wrong(ids, truth).any(axis=1)
        limits[group] = float(np.partition(np.where(bad, scores, -np.inf), -2)[-2])
    cutoff = max(limits.values())
    if cutoff != threshold_record["tau"] or limits != threshold_record["per_group_tau"]:
        raise ValueError(f"CA2 threshold mismatch at seed {seed}")
    far, complete = {}, None
    with np.load(study / "evaluation/predictions" / f"FI2_I_s{seed}.npz", allow_pickle=False) as p:
        for group in GROUPS:
            with np.load(study / "data/sealed/queries" / f"queries_FI2_{group}.npz", allow_pickle=False) as q:
                truth = np.column_stack((q["id1"], q["id2"]))
            ids, scores = p[group + "_ids"], p[group + "_score"].min(axis=1)
            out = np.where((scores > cutoff)[:, None], ids, -1)
            far[group] = wrong(out, truth).any(axis=1)
            if group == "G2":
                complete = (np.sort(out, axis=1) == np.sort(truth, axis=1)).all(axis=1)
    return cutoff, far, complete


def main():
    root = Path(__file__).resolve().parent
    controls = root / "controls"
    h1 = json.loads((controls / "h1/results.json").read_text(encoding="utf-8"))
    c6 = json.loads((controls / "c6/results.json").read_text(encoding="utf-8"))
    lock = json.loads((controls / "c6/selection_lock.json").read_text(encoding="utf-8"))
    grid = json.loads((controls / "c6/development.json").read_text(encoding="utf-8"))
    selected = min((row for row in grid if row["eligible"]),
                   key=lambda row: (-row["dv_g2_exact"], row["penalty"]))
    if selected != lock["record"] or selected["penalty"] != c6["selected_penalty"]:
        raise ValueError("The saved C6-F lock disagrees with the development grid")
    results = {"h1": {}, "c6": {"locked_penalty": selected["penalty"]}}
    with (np.load(controls / "h1/paired_outcomes.npz", allow_pickle=False) as h,
          np.load(controls / "c6/fi2_outcomes.npz", allow_pickle=False) as c):
        for seed in (11, 22, 33):
            cutoff, new_far, complete = pair_only(root, seed, h1["thresholds"][str(seed)])
            if not np.array_equal(complete, h[f"s{seed}_I_pair_exact"]):
                raise ValueError(f"FI2 exact recovery mismatch at seed {seed}")
            for group in GROUPS:
                if not np.array_equal(new_far[group], h[f"s{seed}_{group}_I_pair_far"]):
                    raise ValueError(f"FI2 FAR mismatch at seed {seed}, {group}")
            h1_record = h1["seeds"][str(seed)]["J_vs_pair"]
            c6_record = c6["comparisons"][str(seed)]
            results["h1"][seed] = recount_pair(
                h[f"s{seed}_J_exact"], complete, h, f"s{seed}_{{}}_J_far",
                f"s{seed}_{{}}_I_pair_far", 116, h1_record["diff_pp"],
            )
            results["h1"][seed]["pair_only_cutoff"] = cutoff
            results["c6"][seed] = recount_pair(
                c[f"J_s{seed}_G2_exact"], c["R_LS_dev_G2_exact"], c, f"J_s{seed}_{{}}_far",
                "R_LS_dev_{}_far", 108, c6_record["gain_pp"],
            )
    print(json.dumps(results, indent=2))


def recount_pair(joint, baseline, archive, j_pattern, b_pattern, family, expected):
    n = len(joint)
    gain = 100 * (int(joint.sum()) - int(baseline.sum())) / n
    if not np.isclose(gain, expected, rtol=0, atol=1e-10):
        raise ValueError("The paired gain disagrees with the recorded effect")
    far = {}
    for label, pattern in (("joint", j_pattern), ("baseline", b_pattern)):
        errors = {group: int(archive[pattern.format(group)].sum()) for group in GROUPS}
        far[label] = {"errors": errors, "max_upper": upper(max(errors.values()), n, .05 / family)}
    return {"joint_recovered": int(joint.sum()), "baseline_recovered": int(baseline.sum()),
            "gain_pp": gain, "family": family, "far": far}


if __name__ == "__main__":
    main()
