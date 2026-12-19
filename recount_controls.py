"""We recount the exploratory paired controls from their saved query outcomes."""
from pathlib import Path
import json

import numpy as np

from recount import upper


def main():
    root = Path(__file__).resolve().parent / "controls"
    scenarios = (("h1", "paired_outcomes.npz", 116), ("c6", "fi2_outcomes.npz", 108))
    results = {}
    for name, filename, family in scenarios:
        info = json.loads((root / name / "results.json").read_text(encoding="utf-8"))
        runs = {}
        with np.load(root / name / filename, allow_pickle=False) as z:
            for seed in (11, 22, 33):
                if name == "h1":
                    a, b = z[f"s{seed}_J_exact"], z[f"s{seed}_I_pair_exact"]
                    j, other = f"s{seed}_{{}}_J_far", f"s{seed}_{{}}_I_pair_far"
                    expected = info["seeds"][str(seed)]["J_vs_pair"]["diff_pp"]
                else:
                    a, b = z[f"J_s{seed}_G2_exact"], z["R_LS_dev_G2_exact"]
                    j, other = f"J_s{seed}_{{}}_far", "R_LS_dev_{}_far"
                    expected = info["comparisons"][str(seed)]["gain_pp"]
                by_group = []
                for prefix in (j, other):
                    errors = {g: int(z[prefix.format(g)].sum()) for g in ("G0", "G1", "G2", "G3")}
                    by_group.append({"counts": errors, "max_far_upper": upper(max(errors.values()), len(a), .05 / family)})
                gain = 100 * (int(a.sum()) - int(b.sum())) / len(a)
                if not np.isclose(gain, expected, rtol=0, atol=1e-10):
                    raise ValueError(f"Unexpected gain for {name}, seed {seed}")
                runs[seed] = {"joint_recovered": int(a.sum()), "baseline_recovered": int(b.sum()),
                              "gain_pp": gain, "far_joint_and_baseline": by_group}
        if name == "c6":
            lock = json.loads((root / name / "selection_lock.json").read_text(encoding="utf-8"))
            grid = json.loads((root / name / "development.json").read_text(encoding="utf-8"))
            selected = min((item for item in grid if item["eligible"]),
                           key=lambda item: (-item["dv_g2_exact"], item["penalty"]))
            if selected != lock["record"]:
                raise ValueError("The saved lock disagrees with the development grid")
            runs["locked_penalty"] = selected["penalty"]
        results[name] = runs
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
