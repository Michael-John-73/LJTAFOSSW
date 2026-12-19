"""We recount the locked CA2 and FI2 evaluations from the numerical records."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import math
import numpy as np

BASE = "work_followup/ss_overlap_followup_v1/"
GROUPS = ("G0", "G1", "G2", "G3")
KEY = ("J_s11", "I_s11", "R_LS", "J_s22", "I_s22", "J_s33", "I_s33")
CATEGORIES = ("full", "candidate_miss", "set_error", "acceptance_fail")


def require(ok, label):
    if not ok:
        raise ValueError("Mismatch in " + label)


def wrong(ids, truth):
    return (ids >= 0) & (ids != truth[:, :1]) & (ids != truth[:, 1:])


def upper(k, n, delta):
    """We invert the binomial lower tail to obtain the one-sided upper bound."""
    lo, hi = 0., 1.
    for _ in range(64):
        p = (lo + hi) / 2
        term = math.exp(n * math.log1p(-p))
        cumulative = term
        for j in range(k):
            term *= (n - j) * p / ((j + 1) * (1 - p))
            cumulative += term
        if cumulative > delta:
            lo = p
        else:
            hi = p
    return hi


def recount(read):
    entries = read("SHA256SUMS").decode().splitlines()
    for line in entries:
        digest, name = line.split("  ", 1)
        require(sha256(read(name)).hexdigest() == digest, name)
    def data(name):
        return json.loads(read(BASE + name + ".json"))
    def arrays(name):
        return np.load(BytesIO(read(BASE + name + ".npz")), allow_pickle=False)
    lock = data("lock/evaluation_lock")
    calibration = data("calibration/thresholds")
    far = data("evaluation/far_bounds")
    paired = data("evaluation/contrasts")["contrasts"]
    diag = data("evaluation/diagnostics")["A3"]
    require(far["family_size"] == 104 and far["delta"] == 0.05 / 104, "FAR family")
    truth = {}
    for split, folder, n in (("CA2", "manifests", 40000), ("FI2", "sealed/queries", 50000)):
        for g in GROUPS:
            with arrays(f"data/{folder}/queries_{split}_{g}") as q:
                require(np.array_equal(q["pair"], np.arange(n)), split + g + " row order")
                truth[split, g] = np.sort(np.column_stack((q["id1"], q["id2"])), 1)
    target = truth["FI2", "G2"]
    with arrays("evaluation/predictions/FI2_J_s11") as z:
        c = z["G2_cand"]
        require(c.shape == (len(target), 32), "G2 shortlist")
        retained = (c == target[:, :1]).any(1) & (c == target[:, 1:]).any(1)
    counts, stages, transitions, family_limits = {}, {}, {}, []
    for rule, tau in lock["taus"].items():
        ref = far["configs"][rule]
        with arrays("calibration/predictions/CA2_" + rule) as ca:
            limits = []
            for g in GROUPS:
                bad = wrong(ca[g + "_ids"], truth["CA2", g])
                r = np.where(bad, ca[g + "_score"], -np.inf).max(1)
                limits.append(float(np.partition(r, -2)[-2]))
                require(int((r > tau).sum()) == calibration["configs"][rule]["calib_errors"][g],
                        "CA2 errors " + rule + g)
            require(max(limits) == tau == calibration["configs"][rule]["tau"], "CA2 tau " + rule)
        errors = {}
        with arrays("evaluation/predictions/FI2_" + rule) as fi:
            require(float(fi["tau"]) == tau, rule + " threshold")
            for g in GROUPS:
                ids, scores, out = (fi[g + k] for k in ("_ids", "_score", "_out"))
                require(np.array_equal(np.where((ids >= 0) & (scores > tau), ids, -1), out),
                        rule + g + " strict acceptance")
                n = len(out)
                k = errors[g] = int(wrong(out, truth["FI2", g]).any(1).sum())
                bound = upper(k, n, far["delta"])
                require(k == ref[g]["errors"] and n == ref[g]["n"] and
                        abs(bound - ref[g]["cp_upper"]) < 1e-12, rule + g + " FAR")
                if ref["family_member"]:
                    family_limits.append(bound)
                if g == "G2":
                    pre = (np.sort(ids, 1) == target).all(1)
                    final = (np.sort(out, 1) == target).all(1)
                    require(int(final.sum()) == ref["G2_full_recovery"], rule + " G2")
                    if rule in KEY:
                        require(not (pre & ~retained).any() and not (final & ~pre).any(), rule)
                        stage = np.select([final, ~retained, ~pre], [0, 1, 2], default=3)
                        stages[rule] = stage
                        freq = dict(zip(CATEGORIES, np.bincount(stage, minlength=4).tolist()))
                        require(freq == diag["per_config"][rule]["counts"], rule + " failures")
                        counts[rule] = dict(G2_proposed=int(pre.sum()), G2=freq, errors=errors)
    require(len(family_limits) == far["family_size"], "number of simultaneous bounds")
    for label in ("H1-F", "C6-F"):
        ref = paired[label]
        a, b = ref["experimental"], ref["control"]
        x, y = stages[a], stages[b]
        matrix = np.bincount(x * 4 + y, minlength=16).reshape(4, 4)
        require(matrix.tolist() == diag["transitions"][label]["table"], label + " transitions")
        cells = dict(both_success=int(matrix[0, 0]), experimental_only=int(matrix[0, 1:].sum()),
                     control_only=int(matrix[1:, 0].sum()), both_fail=int(matrix[1:, 1:].sum()))
        require(cells == ref["table_2x2"], label + " paired cells")
        net = cells["experimental_only"] - cells["control_only"]
        proposals = counts[a]["G2_proposed"] - counts[b]["G2_proposed"]
        saved = int((y == 3).sum() - (x == 3).sum())
        require(proposals + saved == net and abs(net / len(x) - ref["diff"]) < 1e-12,
                label + " accounting")
        transitions[label] = dict(control=b, stage_table=matrix.tolist(), paired=cells,
                                  net=net, proposals=proposals, fewer_losses=saved,
                                  gain_pp=round(100 * net / len(x), 6))
    return dict(verified_files=len(entries), calibrated_rules=len(lock["taus"]),
                simultaneous_bounds=len(family_limits), worst_upper=max(family_limits),
                all_within_target=max(family_limits) <= far["target"], G2_n=len(target),
                G2_shortlist_included=int(retained.sum()), stages=CATEGORIES,
                primary_and_repeats=counts, comparisons=transitions)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    print(json.dumps(recount(lambda name: (root / name).read_bytes()), indent=2))
