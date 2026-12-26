from __future__ import annotations

import numpy as np

from .stats import cp_upper


def true_sets(id1: np.ndarray, id2: np.ndarray) -> np.ndarray:
    return np.stack([id1, id2], 1)


def wrong_scores(ids: np.ndarray, score: np.ndarray, id1: np.ndarray, id2: np.ndarray) -> np.ndarray:
    valid = ids >= 0
    in_true = (ids == id1[:, None]) | (ids == id2[:, None])
    wrong = valid & ~in_true
    s = np.where(wrong, score.astype(np.float64), -np.inf)
    return s.max(1)


def select_tau(groups: dict[str, np.ndarray], max_err: int = 2) -> dict:
    per = {}
    for g, ws in groups.items():
        finite = np.sort(ws[np.isfinite(ws)])[::-1]
        per[g] = float(finite[max_err]) if len(finite) > max_err else float("-inf")
    tau = max(per.values())
    check = {g: int((ws > tau).sum()) for g, ws in groups.items()}
    assert all(v <= max_err for v in check.values())
    return {"tau": tau, "per_group_tau": per, "calib_errors": check}


def decide(ids: np.ndarray, score: np.ndarray, tau: float) -> np.ndarray:
    acc = (ids >= 0) & (score.astype(np.float64) > tau)
    return np.where(acc, ids, -1)


def outcomes(out: np.ndarray, id1: np.ndarray, id2: np.ndarray) -> dict[str, np.ndarray]:
    o = np.sort(out, 1)
    t = np.sort(true_sets(id1, id2), 1)
    full = (o == t).all(1)
    valid = out >= 0
    in_true = (out == id1[:, None]) | (out == id2[:, None])
    mis = (valid & ~in_true).any(1)
    return {"full": full, "mis": mis}


def misattribution_bounds(mis_by_group: dict[str, np.ndarray], delta: float, target: float) -> dict:
    res = {}
    for g, m in mis_by_group.items():
        k, n = int(m.sum()), int(len(m))
        u = cp_upper(k, n, delta)
        res[g] = {"errors": k, "n": n, "cp_upper": u, "ok": u <= target}
    res["all_ok"] = all(v["ok"] for k, v in res.items() if k != "all_ok")
    return res


def failure_breakdown(pre_ids: np.ndarray, out: np.ndarray, cand: np.ndarray | None,
                      id1: np.ndarray, id2: np.ndarray) -> dict:
    n = len(id1)
    full = outcomes(out, id1, id2)["full"]
    if cand is None:
        miss = np.zeros(n, bool)
    else:
        have1 = (id1 < 0) | (cand == id1[:, None]).any(1)
        have2 = (id2 < 0) | (cand == id2[:, None]).any(1)
        miss = ~(have1 & have2)
    pre_ok = outcomes(pre_ids, id1, id2)["full"]
    set_err = ~full & ~miss & ~pre_ok
    acc_fail = ~full & ~miss & pre_ok
    return {"n": n, "success": int(full.sum()), "candidate_miss": int((~full & miss).sum()),
            "set_error": int(set_err.sum()), "acceptance_fail": int(acc_fail.sum())}
