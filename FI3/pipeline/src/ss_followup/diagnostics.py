"""A1–A3 metrics (spec §3). Shared by `historical` (old FI) and `score` (FI2): same definitions.

Conventions: -1 is an empty slot (never a wrong ID); score == tau is held; denominators of 0 give
NA (None); a method without candidates (R_corr, full keybook search) has candidate miss = NA.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as st

from .common import rate

NB = 48
CATS = ("full", "candidate_miss", "set_error", "acceptance_fail")
_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)


# ------------------------------------------------------------------ helpers
def in_set(ids: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (x >= 0) & (ids == x[:, None]).any(1)


def in_true(ids: np.ndarray, id1: np.ndarray, id2: np.ndarray) -> np.ndarray:
    return (ids == id1[:, None]) | (ids == id2[:, None])


def full_match(ids: np.ndarray, id1: np.ndarray, id2: np.ndarray) -> np.ndarray:
    return (np.sort(ids, 1) == np.sort(np.stack([id1, id2], 1), 1)).all(1)


def hamming(keys01: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """XOR-popcount on the original 0/1 keys."""
    pa = np.packbits(keys01[a].astype(np.uint8), axis=1)
    pb = np.packbits(keys01[b].astype(np.uint8), axis=1)
    return _POP[np.bitwise_xor(pa, pb)].sum(1).astype(np.int64)


def keybook_distance_hist(keys01_reg: np.ndarray) -> np.ndarray:
    pk = np.packbits(keys01_reg.astype(np.uint8), axis=1)
    hist = np.zeros(NB + 1, np.int64)
    for i in range(len(pk) - 1):
        hist += np.bincount(_POP[np.bitwise_xor(pk[i + 1:], pk[i])].sum(1), minlength=NB + 1)
    return hist


# ------------------------------------------------------------------ A1
def corr_radius(tau: float | None, B: int = NB) -> dict:
    """R_corr accepts key i iff m_i > tau (m = matching bits). Both keys of a pair can pass only
    if their Hamming distance d <= 2r, r = B - q, q = floor(tau) + 1."""
    if tau is None or (isinstance(tau, float) and math.isnan(tau)):
        return {"branch": "undefined_tau", "q": None, "r": None, "d_max": None}
    if tau == math.inf:
        return {"branch": "sentinel_accept_none", "q": None, "r": None, "d_max": None}
    if tau == -math.inf or tau < 0:
        return {"branch": "accept_all", "q": 0, "r": B, "d_max": 2 * B}
    q = int(math.floor(tau)) + 1
    r = B - q
    if r < 0:
        return {"branch": "no_pair_possible", "q": q, "r": r, "d_max": None}
    return {"branch": "finite", "q": q, "r": r, "d_max": 2 * r}


def a1(tau, keys01: np.ndarray, id1: np.ndarray, id2: np.ndarray, pair: np.ndarray,
       pre_ids: np.ndarray, out: np.ndarray) -> dict:
    rad = corr_radius(tau)
    two = (id1 >= 0) & (id2 >= 0)
    d = np.full(len(id1), -1, np.int64)
    d[two] = hamming(keys01, id1[two], id2[two])
    elig = two & (d <= rad["d_max"]) if rad["d_max"] is not None else np.zeros(len(id1), bool)
    prop = two & in_set(pre_ids, id1) & in_set(pre_ids, id2)
    acc = two & in_set(out, id1) & in_set(out, id2)
    _, first = np.unique(pair[two], return_index=True)
    d_pairs = d[two][first]
    n_pairs = int(len(d_pairs))
    hist = np.bincount(d_pairs, minlength=NB + 1)
    ref = st.binom.pmf(np.arange(NB + 1), NB, 0.5) * n_pairs
    return {
        "radius": rad,
        "n_two_source_rows": int(two.sum()), "n_unique_pairs": n_pairs,
        "eligible_geometry": int(elig.sum()), "proposed_both": int(prop.sum()),
        "accepted_both": int(acc.sum()),
        "proposed_both_given_eligible": rate(int((prop & elig).sum()), int(elig.sum())),
        "accepted_both_given_eligible": rate(int((acc & elig).sum()), int(elig.sum())),
        "necessary_condition_violations": int((acc & ~elig).sum()),
        "pair_distance_hist": hist.tolist(),
        "binomial_reference_only": ref.tolist(),
        "per_row": {"d": d, "eligible_geometry": elig, "proposed_both": prop, "accepted_both": acc},
    }


# ------------------------------------------------------------------ A2
def true_ranks(f: np.ndarray, Kpm: np.ndarray, ids: np.ndarray, block: int = 8192,
               *, device: str = "cpu") -> np.ndarray:
    """1-based rank of each true id among all M keys by c = f.k/48; ties -> smaller id first.
    Absent ids (-1) get rank 0. Block dot products only (no judge call)."""
    n, M = len(ids), Kpm.shape[0]
    if device == "cuda":
        import torch

        from .cuda_analysis import tensor

        keys = tensor(Kpm, torch.float64).T
        column = torch.arange(M, device=keys.device)
        results = []
        for offset in range(0, n, block):
            y = tensor(f[offset:offset + block], torch.float64)
            index = tensor(ids[offset:offset + block]).long()
            score = y @ keys / NB
            actual = score.gather(1, index.clamp_min(0)[:, None])
            before = (score > actual) | ((score == actual) & (column < index[:, None]))
            results.append(torch.where(index >= 0, 1 + before.sum(1), 0))
        return torch.cat(results) if results else torch.empty(0, device=keys.device, dtype=torch.int64)
    Kt = Kpm.astype(np.float64).T
    ar_m = np.arange(M)
    out = np.zeros(n, np.int64)
    for s in range(0, n, block):
        e = min(n, s + block)
        c = (np.asarray(f[s:e], np.float64) @ Kt) / NB
        idc = ids[s:e]
        ok = idc >= 0
        ct = c[np.arange(e - s), np.where(ok, idc, 0)]
        r = 1 + (c > ct[:, None]).sum(1) + ((c == ct[:, None]) & (ar_m[None, :] < idc[:, None])).sum(1)
        out[s:e] = np.where(ok, r, 0)
    return out


def a2(f: np.ndarray, Kpm: np.ndarray, id1: np.ndarray, id2: np.ndarray, grid: list[int],
       saved_cand: np.ndarray | None, full_by_cfg: dict[str, np.ndarray], L_used: int = 32,
       *, device: str = "cpu") -> dict:
    r1 = true_ranks(f, Kpm, id1, device=device)
    r2 = true_ranks(f, Kpm, id2, device=device)
    if device == "cuda":
        import torch

        from .cuda_analysis import tensor

        rmax = torch.maximum(r1, r2)
        id1, id2 = tensor(id1), tensor(id2)
        if saved_cand is not None:
            saved_cand = tensor(saved_cand)
    else:
        rmax = np.maximum(r1, r2)
    need = (id1 >= 0) | (id2 >= 0)
    n = int(need.sum())
    res: dict = {"n_rows_with_true_ids": n, "R_L": {}, "full_given_included": {}}
    for L in grid:
        inc = need & (rmax <= L)
        res["R_L"][str(L)] = rate(int(inc.sum()), n)
        res["full_given_included"][str(L)] = {c: rate(int((v & inc).sum()), int(inc.sum()))
                                              for c, v in full_by_cfg.items()}
    res["full_overall"] = {c: rate(int((v & need).sum()), n) for c, v in full_by_cfg.items()}
    inc_new = need & (rmax <= L_used)
    res[f"miss_rate_L{L_used}_new_rule"] = rate(int((need & ~inc_new).sum()), n)
    res[f"recovery_cap_L{L_used}_new_rule"] = res["R_L"].get(str(L_used))
    if saved_cand is not None:
        inc_saved = need & ((id1 < 0) | (saved_cand == id1[:, None]).any(1)) & \
            ((id2 < 0) | (saved_cand == id2[:, None]).any(1))
        res[f"miss_rate_L{L_used}_saved_cand"] = rate(int((need & ~inc_saved).sum()), n)
        res[f"recovery_cap_L{L_used}_saved_cand"] = rate(int(inc_saved.sum()), n)
        res["tie_difference_rows_saved_vs_new"] = int((inc_saved != inc_new)[need].sum())
    ranks = {"rank1": r1, "rank2": r2, "rmax": rmax}
    res["per_row"] = {k: v.cpu().numpy() for k, v in ranks.items()} if device == "cuda" else ranks
    return res


# ------------------------------------------------------------------ A3
def categories(pre_ids, out, cand, id1, id2) -> np.ndarray:
    """0 full, 1 candidate miss, 2 pre-threshold set error, 3 acceptance fail (exclusive, in order)."""
    full = full_match(out, id1, id2)
    pre_ok = full_match(pre_ids, id1, id2)
    if cand is None:
        miss = np.zeros(len(id1), bool)
    else:
        miss = ~(((id1 < 0) | (cand == id1[:, None]).any(1)) & ((id2 < 0) | (cand == id2[:, None]).any(1)))
    return np.where(full, 0, np.where(miss, 1, np.where(~pre_ok, 2, 3))).astype(np.int8)


def a3_row(pre_ids, out, cand, id1, id2) -> dict:
    cat = categories(pre_ids, out, cand, id1, id2)
    n = len(cat)
    valid = pre_ids >= 0
    held = valid & (out < 0)
    acc = valid & (out >= 0)
    partial = held.any(1) & acc.any(1)
    full_hold = valid.any(1) & ~acc.any(1)
    counts = {c: int((cat == i).sum()) for i, c in enumerate(CATS)}
    if cand is None:
        counts["candidate_miss"] = None
    return {"n": n, "counts": counts,
            "rates": {c: (None if v is None else v / n) for c, v in counts.items()},
            "candidate_search": "full keybook (no candidate list)" if cand is None else "top-L candidates",
            "partial_hold_rate": rate(int(partial.sum()), n), "full_hold_rate": rate(int(full_hold.sum()), n),
            "pre_threshold_correct": int(full_match(pre_ids, id1, id2).sum()),
            "final_correct": counts["full"], "_cat": cat}


def group_metrics(pre_ids, out, id1, id2) -> dict:
    n = len(id1)
    wp = (pre_ids >= 0) & ~in_true(pre_ids, id1, id2)
    wa = (out >= 0) & ~in_true(out, id1, id2)
    return {"n": n, "misattribution": int(wa.any(1).sum()), "misattribution_rate": rate(int(wa.any(1).sum()), n),
            "wrong_ids_proposed": int(wp.sum()), "queries_with_wrong_proposed": int(wp.any(1).sum()),
            "wrong_ids_accepted": int(wa.sum()),
            "wrong_accepted_given_proposed": rate(int(wa.sum()), int(wp.sum())),
            "nonempty_output_rate": rate(int((out >= 0).any(1).sum()), n)}


def transition(cat_x: np.ndarray, cat_y: np.ndarray) -> dict:
    t = np.zeros((4, 4), np.int64)
    np.add.at(t, (cat_x.astype(int), cat_y.astype(int)), 1)
    return {"rows_experimental": list(CATS), "cols_control": list(CATS), "table": t.tolist()}


def decomposition(pre_x: int, fin_x: int, pre_y: int, fin_y: int) -> dict:
    """Final diff = proposal diff + reduction of acceptance failures among correct proposals."""
    prop = pre_x - pre_y
    accred = (pre_y - fin_y) - (pre_x - fin_x)
    final = fin_x - fin_y
    return {"proposal_diff": prop, "acceptance_fail_reduction": accred, "final_diff": final,
            "identity_holds": prop + accred == final,
            "pre_correct": {"experimental": pre_x, "control": pre_y},
            "final_correct": {"experimental": fin_x, "control": fin_y}}


def strip_rows(d):
    """Drop per-row arrays (kept in npz) before writing JSON."""
    if isinstance(d, dict):
        return {k: strip_rows(v) for k, v in d.items() if k not in ("per_row", "_cat")}
    return d
