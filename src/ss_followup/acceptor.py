from __future__ import annotations

import numpy as np
import torch
from scipy.special import expit

from prc_ss import cands, progress
from prc_ss.calibrate import decide, outcomes, select_tau, wrong_scores

from .common import u01
from .diagnostics import full_match, in_true

FEATS = ["size", "r_single", "m_single", "r_pair", "m_pair", "c_min", "c_max", "c_out", "f_norm"]
NB = cands.NBITS


@torch.no_grad()
def set_features(f: np.ndarray, K: torch.Tensor, ids: np.ndarray, device, batch: int,
                 eps: float = 1e-12) -> np.ndarray:
    Kd = K.double()
    out = []
    for s in range(0, len(ids), batch):
        x = torch.from_numpy(np.asarray(f[s:s + batch])).to(device, torch.float64)
        I = torch.from_numpy(np.asarray(ids[s:s + batch])).to(device).long()
        fk = x @ Kd.T
        c = fk / NB
        fn2 = (x * x).sum(1)
        valid = I >= 0
        size = valid.sum(1)
        safe = I.clamp_min(0)
        fki = fk.gather(1, safe)
        one = torch.where(valid[:, 0], fki[:, 0], fki[:, 1])
        r1 = (1 - one.clamp_min(0) ** 2 / (NB * fn2.clamp_min(eps))).clamp_min(0)
        d = (Kd[safe[:, 0]] * Kd[safe[:, 1]]).sum(1)
        _, _, r2 = cands.nnls2(fki[:, 0], fki[:, 1], d, fn2)
        m1, m2 = (size == 1).double(), (size == 2).double()
        ci = fki / NB
        cmin = torch.where(valid, ci, torch.full_like(ci, float("inf"))).amin(1)
        cmax = torch.where(valid, ci, torch.full_like(ci, float("-inf"))).amax(1)
        ne = size > 0
        cmin = torch.where(ne, cmin, torch.zeros_like(cmin))
        cmax = torch.where(ne, cmax, torch.zeros_like(cmax))
        mask = torch.zeros_like(c, dtype=torch.bool)
        mask.scatter_(1, safe, valid)
        cout = c.masked_fill(mask, float("-inf")).amax(1)
        X = torch.stack([size.double(), r1 * m1, m1, r2 * m2, m2, cmin, cmax, cout, fn2.sqrt() / NB ** 0.5], 1)
        out.append(X.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(FEATS)))


def proposal_error(ids: np.ndarray, id1: np.ndarray, id2: np.ndarray) -> np.ndarray:
    return ((ids >= 0) & ~in_true(ids, id1, id2)).any(1).astype(np.float64)


def fit_weighted(X: np.ndarray, y: np.ndarray, v: np.ndarray, l2_scale: float, iters: int,
                 tol: float) -> dict:
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    A = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    w = np.zeros(A.shape[1])
    R = np.eye(A.shape[1]) * 2 * l2_scale
    R[0, 0] = 0.0
    conv, it = False, 0
    for it in range(1, iters + 1):
        p = expit(A @ w)
        g = A.T @ (v * (p - y)) + R @ w
        H = (A * (v * p * (1 - p))[:, None]).T @ A + R
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < tol:
            conv = True
            break
    p = np.clip(expit(A @ w), 1e-300, 1 - 1e-16)
    loss = float(-(v * (y * np.log(p) + (1 - y) * np.log1p(-p))).sum() + l2_scale * (w[1:] ** 2).sum())
    return {"coef": w, "mu": mu, "sd": sd, "features": FEATS, "converged": conv, "iters": it, "loss": loss}


def accept_score(model: dict, X: np.ndarray) -> np.ndarray:
    z = model["coef"][0] + ((X - model["mu"]) / model["sd"]) @ model["coef"][1:]
    return 1.0 - expit(z)


def common_score(ids: np.ndarray, a: np.ndarray) -> np.ndarray:
    ne = (ids >= 0).any(1)
    s = np.where(ne, a, -np.inf)
    return np.repeat(s[:, None], 2, 1)


def _cell(ids, score, tau, q_by_g, half_by_g) -> dict:
    res = {"groups": {}}
    for g, q in q_by_g.items():
        h = half_by_g[g]
        out = decide(ids[g][h], score[g][h], tau)
        oc = outcomes(out, q["id1"][h], q["id2"][h])
        res["groups"][g] = {"n": int(h.sum()), "misattribution": int(oc["mis"].sum()),
                            "coverage_nonempty_output": float((out >= 0).any(1).mean()) if h.any() else None,
                            "empty_proposal_rate": float((ids[g][h] < 0).all(1).mean()) if h.any() else None}
        if g == "G2":
            pre_ok = full_match(ids[g][h], q["id1"][h], q["id2"][h])
            res["G2"] = {"pre_threshold_accuracy": float(pre_ok.mean()),
                         "accept_given_correct_proposal": (float((oc["full"] & pre_ok).sum() / pre_ok.sum())
                                                          if pre_ok.any() else None),
                         "full_recovery": float(oc["full"].mean()), "n": int(h.sum())}
    return res


def run(lg, K: torch.Tensor, device, batch: int, cfg: dict) -> dict:
    a5, s0 = cfg["a5"], lg.s0
    LD = lg.loader(device)
    props = ("I", "J")

    fb, qb = lg.f("BANK"), lg.q("BANK")
    Xs, ys, vs, src = [], [], [], []
    tr_counts = {}
    for m in props:
        o = LD.predict(m, s0, fb, K, batch, desc=f"A5 TR {m}_s{s0}")
        ids = o["ids"]
        ne = (ids >= 0).any(1)
        X = set_features(np.asarray(fb)[ne], K, ids[ne], device, batch)
        y = proposal_error(ids[ne], qb["id1"][ne], qb["id2"][ne])
        Xs.append(X); ys.append(y); vs.append(np.full(len(y), 0.5 / max(len(y), 1))); src.append(np.full(len(y), m))
        tr_counts[m] = {"rows": int(len(ids)), "nonempty": int(ne.sum()), "error_rate": float(y.mean()) if len(y) else None}
    X, y, v = np.concatenate(Xs), np.concatenate(ys), np.concatenate(vs)
    model = fit_weighted(X, y, v, a5["l2_mean_scale"], a5["newton_iters"], a5["tol"])
    progress.log(f"A5 acceptor fit: converged {model['converged']} in {model['iters']} iters, loss {model['loss']:.5f}")


    seed_half = cfg["seeds"]["dev_half"]
    q_by_g, ids, s_orig, s_com, half_cal, half_ev = {}, {m: {} for m in props}, {m: {} for m in props}, \
        {m: {} for m in props}, {}, {}
    for g in ("G0", "G1", "G2", "G3"):
        f, q = lg.f(f"DV_{g}"), lg.q(f"DV_{g}")
        q_by_g[g] = q
        hc = np.array([u01(seed_half, "dv_half", int(p)) < 0.5 for p in q["pair"]])
        half_cal[g], half_ev[g] = hc, ~hc
        for m in props:
            o = LD.predict(m, s0, f, K, batch, desc=f"A5 DV {m}_s{s0} {g}")
            ids[m][g] = o["ids"]
            s_orig[m][g] = o["score"].astype(np.float64)
            s_com[m][g] = common_score(o["ids"], accept_score(model, set_features(np.asarray(f), K, o["ids"],
                                                                                  device, batch)))
    me = a5["allowed_errors_dev"]
    tau_orig = {m: select_tau({g: wrong_scores(ids[m][g][half_cal[g]], s_orig[m][g][half_cal[g]],
                                               q_by_g[g]["id1"][half_cal[g]], q_by_g[g]["id2"][half_cal[g]])
                               for g in q_by_g}, max_err=me) for m in props}
    tau_com = select_tau({f"{m}_{g}": wrong_scores(ids[m][g][half_cal[g]], s_com[m][g][half_cal[g]],
                                                   q_by_g[g]["id1"][half_cal[g]], q_by_g[g]["id2"][half_cal[g]])
                          for m in props for g in q_by_g}, max_err=me)
    table = {}
    for m in props:
        table[f"{m}_original"] = _cell(ids[m], s_orig[m], tau_orig[m]["tau"], q_by_g, half_ev)
        table[f"{m}_common"] = _cell(ids[m], s_com[m], tau_com["tau"], q_by_g, half_ev)
    return {"tag": "historical_diagnostic", "exploratory": True, "seed": s0,
            "not_in": ["confirmation family", "104 misattribution bounds"],
            "fit": {"split": "old TR (bank)", "weights": "0.5 total per proposer over its non-empty proposals",
                    "objective": f"weighted mean BCE + {a5['l2_mean_scale']}*||w||^2 (intercept free)",
                    "label": "proposal contains >= 1 false id", "counts": tr_counts, **model},
            "dev_split": {"rule": f"u01({seed_half}, 'dv_half', pair) < 0.5 -> calibration half, else report half",
                          "calibration_rows": {g: int(h.sum()) for g, h in half_cal.items()},
                          "report_rows": {g: int(h.sum()) for g, h in half_ev.items()}},
            "tau": {"original": tau_orig, "common": tau_com, "allowed_errors_per_group": me,
                    "note": "original taus are per method (4 groups); common tau is one value over 4 groups x "
                            "2 proposers; I and J original taus are never exchanged"},
            "report_half": table}
