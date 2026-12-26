from __future__ import annotations

import numpy as np

from . import stats

MODELS = {"B": ["beta", "s", "g", "h", "k"],
          "B_rho": ["beta", "s", "g", "h", "k", "rho"],
          "B_eps": ["beta", "s", "g", "h", "k", "eps"],
          "B_rho_eps": ["beta", "s", "g", "h", "k", "rho", "eps"]}


def covariates(f: np.ndarray, Kpm: np.ndarray, id1: np.ndarray, id2: np.ndarray,
               alpha: np.ndarray, diag: dict) -> dict[str, np.ndarray]:
    ka, kb = Kpm[id1], Kpm[id2]
    rho = np.abs((ka * kb).sum(1)) / 48.0
    mixk = alpha[:, None] * ka + (1 - alpha[:, None]) * kb
    eps = np.linalg.norm(f - mixk, axis=1) / np.sqrt(48.0)
    return {"beta": np.minimum(alpha, 1 - alpha), "s": diag["s"], "g": diag["g"],
            "h": diag["h"], "k": diag["k"].astype(float), "rho": rho, "eps": eps}


def fit_all(cov_d: dict, y_d: np.ndarray, pair_d: np.ndarray, l2: float, min_pairs: int) -> dict:
    succ_pairs = len(np.unique(pair_d[y_d == 1]))
    fail_pairs = len(np.unique(pair_d[y_d == 0]))
    res = {"success_pairs": int(succ_pairs), "failure_pairs": int(fail_pairs), "models": {}}
    res["eligible_data"] = succ_pairs >= min_pairs and fail_pairs >= min_pairs
    for name, cols in MODELS.items():
        X = np.stack([cov_d[c] for c in cols], 1)
        mu, sd = X.mean(0), X.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        m = stats.fit_logistic((X - mu) / sd, y_d, l2)
        res["models"][name] = {"cols": cols, "mu": mu, "sd": sd, "fit": m,
                               "converged": bool(m["converged"])}
    res["eligible"] = bool(res["eligible_data"] and res["models"]["B"]["converged"]
                           and res["models"]["B_rho_eps"]["converged"])
    return res


def predict(fit: dict, name: str, cov: dict) -> np.ndarray:
    m = fit["models"][name]
    X = np.stack([cov[c] for c in m["cols"]], 1)
    return stats.predict_logistic(m["fit"], (X - m["mu"]) / m["sd"])


def per_pair_brier(p: np.ndarray, y: np.ndarray, pair: np.ndarray) -> np.ndarray:
    b = stats.brier(p, y)
    up = np.unique(pair)
    return np.array([b[pair == u].mean() for u in up])


def evaluate(fit: dict, cov_f: dict, y_f: np.ndarray, pair_f: np.ndarray, cfg: dict) -> dict:
    h = cfg["h2"]
    B = cfg["statistics"]["bootstrap"]
    seed = cfg["seeds"]["bootstrap"]
    pb = {n: per_pair_brier(predict(fit, n, cov_f), y_f, pair_f) for n in MODELS
          if fit["models"][n]["converged"]}
    out: dict = {"mean_brier": {n: float(v.mean()) for n, v in pb.items()}}
    if "B" in pb and "B_rho_eps" in pb:
        d = pb["B"] - pb["B_rho_eps"]
        ci = stats.paired_bootstrap_diff(pb["B"], pb["B_rho_eps"], B, seed)
        p = stats.paired_permutation_p(d, cfg["statistics"]["permutation"], seed + 1)
        e = stats.ece(predict(fit, "B_rho_eps", cov_f), y_f, h["ece_bins"])
        out["H2"] = {"reduction": float(d.mean()), "ci95": ci["ci95"], "p": p, "ece_ext": e,
                     "n_pairs": int(len(d))}
    else:
        out["H2"] = {"reduction": None, "p": None}
    for cid, base in (("C8", "B_rho"), ("C9", "B_eps")):
        if base in pb and "B_rho_eps" in pb:
            d = pb[base] - pb["B_rho_eps"]
            out[cid] = {"diff": float(d.mean()),
                        "ci95": stats.paired_bootstrap_diff(pb[base], pb["B_rho_eps"], B, seed + 2)["ci95"],
                        "p": stats.studentized_bootstrap_p(d, B, seed + 3)}
        else:
            out[cid] = {"diff": None, "p": None}
    return out


def verdict(h2: dict, p_holm: float | None, reject: bool, cfg: dict) -> str:
    if h2.get("reduction") is None:
        return "INCONCLUSIVE"
    lo, hi = h2["ci95"]
    if hi < 0 and reject:
        return "OPPOSITE"
    if (h2["reduction"] >= cfg["h2"]["brier_margin"] and lo > 0 and reject
            and h2["ece_ext"] <= cfg["h2"]["ece_max"]):
        return "SUPPORTED"
    return "INCONCLUSIVE"
