from __future__ import annotations

import math

import numpy as np
import torch
from scipy import stats as st


def _cuda_array(x: np.ndarray, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    if not torch.cuda.is_available():
        raise RuntimeError("bootstrap statistics require CUDA; CPU fallback is disabled")
    return torch.as_tensor(np.asarray(x), dtype=dtype, device="cuda")


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cp_upper(k: int, n: int, delta: float) -> float:
    if k >= n:
        return 1.0
    return float(st.beta.ppf(1 - delta, k + 1, n - k))


def mcnemar_exact(x: np.ndarray, y: np.ndarray) -> dict:
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    b = int((x & ~y).sum())
    c = int((~x & y).sum())
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * st.binom.cdf(min(b, c), n, 0.5))
    return {"b_x_only": b, "c_y_only": c, "p": float(p)}


def paired_bootstrap_diff(x: np.ndarray, y: np.ndarray, B: int, seed: int,
                          chunk: int = 500) -> dict:
    d = _cuda_array(x) - _cuda_array(y)
    n = len(d)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    out = torch.empty(B, dtype=d.dtype, device=d.device)
    for s in range(0, B, chunk):
        m = min(chunk, B - s)
        idx = torch.randint(n, (m, n), generator=rng, device=d.device)
        out[s:s + m] = d[idx].mean(1)
    ci = torch.quantile(out, torch.tensor([0.025, 0.975], dtype=out.dtype, device=d.device))
    return {"diff": float(d.mean()), "ci95": [float(ci[0]), float(ci[1])]}


def holm(p: dict[str, float | None], alpha: float = 0.05) -> dict[str, dict]:
    m = len(p)
    have = sorted([(v, k) for k, v in p.items() if v is not None])
    res = {k: {"p": v, "p_holm": None, "reject": False} for k, v in p.items()}
    running, stop = 0.0, False
    for i, (v, k) in enumerate(have):
        adj = min(1.0, (m - i) * v)
        running = max(running, adj)
        res[k]["p_holm"] = running
        if not stop and v <= alpha / (m - i):
            res[k]["reject"] = True
        else:
            stop = True
    return res


def studentized_bootstrap_p(d: np.ndarray, B: int, seed: int) -> float | None:
    d = _cuda_array(d)
    n = len(d)
    sd = d.std(unbiased=True)
    if n < 2 or sd.item() == 0:
        return None
    T = d.mean() / (sd / math.sqrt(n))
    d0 = d - d.mean()
    rng = torch.Generator(device="cuda").manual_seed(seed)
    cnt = 0
    for s in range(0, B, 500):
        m = min(500, B - s)
        idx = torch.randint(n, (m, n), generator=rng, device=d.device)
        x = d0[idx]
        sds = x.std(1, unbiased=True)
        ts = torch.where(sds > 0, x.mean(1) / (sds / math.sqrt(n)), 0.0)
        cnt += int((ts.abs() >= T.abs()).sum())
    return (1 + cnt) / (B + 1)


def paired_permutation_p(d: np.ndarray, B: int, seed: int) -> float:
    d = _cuda_array(d)
    obs = d.mean().abs()
    rng = torch.Generator(device="cuda").manual_seed(seed)
    cnt = 0
    for s in range(0, B, 500):
        m = min(500, B - s)
        sg = torch.randint(0, 2, (m, len(d)), generator=rng, device=d.device,
                           dtype=torch.int8).to(d.dtype).mul_(2).sub_(1)
        cnt += int(((sg * d).mean(1).abs() >= obs - 1e-15).sum())
    return (1 + cnt) / (B + 1)


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float, iters: int = 100,
                 tol: float = 1e-10) -> dict:
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    Xa = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(k + 1)
    R = np.eye(k + 1) * l2
    R[0, 0] = 0.0
    converged = False
    for it in range(iters):
        z = Xa @ w
        pr = 1 / (1 + np.exp(-z))
        g = Xa.T @ (pr - y) + R @ w
        H = (Xa * (pr * (1 - pr))[:, None]).T @ Xa + R
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    return {"coef": w, "converged": converged, "iters": it + 1}


def predict_logistic(model: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    z = model["coef"][0] + X @ model["coef"][1:]
    return 1 / (1 + np.exp(-z))


def mcnemar_power(p_disc: float, delta: float, n: int, alpha: float = 0.05) -> float:
    if p_disc <= 0 or delta <= 0 or delta >= p_disc:
        return float("nan")
    z = st.norm.ppf(1 - alpha / 2)
    num = delta * math.sqrt(n) - z * math.sqrt(p_disc)
    den = math.sqrt(p_disc - delta ** 2)
    return float(st.norm.cdf(num / den))
