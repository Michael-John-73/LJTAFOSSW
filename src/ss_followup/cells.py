from __future__ import annotations

import numpy as np
import torch

from prc_ss import cands, progress
from prc_ss.judges import rule_ls

CELLS = {"A4_hard_add": (True, False), "A4_hard_joint": (True, True),
         "A4_soft_add": (False, False), "A4_soft_joint": (False, True)}


@torch.no_grad()
def decide(P: dict, f: torch.Tensor, K: torch.Tensor, hard: bool, joint: bool, lam: float,
           eps: float) -> dict:
    idx = P["idx"]
    B, L = idx.shape
    x = f.double()
    if hard:
        x = torch.where(x > 0, 1.0, -1.0).double()
    Kc = K[idx].double()
    xk = torch.einsum("bd,bld->bl", x, Kc)
    xn2 = (x * x).sum(1)
    b = xk.clamp_min(0) ** 2 / (cands.NBITS * xn2.clamp_min(eps))[:, None]
    pi = cands.pair_index(L, f.device)
    if joint:
        d = torch.einsum("bld,bmd->blm", Kc, Kc)[:, pi[0], pi[1]]
        _, _, r = cands.nnls2(xk[:, pi[0]], xk[:, pi[1]], d, xn2[:, None].expand_as(d))
        pair = 1 - r - 2 * lam
    else:
        pair = b[:, pi[0]] + b[:, pi[1]] - 2 * lam
    s = torch.cat([torch.zeros(B, 1, dtype=torch.float64, device=f.device), b - lam, pair], 1)
    lo = torch.minimum(idx[:, pi[0]], idx[:, pi[1]])
    hi = torch.maximum(idx[:, pi[0]], idx[:, pi[1]])
    key = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=f.device),
                     (1 << 22) + idx * (1 << 11), (2 << 22) + lo * (1 << 11) + hi], 1)
    mx = s.max(1, keepdim=True).values
    big = torch.iinfo(torch.long).max
    best = torch.where(s == mx, key, torch.full_like(key, big)).argmin(1)
    s2 = s.clone()
    s2.scatter_(1, best[:, None], float("-inf"))
    conf = mx.squeeze(1) - s2.max(1).values
    zero = xn2 == 0
    best = torch.where(zero, torch.zeros_like(best), best)
    conf = torch.where(zero, torch.zeros_like(conf), conf)
    ids = cands.set_members(best, idx, L)
    return {"ids": ids, "score": conf[:, None].expand(-1, 2).clone(), "set_idx": best, "x_zero": zero}


@torch.no_grad()
def predict(cell: str, f: np.ndarray, K: torch.Tensor, L: int, device, batch: int, lam: float,
            eps: float, desc: str, compare_rls: bool = False) -> dict:
    hard, joint = CELLS[cell]
    outs: dict[str, list] = {}
    corr = {"rows": 0, "set_diff": 0, "max_abs_conf_diff": 0.0}
    cnt = progress.Counter(len(f), desc, unit="q")
    for s in range(0, len(f), batch):
        x = torch.from_numpy(np.asarray(f[s:s + batch])).float().to(device)
        P = cands.pack(x, K, L)
        o = decide(P, x, K, hard, joint, lam, eps)
        o["cand"] = P["idx"]
        if compare_rls:
            r = rule_ls(P, lam)
            nz = ~o["x_zero"]
            corr["rows"] += int(nz.sum())
            corr["set_diff"] += int((r["set_idx"] != o["set_idx"])[nz].sum())
            if nz.any():
                dd = (r["score"][nz, 0].double() - o["score"][nz, 0]).abs().max()
                corr["max_abs_conf_diff"] = max(corr["max_abs_conf_diff"], float(dd))
        for k, v in o.items():
            outs.setdefault(k, []).append(v.detach().cpu().numpy())
        cnt.update(len(x))
    cnt.close()
    res = {k: np.concatenate(v) for k, v in outs.items()}
    if compare_rls:
        res["_rls_correspondence"] = corr
    return res


def contrasts(ok: dict, *, device: str = "cpu") -> dict:
    if device == "cuda":
        from .cuda_analysis import tensor

        m = {k: float(tensor(v).double().mean()) for k, v in ok.items()}
    else:
        m = {k: float(np.mean(v)) for k, v in ok.items()}
    return {"rates": m,
            "input_diff_add": m["A4_soft_add"] - m["A4_hard_add"],
            "input_diff_joint": m["A4_soft_joint"] - m["A4_hard_joint"],
            "interaction_diff_hard": m["A4_hard_joint"] - m["A4_hard_add"],
            "interaction_diff_soft": m["A4_soft_joint"] - m["A4_soft_add"],
            "diff_of_diffs": (m["A4_soft_joint"] - m["A4_soft_add"]) - (m["A4_hard_joint"] - m["A4_hard_add"])}
