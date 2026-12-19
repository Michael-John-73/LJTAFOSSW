"""We rank registered keys and fit single-key and two-key residuals."""
from __future__ import annotations

import torch

NBITS = 48


def keys_pm(keys01: torch.Tensor) -> torch.Tensor:
    return keys01.float() * 2 - 1


def pair_index(L: int, device=None) -> torch.Tensor:
    return torch.triu_indices(L, L, 1, device=device)


def n_sets(L: int) -> int:
    return 1 + L + L * (L - 1) // 2


def nnls2(fk_i, fk_j, d, fn2):
    """We fit nonnegative coefficients for two keys and return the normalized residual."""
    det = NBITS * NBITS - d * d
    a = (NBITS * fk_i - d * fk_j) / det
    b = (NBITS * fk_j - d * fk_i) / det

    def res(a, b):
        return fn2 - 2 * (a * fk_i + b * fk_j) + NBITS * (a * a + b * b) + 2 * a * b * d

    both_ok = (a >= 0) & (b >= 0)
    a1 = torch.clamp(fk_i / NBITS, min=0)
    b1 = torch.clamp(fk_j / NBITS, min=0)
    r_a = res(a1, torch.zeros_like(a1))
    r_b = res(torch.zeros_like(b1), b1)
    use_a = r_a <= r_b
    a_s = torch.where(use_a, a1, torch.zeros_like(a1))
    b_s = torch.where(use_a, torch.zeros_like(b1), b1)
    r_s = torch.where(use_a, r_a, r_b)
    a_f = torch.where(both_ok, a, a_s)
    b_f = torch.where(both_ok, b, b_s)
    r_f = torch.where(both_ok, res(a, b), r_s)
    return a_f, b_f, torch.clamp(r_f, min=0) / fn2.clamp_min(1e-12)


@torch.no_grad()
def pack(f: torch.Tensor, K: torch.Tensor, L: int = 32) -> dict:
    """We pack the top-L registered keys and pair features for each query."""
    B = f.shape[0]
    fk = f @ K.T
    c = fk / NBITS
    top = torch.topk(c, L, dim=1)
    idx = top.indices
    Kc = K[idx]
    fn = f.norm(dim=1, keepdim=True)
    rank = torch.arange(L, device=f.device, dtype=f.dtype).expand(B, L) / L
    tok_in = torch.cat([f[:, None, :] * Kc, top.values[..., None], rank[..., None],
                        (fn / NBITS ** 0.5).expand(B, L)[..., None]], dim=-1)
    fn2 = (fn ** 2).squeeze(1)
    fkc = top.values * NBITS
    single_c = torch.clamp(top.values, min=0)
    r_single = torch.clamp(1 - NBITS * single_c ** 2 / fn2[:, None].clamp_min(1e-12), min=0)
    pi = pair_index(L, f.device)
    gram = torch.einsum("bld,bmd->blm", Kc, Kc)
    d = gram[:, pi[0], pi[1]]
    a, b, r = nnls2(fkc[:, pi[0]], fkc[:, pi[1]], d, fn2[:, None].expand_as(d))
    return {"idx": idx, "c": top.values, "tok_in": tok_in, "fn2": fn2,
            "r_single": r_single, "pair_a": a, "pair_b": b, "pair_r": r,
            "pair_kk": d.abs() / NBITS, "pi": pi}


def target_sets(idx: torch.Tensor, id1: torch.Tensor, id2: torch.Tensor, L: int) -> torch.Tensor:
    """We map the registered truth present in the candidate list to a set index."""
    B = idx.shape[0]
    p1 = (idx == id1[:, None]) & (id1[:, None] >= 0)
    p2 = (idx == id2[:, None]) & (id2[:, None] >= 0)
    h1, h2 = p1.any(1), p2.any(1)
    i1 = p1.float().argmax(1)
    i2 = p2.float().argmax(1)
    lo, hi = torch.minimum(i1, i2), torch.maximum(i1, i2)

    pos = lo * L - lo * (lo + 1) // 2 + (hi - lo - 1)
    t = torch.zeros(B, dtype=torch.long, device=idx.device)
    t = torch.where(h1 & ~h2, 1 + i1, t)
    t = torch.where(~h1 & h2, 1 + i2, t)
    t = torch.where(h1 & h2, 1 + L + pos, t)
    return t


def set_members(set_idx: torch.Tensor, idx: torch.Tensor, L: int) -> torch.Tensor:
    """We map set indices to two ID slots and put -1 in empty slots."""
    B = set_idx.shape[0]
    pi = pair_index(L, idx.device)
    out = torch.full((B, 2), -1, dtype=torch.long, device=idx.device)
    single = (set_idx >= 1) & (set_idx <= L)
    pair = set_idx > L
    si = (set_idx - 1).clamp(0, L - 1)
    out[:, 0] = torch.where(single, idx.gather(1, si[:, None]).squeeze(1), out[:, 0])
    pp = (set_idx - 1 - L).clamp(0, pi.shape[1] - 1)
    pa, pb = pi[0][pp], pi[1][pp]
    out[:, 0] = torch.where(pair, idx.gather(1, pa[:, None]).squeeze(1), out[:, 0])
    out[:, 1] = torch.where(pair, idx.gather(1, pb[:, None]).squeeze(1), out[:, 1])
    return out
