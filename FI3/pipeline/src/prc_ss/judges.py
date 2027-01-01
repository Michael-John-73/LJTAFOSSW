"""Judges (가설_실험계획.md §6, 기여도 §4).

Uniform decision interface used by calibration/evaluation:
  propose(pack/f) -> ids (B,2) pre-threshold proposal (-1 = empty slot)
                     score (B,2) acceptance score per proposed id; an id is output iff score > tau
For set judges (J family, R_LS) both slots carry the set score, so a set is accepted whole.
Scores are monotone transforms of the plan's quantities (logit for sigma(logit),
log-probability for set probability s) to avoid float ties near 1; decisions are identical.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cands import n_sets, set_members

TOK_IN = 51


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ------------------------------------------------------------------ independent
class IndependentJudge(nn.Module):
    kind = "I"

    def __init__(self, width: int = 128, out: int = 64):
        super().__init__()
        self.tok = mlp(TOK_IN, width, out)
        self.head = nn.Linear(out, 1)

    def logits(self, P: dict) -> torch.Tensor:
        return self.head(self.tok(P["tok_in"])).squeeze(-1)  # (B,L)

    def loss(self, P: dict, y: dict) -> torch.Tensor:
        lg = self.logits(P)
        tgt = ((P["idx"] == y["id1"][:, None]) & (y["id1"][:, None] >= 0)) | \
              ((P["idx"] == y["id2"][:, None]) & (y["id2"][:, None] >= 0))
        return F.binary_cross_entropy_with_logits(lg, tgt.float(), reduction="none").mean(1)

    @torch.no_grad()
    def propose(self, P: dict) -> dict:
        lg = self.logits(P)
        top = torch.topk(lg, 2, dim=1)
        ids = P["idx"].gather(1, top.indices)
        return {"ids": ids, "score": top.values}


# ------------------------------------------------------------------ joint
class JointJudge(nn.Module):
    """J (ratio=True), J_0 (ratio=False). Modules are created in a fixed order so
    J and J_0 built with the same seed share identical initial shared weights."""
    kind = "J"

    def __init__(self, width: int = 128, out: int = 64, pair_hidden: int = 128,
                 ratio: bool = True, ratio_hidden: int = 32, L: int = 32):
        super().__init__()
        self.L = L
        self.tok = mlp(TOK_IN, width, out)
        self.q = nn.Linear(out, 1)
        self.empty = mlp(2 * out + 1, pair_hidden, 1)
        self.pair = mlp(2 * out + 4, pair_hidden, 1)
        self.ratio = None
        if ratio:
            self.ratio = nn.Sequential(nn.Linear(out + 1, ratio_hidden), nn.GELU(),
                                       nn.Linear(ratio_hidden, 1))

    def set_logits(self, P: dict) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.tok(P["tok_in"])                                  # (B,L,o)
        fnorm = (P["fn2"].sqrt() / math.sqrt(48))[:, None]
        z0 = self.empty(torch.cat([t.mean(1), t.amax(1), fnorm], -1))   # (B,1)
        q = self.q(t).squeeze(-1)                                  # (B,L)
        pi = P["pi"]
        ti, tj = t[:, pi[0]], t[:, pi[1]]                          # (B,P,o)
        a, b = P["pair_a"], P["pair_b"]
        pin = torch.cat([ti + tj, ti * tj, torch.maximum(a, b)[..., None],
                         torch.minimum(a, b)[..., None], P["pair_r"][..., None],
                         P["pair_kk"][..., None]], -1)
        u = self.pair(pin).squeeze(-1)                             # (B,P)
        return torch.cat([z0, q, u], 1), t

    def ratio_pred(self, t: torch.Tensor, P: dict, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        """Weight of candidate i in pair (i,j); odd construction gives w_ij + w_ji = 1."""
        B = t.shape[0]
        ar = torch.arange(B, device=t.device)
        ti, tj = t[ar, i], t[ar, j]
        fk = P["c"]
        x = torch.cat([ti - tj, (fk[ar, i] - fk[ar, j])[:, None]], -1)
        v = self.ratio(x) - self.ratio(-x)
        return torch.sigmoid(v.squeeze(-1))

    def loss(self, P: dict, y: dict, ratio_w: float = 0.1, ratio_kind: str = "mse") -> torch.Tensor:
        logits, t = self.set_logits(P)
        ce = F.cross_entropy(logits, y["target"], reduction="none")
        if self.ratio is None or ratio_w == 0:
            return ce
        L = self.L
        is_pair = y["target"] > L
        loss = ce
        if is_pair.any():
            idx = P["idx"]
            i = (idx == y["id1"][:, None]).float().argmax(1)
            j = (idx == y["id2"][:, None]).float().argmax(1)
            w = self.ratio_pred(t, P, i, j)
            err = (w - y["w1"]) ** 2 if ratio_kind == "mse" else (w - y["w1"]).abs()
            loss = loss + ratio_w * torch.where(is_pair, err, torch.zeros_like(err))
        return loss

    @torch.no_grad()
    def propose(self, P: dict) -> dict:
        logits, _ = self.set_logits(P)
        return _set_decision(logits, P, self.L)


class SeparateJudge(nn.Module):
    """J_sep: same 529-set CE, pair branch replaced by q_i + q_j + b2, no ratio loss."""
    kind = "Jsep"

    def __init__(self, width: int = 128, out: int = 64, pair_hidden: int = 128, L: int = 32):
        super().__init__()
        self.L = L
        self.tok = mlp(TOK_IN, width, out)
        self.q = nn.Linear(out, 1)
        self.empty = mlp(2 * out + 1, pair_hidden, 1)
        self.b2 = nn.Parameter(torch.zeros(1))

    def set_logits(self, P: dict) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.tok(P["tok_in"])
        fnorm = (P["fn2"].sqrt() / math.sqrt(48))[:, None]
        z0 = self.empty(torch.cat([t.mean(1), t.amax(1), fnorm], -1))
        q = self.q(t).squeeze(-1)
        pi = P["pi"]
        u = q[:, pi[0]] + q[:, pi[1]] + self.b2
        return torch.cat([z0, q, u], 1), t

    def loss(self, P: dict, y: dict, ratio_w: float = 0.0) -> torch.Tensor:
        logits, _ = self.set_logits(P)
        return F.cross_entropy(logits, y["target"], reduction="none")

    @torch.no_grad()
    def propose(self, P: dict) -> dict:
        logits, _ = self.set_logits(P)
        return _set_decision(logits, P, self.L)


def _set_decision(logits: torch.Tensor, P: dict, L: int) -> dict:
    logp = torch.log_softmax(logits.double(), 1)
    top2 = torch.topk(logp, 2, dim=1)
    best = top2.indices[:, 0]
    ids = set_members(best, P["idx"], L)
    s = top2.values[:, 0].exp()
    g = s - top2.values[:, 1].exp()
    p = logp.exp()
    h = -(p * logp).sum(1) / math.log(logits.shape[1])
    k = (ids >= 0).sum(1)
    sc = top2.values[:, 0].float()[:, None].expand(-1, 2).clone()
    return {"ids": ids, "score": sc, "s": s.float(), "g": g.float(), "h": h.float(), "k": k}


# ------------------------------------------------------------------ rules
@torch.no_grad()
def rule_corr(f: torch.Tensor, K: torch.Tensor) -> dict:
    """R_corr: matching-bit count m_i over all registered keys; top-2, ties by c_i."""
    sgn = torch.where(f > 0, 1.0, -1.0)
    m = (sgn @ K.T + 48) / 2                      # (B,M) integer-valued
    c = (f @ K.T) / 48
    c01 = (c - c.amin(1, keepdim=True)) / (c.amax(1, keepdim=True) - c.amin(1, keepdim=True) + 1e-9)
    key = m + 0.5 * c01                            # tie-break inside equal m only
    top = torch.topk(key, 2, dim=1)
    ids = top.indices
    return {"ids": ids, "score": m.gather(1, ids)}


@torch.no_grad()
def rule_ls(P: dict, lam: float) -> dict:
    """R_LS: score(S) = -r_S - lam|S|, confidence = best - second."""
    B = P["idx"].shape[0]
    L = P["idx"].shape[1]
    r0 = torch.ones(B, 1, device=P["idx"].device, dtype=P["r_single"].dtype)
    scores = torch.cat([-r0, -P["r_single"] - lam, -P["pair_r"] - 2 * lam], 1)
    top2 = torch.topk(scores, 2, dim=1)
    ids = set_members(top2.indices[:, 0], P["idx"], L)
    conf = (top2.values[:, 0] - top2.values[:, 1])[:, None].expand(-1, 2).clone()
    return {"ids": ids, "score": conf, "set_idx": top2.indices[:, 0]}


# ------------------------------------------------------------------ registry
def build(name: str, jcfg: dict, widths: dict | None = None) -> nn.Module:
    w = widths or {}
    L = jcfg["candidates_L"]
    common = dict(out=jcfg["token_out"])
    if name == "I":
        return IndependentJudge(width=jcfg["token_hidden"], **common)
    if name == "I_cap":
        return IndependentJudge(width=w["I_cap"], **common)
    if name in ("J", "J_plain48", "J_plain64"):
        return JointJudge(width=jcfg["token_hidden"], pair_hidden=jcfg["pair_hidden"], ratio=True,
                          ratio_hidden=jcfg["ratio_hidden"], L=L, **common)
    if name == "J_0":
        return JointJudge(width=jcfg["token_hidden"], pair_hidden=jcfg["pair_hidden"], ratio=False, L=L, **common)
    if name == "J_sep":
        return SeparateJudge(width=w["J_sep"], pair_hidden=jcfg["pair_hidden"], L=L, **common)
    raise ValueError(name)


def match_width(target: int, ctor, tol: float, lo: int = 1, hi: int = 1024) -> dict:
    """Smallest width with N >= target; eligible iff N <= (1+tol)*target."""
    for w in range(lo, hi + 1):
        n = n_params(ctor(w))
        if n >= target:
            return {"width": w, "params": n, "target": target, "eligible": n <= (1 + tol) * target}
    return {"width": None, "params": None, "target": target, "eligible": False}


def capacity_widths(jcfg: dict) -> dict:
    L, o, ph = jcfg["candidates_L"], jcfg["token_out"], jcfg["pair_hidden"]
    nJ = n_params(build("J", jcfg, {}))
    nJ0 = n_params(build("J_0", jcfg, {}))
    icap = match_width(nJ, lambda w: IndependentJudge(width=w, out=o), jcfg["capacity_tolerance"])
    jsep = match_width(nJ0, lambda w: SeparateJudge(width=w, out=o, pair_hidden=ph, L=L),
                       jcfg["capacity_tolerance"])
    return {"N_J": nJ, "N_J0": nJ0, "N_I": n_params(build("I", jcfg, {})),
            "I_cap": icap, "J_sep": jsep}


SET_JUDGES = {"J", "J_0", "J_sep", "J_plain48", "J_plain64"}
LEARNED = ["I", "J", "I_cap", "J_0", "J_sep", "J_plain48", "J_plain64"]
ALL_METHODS = LEARNED + ["R_corr", "R_LS"]
assert n_sets(32) == 529
