"""CUDA candidate preparation and pair-or-abstain models for the FI2 exploration."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from prc_ss import cands
from prc_ss.judges import mlp


@torch.no_grad()
def prepare(f: torch.Tensor, keys: torch.Tensor) -> dict[str, torch.Tensor]:
    """Prepare a batch once. We retain eight pairs, dropping the 496-pair workspace."""
    if not f.is_cuda or f.device != keys.device:
        raise ValueError("Feature and registry tensors must be on the same CUDA device.")
    if f.ndim != 2 or f.size(1) != 48 or keys.shape != (1024, 48):
        raise ValueError("Expected [B, 48] features and [1024, 48] signed keys.")
    invalid = ~torch.isfinite(f).all(dim=1)
    clean = torch.where(invalid[:, None], 0.0, f.float())
    pack = cands.pack(clean, keys.float(), L=32)
    idx, pi, residuals = pack["idx"], pack["pi"], pack["pair_r"]
    # The registry ID order, independent of token rank, breaks equal-residual ties.
    u, v = idx[:, pi[0]], idx[:, pi[1]]
    codes = torch.minimum(u, v) * 1024 + torch.maximum(u, v)
    lex = codes.argsort(dim=1)
    order = torch.argsort(residuals.gather(1, lex), dim=1, stable=True)
    take = lex.gather(1, order[:, :8])
    positions = pi.T[take]
    selected = codes.gather(1, take)
    pairs = torch.stack((selected // 1024, selected % 1024), dim=-1)

    a, b = (pack[name].gather(1, take) for name in ("pair_a", "pair_b"))
    r = residuals.gather(1, take)
    # For the winner, the best *other* pair is second. All others compete with first.
    rival = torch.cat((r[:, 1:2], r[:, :1].expand(-1, 7)), dim=1)
    rank = torch.arange(8, dtype=r.dtype, device=r.device).expand_as(r) / 495.0
    evidence = torch.stack((
        torch.maximum(a, b), torch.minimum(a, b), r, pack["pair_kk"].gather(1, take),
        rank, rival - r, pack["r_single"].amin(dim=1, keepdim=True) - r,
    ), dim=-1)
    token = pack["tok_in"]
    invalid = (invalid | ~torch.isfinite(token).all(dim=(1, 2))
               | ~torch.isfinite(residuals).all(dim=1)
               | ~torch.isfinite(evidence).all(dim=(1, 2)))
    return {"idx": idx, "pairs": pairs, "positions": positions,
            "token": token, "evidence": evidence, "invalid": invalid}


class Hybrid(nn.Module):
    """Class zero is abstention. Classes 1..k represent the shortlisted pairs."""

    def __init__(self, k: int, mask_extra: bool = False):
        super().__init__()
        if k not in (1, 8):
            raise ValueError("Only the prespecified one- and eight-pair heads are supported.")
        self.k = k
        self.mask_extra = mask_extra
        self.tok = mlp(51, 128, 64)
        self.empty = mlp(129, 128, 1)
        self.pair = mlp(135, 128, 1)
        self.ratio = nn.Sequential(nn.Linear(65, 32), nn.GELU(), nn.Linear(32, 1))

    def _logits(self, P):
        token = P["token"]
        t = self.tok(token)
        empty_input = torch.cat((t.mean(1), t.amax(1), token[:, 0, -1:]), dim=-1)
        pos = P["positions"][:, :self.k]
        rows = torch.arange(t.shape[0], device=t.device)[:, None]
        left, right = t[rows, pos[..., 0]], t[rows, pos[..., 1]]
        ev = P["evidence"][:, :self.k]
        if self.mask_extra:
            ev = torch.cat((ev[..., :4], torch.zeros_like(ev[..., 4:])), dim=-1)
        pair_input = torch.cat((left + right, left * right, ev), dim=-1)
        logits = torch.cat((self.empty(empty_input), self.pair(pair_input).squeeze(-1)), dim=1)
        return logits, t

    def forward(self, P, y):
        """Return one loss per row. Only the original unordered pair can be positive."""
        logits, t = self._logits(P)
        a, b = y["id1"].long().reshape(-1), y["id2"].long().reshape(-1)
        truth = torch.stack((torch.minimum(a, b), torch.maximum(a, b)), dim=1)
        matches = (P["pairs"][:, :self.k] == truth[:, None, :]).all(dim=-1)
        target = (matches.long().argmax(dim=1) + 1) * matches.any(dim=1).long()
        ce = F.cross_entropy(logits, target, reduction="none")

        # We supervise the first source's weight in its original orientation even
        # when both true keys are listed but their pair falls outside the shortlist.
        in_a = P["idx"] == a[:, None]
        in_b = P["idx"] == b[:, None]
        both = in_a.any(dim=1) & in_b.any(dim=1) & (a != b)
        i, j = in_a.long().argmax(1), in_b.long().argmax(1)
        rows = torch.arange(t.shape[0], device=t.device)
        corr = P["token"][..., 48]
        ratio_input = torch.cat((
            t[rows, i] - t[rows, j], (corr[rows, i] - corr[rows, j])[:, None],
        ), dim=-1)
        w = torch.sigmoid(self.ratio(ratio_input) - self.ratio(-ratio_input)).squeeze(-1)
        true_w = torch.where(both, y["w1"].reshape(-1), 0.0)
        return ce + 0.1 * torch.where(both, (w - true_w).square(), 0.0)

    @torch.no_grad()
    def propose(self, P):
        """Return one unthresholded pair or an empty response without reading labels."""
        logits, _ = self._logits(P)
        invalid = P["invalid"] | ~torch.isfinite(logits).all(dim=1)
        safe = torch.where(invalid[:, None], 0.0, logits)
        best, winner = safe.max(dim=1)
        unique = (safe == best[:, None]).sum(dim=1) == 1
        score = F.log_softmax(safe, dim=1).gather(1, winner[:, None]).squeeze(1)
        invalid = invalid | ~torch.isfinite(score)
        rows = torch.arange(winner.shape[0], device=winner.device)
        pair = P["pairs"][rows, (winner - 1).clamp_min(0)]
        emit = (winner > 0) & unique & ~invalid
        return {"ids": torch.where(emit[:, None], pair, -1),
                "score": score.masked_fill(invalid, -torch.inf), "invalid": invalid}
