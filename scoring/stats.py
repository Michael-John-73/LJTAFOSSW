"""We calculate thresholds and error bounds for the released scoring scripts."""
from __future__ import annotations

import torch


def tensor(data, dtype=None):
    return torch.as_tensor(data, dtype=dtype, device="cuda")


def _in_true(ids, id1, id2):
    return (ids == id1[:, None]) | (ids == id2[:, None])

def full_match(ids, id1, id2):
    ids, id1, id2 = tensor(ids), tensor(id1), tensor(id2)
    truth = torch.stack((torch.minimum(id1, id2), torch.maximum(id1, id2)), dim=1)
    return (ids.sort(dim=1).values == truth).all(1)

def wrong_scores(ids, score, id1, id2):
    ids, score = tensor(ids), tensor(score, torch.float64)
    bad = (ids >= 0) & ~_in_true(ids, tensor(id1), tensor(id2))
    return score.masked_fill(~bad, -torch.inf).amax(dim=1)

def select_tau(groups, max_err):
    per_group = {}
    for group, values in groups.items():
        finite = values.masked_fill(~values.isfinite(), -torch.inf)
        per_group[group] = float(finite.topk(max_err + 1).values[-1]) if len(finite) > max_err else -float("inf")
    tau = max(per_group.values())
    errors = {group: int((values > tau).sum()) for group, values in groups.items()}
    assert all(n <= max_err for n in errors.values())
    return {"tau": tau, "per_group_tau": per_group, "calib_errors": errors}

def cp_upper(errors, n, delta):
    """We invert the exact binomial lower tail on CUDA in float64."""
    if errors >= n:
        return 1.0
    lo, hi = tensor(0.0, torch.float64), tensor(1.0, torch.float64)
    k = torch.arange(errors + 1, dtype=torch.float64, device=lo.device)
    log_coef = _log_binomial_coeff(k, n)
    target = torch.log(tensor(delta, torch.float64))
    for _ in range(56):
        p = (lo + hi) * 0.5
        log_cdf = torch.logsumexp(log_coef + k * p.log() + (n - k) * (-p).log1p(), dim=0)
        above = log_cdf > target
        lo, hi = torch.where(above, p, lo), torch.where(above, hi, p)
    return float((lo + hi) * 0.5)

def _log_binomial_coeff(k, n):
    return torch.lgamma(k.new_tensor(n + 1)) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1)
