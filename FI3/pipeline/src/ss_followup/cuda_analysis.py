"""CUDA numerical analysis for the active follow-up calibration and evaluation."""
from __future__ import annotations

import torch

from .common import rate


def tensor(data, dtype=None):
    return torch.as_tensor(data, dtype=dtype, device="cuda")


def _in_true(ids, id1, id2):
    return (ids == id1[:, None]) | (ids == id2[:, None])


def decide(ids, score, tau):
    ids, score = tensor(ids), tensor(score, torch.float64)
    return torch.where((ids >= 0) & (score > tau), ids, -1).cpu().numpy()


def full_match(ids, id1, id2):
    ids, id1, id2 = tensor(ids), tensor(id1), tensor(id2)
    truth = torch.stack((torch.minimum(id1, id2), torch.maximum(id1, id2)), dim=1)
    return (ids.sort(dim=1).values == truth).all(1)


def outcomes(out, id1, id2):
    out, id1, id2 = tensor(out), tensor(id1), tensor(id2)
    mis = ((out >= 0) & ~_in_true(out, id1, id2)).any(1)
    return {"full": full_match(out, id1, id2), "mis": mis}


def group_metrics(pre_ids, out, id1, id2):
    pre, out, a, b = map(tensor, (pre_ids, out, id1, id2))
    wp = (pre >= 0) & ~_in_true(pre, a, b)
    wa = (out >= 0) & ~_in_true(out, a, b)
    mis, wp_rows, wp_ids, wa_ids, outputs = torch.stack(
        (wa.any(1).sum(), wp.any(1).sum(), wp.sum(), wa.sum(), (out >= 0).any(1).sum())).tolist()
    n = len(a)
    return {"n": n, "misattribution": mis, "misattribution_rate": rate(mis, n),
            "wrong_ids_proposed": wp_ids, "queries_with_wrong_proposed": wp_rows, "wrong_ids_accepted": wa_ids,
            "wrong_accepted_given_proposed": rate(wa_ids, wp_ids), "nonempty_output_rate": rate(outputs, n)}


def check_scores(score, ids, what):
    score, ids = tensor(score), tensor(ids)
    count = int(((ids >= 0) & (score.isnan() | score.isposinf())).sum())
    if count:
        raise FloatingPointError(f"{what}: {count} valid slots with NaN/+inf score")


def a1(tau, keys01, id1, id2, pair, pre_ids, out):
    from .diagnostics import NB, corr_radius

    rad = corr_radius(tau)
    keys, a, b, pairs, pre, out = map(tensor, (keys01, id1, id2, pair, pre_ids, out))
    two = (a >= 0) & (b >= 0)
    d = (keys[a.clamp_min(0)] != keys[b.clamp_min(0)]).sum(1).masked_fill(~two, -1)
    eligible = two & (d <= rad["d_max"]) if rad["d_max"] is not None else torch.zeros_like(two)
    proposed = two & (pre == a[:, None]).any(1) & (pre == b[:, None]).any(1)
    accepted = two & (out == a[:, None]).any(1) & (out == b[:, None]).any(1)
    distinct_pairs = pairs[two]
    order = distinct_pairs.argsort(stable=True)
    ordered_pairs = distinct_pairs[order]
    first = torch.ones_like(ordered_pairs, dtype=torch.bool)
    first[1:] = ordered_pairs[1:] != ordered_pairs[:-1]
    distances = d[two][order[first]]
    n_pairs = len(distances)
    hist = distances.bincount(minlength=NB + 1)
    k = torch.arange(NB + 1, dtype=torch.float64, device=a.device)
    expected = (_log_binomial_coeff(k, NB) + NB * k.new_tensor(0.5).log()).exp() * n_pairs
    n_two, n_eligible, n_proposed, n_accepted, prop_eligible, acc_eligible, violations = torch.stack(
        (two.sum(), eligible.sum(), proposed.sum(), accepted.sum(), (proposed & eligible).sum(),
         (accepted & eligible).sum(), (accepted & ~eligible).sum())).tolist()
    return {"radius": rad, "n_two_source_rows": n_two, "n_unique_pairs": n_pairs,
            "eligible_geometry": n_eligible, "proposed_both": n_proposed, "accepted_both": n_accepted,
            "proposed_both_given_eligible": rate(prop_eligible, n_eligible),
            "accepted_both_given_eligible": rate(acc_eligible, n_eligible),
            "necessary_condition_violations": violations, "pair_distance_hist": hist.tolist(),
            "binomial_reference_only": expected.tolist(),
            "per_row": {"d": d.cpu().numpy(), "eligible_geometry": eligible.cpu().numpy()}}


def a3_row(pre_ids, out, cand, id1, id2):
    from .diagnostics import CATS

    pre, out, a, b = map(tensor, (pre_ids, out, id1, id2))
    full, pre_ok = full_match(out, a, b), full_match(pre, a, b)
    miss = torch.zeros_like(full)
    if cand is not None:
        c = tensor(cand)
        miss = ~(((a < 0) | (c == a[:, None]).any(1)) & ((b < 0) | (c == b[:, None]).any(1)))
    cat = torch.where(full, 0, torch.where(miss, 1, torch.where(pre_ok, 3, 2)))
    valid = pre >= 0
    held, acc = (valid & (out < 0)).any(1), (valid & (out >= 0)).any(1)
    partial, full_hold, pre_count = torch.stack(((held & acc).sum(), (valid.any(1) & ~acc).sum(), pre_ok.sum())).tolist()
    counts = dict(zip(CATS, cat.bincount(minlength=len(CATS)).tolist()))
    if cand is None:
        counts["candidate_miss"] = None
    n = len(cat)
    return {"n": n, "counts": counts, "rates": {c: rate(v, n) if v is not None else None for c, v in counts.items()},
            "candidate_search": "full keybook (no candidate list)" if cand is None else "top-L candidates",
            "partial_hold_rate": rate(partial, n), "full_hold_rate": rate(full_hold, n),
            "pre_threshold_correct": pre_count, "final_correct": counts["full"], "_cat": cat.to(torch.int8)}


def transition(cat_x, cat_y):
    from .diagnostics import CATS

    n = len(CATS)
    counts = (tensor(cat_x).long() * n + tensor(cat_y).long()).bincount(minlength=n * n)
    return {"rows_experimental": list(CATS), "cols_control": list(CATS), "table": counts.reshape(n, n).tolist()}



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


def misattribution_bounds(groups, delta, target):
    results = {}
    for group, values in groups.items():
        errors, n = int(tensor(values).sum()), len(values)
        upper = cp_upper(errors, n, delta)
        results[group] = {"errors": errors, "n": n, "cp_upper": upper, "ok": upper <= target}
    results["all_ok"] = all(v["ok"] for v in results.values())
    return results


def fit_logistic(X, y, l2, *, iters=100, tol=1e-10):
    y = tensor(y, torch.float64)
    design = torch.cat((torch.ones_like(y)[:, None], X), dim=1)
    w = design.new_zeros(design.shape[1])
    ridge = torch.eye(len(w), device=design.device, dtype=design.dtype) * l2
    ridge[0, 0] = 0
    converged = False
    for index in range(iters):
        prob = (design @ w).sigmoid()
        grad = design.T @ (prob - y) + ridge @ w
        hessian = (design * (prob * (1 - prob))[:, None]).T @ design + ridge
        delta = torch.linalg.solve(hessian, grad)
        w -= delta
        if delta.abs().amax().item() < tol:
            converged = True
            break
    return {"coef": w.cpu().numpy(), "converged": converged, "iters": index + 1}


def h2_covariates(f, Kpm, id1, id2, alpha, diag):
    features, keys = tensor(f, torch.float64), tensor(Kpm, torch.float64)
    alpha = tensor(alpha)
    ka, kb = keys[tensor(id1).long()], keys[tensor(id2).long()]
    rho = (ka * kb).sum(1).abs() / 48.0
    mix = alpha[:, None] * ka + (1 - alpha[:, None]) * kb
    eps = torch.linalg.vector_norm(features - mix, dim=1) / (48.0 ** 0.5)
    return {"beta": torch.minimum(alpha, 1 - alpha).double(), "rho": rho, "eps": eps,
            **{k: tensor(diag[k], torch.float64) for k in ("s", "g", "h", "k")}}


def fit_h2(cov, y, models, l2):
    result = {}
    for name, cols in models.items():
        X = torch.stack([cov[k] for k in cols], dim=1)
        mean, sd = X.mean(dim=0), X.std(dim=0, correction=0)
        sd = torch.where(sd > 0, sd, 1.0)
        fit = fit_logistic((X - mean) / sd, y, l2)
        result[name] = {"cols": cols, "mu": mean.cpu().numpy(), "sd": sd.cpu().numpy(), "fit": fit,
                        "converged": fit["converged"]}
    return {"models": result}


def predict_h2(fit, name, cov):
    model = fit["models"][name]
    X = torch.stack([cov[k] for k in model["cols"]], dim=1)
    X = (X - tensor(model["mu"])) / tensor(model["sd"])
    w = tensor(model["fit"]["coef"])
    return (w[0] + X @ w[1:]).sigmoid()


def per_pair_brier(p, y, inverse):
    idx = tensor(inverse).long()
    losses = (tensor(p, torch.float64) - tensor(y, torch.float64)).square()
    order = idx.argsort(stable=True)
    counts = idx.bincount()
    # Segment reduction avoids the atomic-add ordering of weighted CUDA bincount.
    return torch.segment_reduce(losses[order], "mean", lengths=counts)


def expected_calibration_error(p, y, bins):
    p, y = tensor(p, torch.float64), tensor(y, torch.float64)
    idx = (p * bins).long().clamp(max=bins - 1)
    by_bin = (idx[:, None] == torch.arange(bins, device=p.device)[None, :])
    return float((by_bin * (p - y)[:, None]).sum(0).abs().sum() / len(p))


def cp_upper(errors, n, delta):
    """Invert the exact binomial lower tail on CUDA in float64."""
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


def mcnemar_exact(x, y):
    x, y = tensor(x).bool(), tensor(y).bool()
    b, c = torch.stack(((x & ~y).sum(), (~x & y).sum())).tolist()
    n = b + c
    if n:
        terms = torch.arange(min(b, c) + 1, device=x.device, dtype=torch.float64)
        log_half = terms.new_tensor(0.5).log()
        p = float((2 * torch.logsumexp(_log_binomial_coeff(terms, n) + n * log_half, dim=0).exp()).clamp(max=1))
    else:
        p = 1.0
    return {"b_x_only": b, "c_y_only": c, "p": p}


def holm(p, alpha):
    """Holm step-down, retaining missing p values in the original family size."""
    names = sorted(name for name, value in p.items() if value is not None)
    results = {name: {"p": value, "p_holm": None, "reject": False} for name, value in p.items()}
    if names:
        values, order = tensor([p[name] for name in names], torch.float64).sort(stable=True)
        size = len(p) - torch.arange(len(names), device=values.device)
        adjusted = (size * values).clamp(max=1).cummax(dim=0).values
        rejected = (values <= alpha / size.double()).long().cumprod(dim=0).bool()
        for i, adj, reject in zip(order.tolist(), adjusted.tolist(), rejected.tolist()):
            results[names[i]].update(p_holm=adj, reject=reject)
    return results
