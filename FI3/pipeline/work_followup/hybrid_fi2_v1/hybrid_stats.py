"""CUDA counts and exploratory comparisons on the original FI2 population."""
from __future__ import annotations

import math
from functools import lru_cache

import torch

from hybrid_data import (ALL, GROUPS, JOINT, LEARNED, SEEDS, VARIANTS, accept,
                         labels, save_arrays)
from ss_followup.cuda_analysis import cp_upper

TRANSFORMS = ("none", "jpeg80", "jpeg50", "resize05")
PRIMARY = [*(f"H8_s{s}" for s in SEEDS), *JOINT, "R0"]
FAMILY = len(ALL) * len(GROUPS)
DRAWS = 20000
CA_DRAWS = 2000


def errors(ids, truth):
    return ((ids >= 0) & (ids != truth["id1"][:, None]) & (ids != truth["id2"][:, None])).any(1)


def exact(ids, truth):
    a, b = truth["id1"], truth["id2"]
    return ((a >= 0) & (b >= 0) & (a != b) &
            (((ids[:, 0] == a) & (ids[:, 1] == b)) |
             ((ids[:, 0] == b) & (ids[:, 1] == a))))


def wrong_scores(p, truth):
    bad = errors(p["ids"], truth) & ~p["invalid"] & p["score"].isfinite()
    return p["score"].masked_fill(~bad, -torch.inf)


def calibrate(split, outputs, fixed):
    # All methods share the same rows within a group. Sort by pair for paired resampling.
    wrong = {}
    invalid = {}
    for g in GROUPS:
        y = labels(split, g)
        align = y["pair"].argsort()
        for name, p in outputs[g][0].items():
            wrong.setdefault(name, {})[g] = wrong_scores(p, y)[align]
            invalid.setdefault(name, {})[g] = int(p["invalid"].sum())
    rank = 2 if split == "CA2" else 1
    meta, taus = {}, {}
    for name, by_group in wrong.items():
        per = {g: float(x.topk(rank).values[-1]) for g, x in by_group.items()}
        tau = fixed[name] if name in fixed else max(per.values())
        taus[name] = tau
        meta[name] = dict(tau=tau, from_original_lock=name in fixed, per_group_tau=per,
                          wrong_accepted={g: int((x > tau).sum()) for g, x in by_group.items()},
                          invalid=invalid[name])
    return taus, meta, {m: wrong[m] for m in PRIMARY if m in wrong}


@lru_cache(maxsize=128)
def upper(n, k):
    return cp_upper(k, n, .05 / FAMILY)


def counts(flags, mask):
    names = list(flags)
    arr = torch.stack([flags[k] for k in names])
    values = (arr & mask[None]).sum(1).tolist()
    den = int(mask.sum())
    row = dict(n=den, **dict(zip(names, values)))
    row.update(recovery=row["exact"] / den if den else None,
               lead_rate=row["lead"] / den if den else None,
               precision=row["exact"] / row["returned_pair"] if row["returned_pair"] else None,
               abstention=row["empty"] / den if den else None)
    return row


def diagnostic_flags(name, y, pred, out, listed, in_rank, top1):
    full = exact(out, y)
    proposed = exact(pred["ids"], y)
    n_ids = (out >= 0).sum(1)
    bad = errors(out, y)
    candidate = listed
    if name in LEARNED:
        variant, _ = LEARNED[name]
        candidate = top1 if VARIANTS[variant][0] == 1 else in_rank
    return dict(top32=listed, nnls_top1=top1, nnls_top8=in_rank, eligible=candidate,
                proposed_correct=proposed, search_loss=~candidate,
                decision_loss=candidate & ~proposed, acceptance_loss=proposed & ~full,
                exact=full, empty=n_ids == 0, returned_pair=n_ids == 2,
                correct_single=(n_ids == 1) & ~bad, lead=(n_ids > 0) & ~bad,
                wrong=bad, invalid=pred["invalid"])


def masks(y):
    t = y["t"]
    return {"all": torch.ones_like(t, dtype=torch.bool), "processed": t != 0,
            **{v: t == k for k, v in enumerate(TRANSFORMS)}}


def measure(split, outputs, taus, path):
    group_stats, recovery, successes, correct_scores = {}, {}, {}, {}
    slices = {}
    for g in GROUPS:
        y = labels(split, g)
        preds, idx, pairs = outputs[g]
        if g == "G2":
            slices = masks(y)
            a, b = y["id1"][:, None], y["id2"][:, None]
            listed = idx.eq(a).any(1) & idx.eq(b).any(1)
            hit = ((pairs[:, :, 0].eq(a) & pairs[:, :, 1].eq(b)) |
                   (pairs[:, :, 0].eq(b) & pairs[:, :, 1].eq(a)))
        rows = {k: y[k] for k in ("pair", "t")}
        for name, p in preds.items():
            out = accept(p, taus[name])
            bad = errors(out, y)
            k, n = int(bad.sum()), len(out)
            r = dict(errors=k, n=n, far=k/n, invalid=int(p["invalid"].sum()))
            if split == "FI2":
                r.update(cp_upper=upper(n, k), far_ok=upper(n, k) <= .001)
            group_stats.setdefault(name, {})[g] = r
            rows[name + "_far"] = bad
            if g == "G2":
                flags = diagnostic_flags(name, y, p, out, listed, hit.any(1), hit[:, 0])
                successes[name] = flags["exact"]
                correct_scores[name] = p["score"][flags["proposed_correct"]]
                recovery[name] = {label: counts(flags, mask) for label, mask in slices.items()}
                for key in ("exact", "eligible", "proposed_correct", "acceptance_loss", "lead"):
                    rows[f"{name}_{key}"] = flags[key]
        save_arrays(path / f"{split}_{g}_outcomes.npz", rows)
    return dict(groups=group_stats, g2=recovery), successes, slices, correct_scores


def compare_pairs(successes, slices, progress):
    # The bootstrap shares each query draw between both methods and between comparisons.
    comparisons = {}
    for seed in SEEDS:
        name = f"H8_s{seed}"
        for comp in (f"J_s{seed}", "R0", f"J_pair_s{seed}", f"H1_s{seed}", f"H8_base_s{seed}"):
            x, y = successes[name], successes[comp]
            detail = {}
            for label, mask in slices.items():
                n, a, b, both = torch.stack([mask.sum(), (x & ~y & mask).sum(),
                                             (y & ~x & mask).sum(), (x & y & mask).sum()]).tolist()
                detail[label] = dict(n=n, hybrid_only=a, control_only=b, both=both,
                                     neither=n-a-b-both, gain=a-b,
                                     delta_pp=100*(a-b)/n if n else None,
                                     discordant_fraction=(a+b)/n if n else None)
            overall = detail["all"]
            a, b = overall["hybrid_only"], overall["control_only"]
            terms = torch.arange(min(a, b)+1, dtype=torch.float64, device=x.device)
            total = terms.new_tensor(a+b)
            logtail = torch.logsumexp((total+1).lgamma() - (terms+1).lgamma()
                                      - (total-terms+1).lgamma(), 0)
            lp = float((logtail + (1-total)*math.log(2)).clamp(max=0) / math.log(10))
            power = math.floor(lp)
            overall["mcnemar_two_sided_raw"] = f"{10**(lp-power):.8f}e{power:+d}"
            overall["log10_raw_p"] = lp
            comparisons[name + "_vs_" + comp] = detail
    # Each FI2 query contributes -1, 0, or +1. Store all contrasts in one byte per cell.
    diffs = torch.stack([successes[a].to(torch.int8) - successes[b].to(torch.int8)
                         for a, b in (k.split("_vs_") for k in comparisons)], dim=1)
    n = len(diffs)
    rng = torch.Generator(device=diffs.device).manual_seed(89327)
    draws = torch.empty((DRAWS, len(comparisons)), dtype=torch.float64, device=diffs.device)
    step = 128
    for start in range(0, DRAWS, step):
        stop = min(DRAWS, start+step)
        ii = torch.randint(n, (stop-start, n), device=diffs.device, generator=rng)
        draws[start:stop] = diffs[ii].sum(1, dtype=torch.int32).double() * (100.0 / n)
        progress(stop, DRAWS)
    ci = torch.quantile(draws, draws.new_tensor([.025, .975]), dim=0).T.tolist()
    for detail, bounds in zip(comparisons.values(), ci):
        detail["all"]["paired_ci95_pp"] = bounds
    return comparisons


def calibration_sensitivity(wrong, correct_scores, progress):
    # Shared CA2 pair resampling across methods/groups. Fixed FI2 proposals.
    # Only correct pre-threshold proposals can contribute to post-threshold exact recovery.
    n = len(wrong["R0"]["G2"])
    w = torch.stack([torch.stack([wrong[m][g] for g in GROUPS]) for m in PRIMARY])
    engine = torch.Generator(device=w.device).manual_seed(89328)
    samples = w.new_empty((CA_DRAWS, len(PRIMARY)))
    for i in range(0, CA_DRAWS, 16):
        end = min(i+16, CA_DRAWS)
        idx = torch.randint(n, (end-i, n), device=w.device, generator=engine)
        # Combine the groups only after extracting each group's second highest wrong score.
        samples[i:end] = w[:, :, idx].topk(2, dim=-1).values[..., 1].amax(dim=1).T
        progress(end, CA_DRAWS)
    ranks = torch.tensor([round((CA_DRAWS-1)*p) for p in (.025, .5, .975)],
                         device=w.device, dtype=torch.long)
    result, totals = {}, {}
    for j, name in enumerate(PRIMARY):
        t = samples[:, j].contiguous()
        score = correct_scores[name].sort().values
        totals[name] = len(score) - torch.searchsorted(score, t, right=True)
        result[name] = dict(tau=t.sort().values[ranks].tolist(),
                            fi2_exact=totals[name].sort().values[ranks].tolist())
    for seed in SEEDS:
        h = f"H8_s{seed}"
        result[h]["paired_gain_counts"] = {
            other: (totals[h]-totals[other]).sort().values[ranks].tolist()
            for other in (f"J_s{seed}", "R0")}
    return result


def screen(fi, contrasts):
    """This decision never schedules a new evaluation or changes the original verdicts."""
    success = fi["g2"]
    criteria = {}
    for s in SEEDS:
        h = f"H8_s{s}"
        ref = f"J_s{s}"
        r = success[h]["all"]
        criteria[f"{h}_at_least_5.5pct"] = 1000*r["exact"] >= 55*r["n"]
        for cmp in (ref, "R0"):
            criteria[f"{h}_above_{cmp}"] = contrasts[f"{h}_vs_{cmp}"]["all"]["gain"] > 0
            if s == 33:
                criteria[f"{h}_processed_above_{cmp}"] = contrasts[f"{h}_vs_{cmp}"]["processed"]["gain"] > 0
    for name in PRIMARY:
        criteria[f"{name}_all_group_far"] = all(fi["groups"][name][g]["far_ok"] for g in GROUPS)
    effect = {f"seed_{s}": contrasts[f"H8_s{s}_vs_J_pair_s{s}"]["all"]["gain"] for s in SEEDS}
    return dict(status="PASS" if all(criteria.values()) else "HOLD", criteria=criteria,
                failed=[k for k, v in criteria.items() if not v],
                worst_seed_rate=min(success[f"H8_s{s}"]["all"]["recovery"] for s in SEEDS),
                excess_vs_pair_only_j=effect,
                ahead_of_pair_only_j_at_all_seeds=all(value > 0 for value in effect.values()),
                extra_far_failures=[name for name in ALL if name not in PRIMARY and
                                    not all(row["far_ok"] for row in fi["groups"][name].values())],
                invalid_rows={m: sum(r["invalid"] for r in groups.values()) for m, groups in fi["groups"].items()})
