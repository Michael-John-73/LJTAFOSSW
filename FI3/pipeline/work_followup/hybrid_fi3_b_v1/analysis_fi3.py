"""FI3 scoring on the indexed, fully materialized predictions of all eleven policies."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch

from study import (ALL, B, BRANCHES, DESIGN, GROUPS, LOCK, N, ORIGIN, OUT, RAW, SEEDS,
                   need, checked, freeze, sha256_file, read_json, now, progress)
from generation import SEAL, check_seal, engine
from decisions import PRED_INDEX, check_predictions, pred_path
from hybrid_data import gpu, save_arrays
from hybrid_stats import exact, errors
from ss_followup.cuda_analysis import cp_upper
from prc_ss.manifests import TRANSFORMS

RESULT = OUT/"results.json"
REPORT = OUT/"report.md"
FINAL = OUT/"complete.json"


def comparisons():
    for s in SEEDS:
        for ref in (f"J_s{s}", "R0", f"J_s{s}_k7", "R0_k7"):
            yield f"B_s{s}", ref


@lru_cache(maxsize=None)
def bound(errors_count, family):
    return cp_upper(errors_count, N, DESIGN["alpha"]/family)


def paired(x, y):
    b, c = torch.stack(((x & ~y).sum(), (y & ~x).sum())).tolist()
    n = b+c
    logp = 0.
    if n:
        i = torch.arange(min(b,c)+1, device=x.device, dtype=torch.float64)
        terms = torch.lgamma(i.new_tensor(n+1)) - torch.lgamma(i+1) - torch.lgamma(n-i+1)
        logp = min(0., float(torch.logsumexp(terms, 0)) - (n-1)*math.log(2.))
    return dict(b_only=b, reference_only=c, delta_pp=100*(b-c)/N, log_p=logp,
                p=math.exp(logp) if logp > -708 else None)


def bootstrap(wins, contrasts):
    # One vector of resampled source pairs per draw, shared by all policies and seeds.
    cfg = DESIGN["bootstrap"]
    rng = torch.Generator(device="cuda").manual_seed(cfg["seed"])
    d = torch.stack([wins[m].float()-wins[r].float() for m,r in contrasts])
    counts = []
    for start in progress.bar(range(0, cfg["draws"], 128), desc="Paired bootstrap", unit="block"):
        size = min(128, cfg["draws"]-start)
        ix = torch.randint(N, (size, N), device="cuda", generator=rng)
        freq = torch.zeros((size,N), device="cuda")
        freq.scatter_add_(1, ix, torch.ones_like(freq))
        counts.append(freq @ d.T)
    pp = torch.cat(counts).double()*(100/N)
    return torch.quantile(pp, pp.new_tensor([.025,.975]), dim=0).T.tolist()


def summarize(y, out, raw, top1, g):
    err = errors(out,y)
    size = (out >= 0).sum(1)
    any_true = ((out >= 0) & ((out == y["id1"][:,None]) | (out == y["id2"][:,None]))).any(1)
    row = dict(n=N, wrong=int(err.sum()), abstain=int((size == 0).sum()),
               single=int((size == 1).sum()), pairs=int((size == 2).sum()), lead=int(any_true.sum()))
    row.update(far=row["wrong"]/N, abstention=row["abstain"]/N)
    win = exact(out,y)
    if g == "G2":
        proposed = exact(raw,y)
        row.update(correct=int(win.sum()), recovery=float(win.double().mean()),
                   precision=int(win.sum())/row["pairs"] if row["pairs"] else None,
                   nnls_top1_correct=int(exact(top1,y).sum()), proposed_correct=int(proposed.sum()),
                   rejected_correct=int((proposed & ~win).sum()))
        subsets = {TRANSFORMS[t]:y["t"] == t for t in range(4)}
        subsets["processed"] = y["t"] != 0
        by = {}
        for key, mask in subsets.items():
            total = int(mask.sum())
            good = int((win & mask).sum())
            by[key] = dict(n=total, correct=good, recovery=good/total if total else None,
                           wrong=int((err & mask).sum()), abstain=int(((size == 0)&mask).sum()))
        row["by_transform"] = by
    return row, win, err


def collect(run):
    data, wins, records = {}, {}, {}
    for g in progress.bar(GROUPS, desc="Indexed FI3 outcomes", unit="group"):
        with np.load(engine.query_path(run,"FI3_"+g), allow_pickle=False) as lab:
            y = {k:gpu(lab[k], torch.long) for k in ("id1","id2","pair","t","grp","cond")}
        need(torch.equal(y["pair"], torch.arange(N,device="cuda")), "Unexpected FI3 pair index")
        need(bool((y["grp"] == int(g[1])).all()) and bool(((y["t"] >= 0)&(y["t"] < 4)).all()),
             "Wrong group or transform")
        if g == "G2":
            need(bool(((y["id1"] >= 0)&(y["id2"] >= 0)&(y["id1"] != y["id2"])).all()),
                 "A G2 query lacks two distinct registered IDs")
        data[g] = {}
        with np.load(pred_path(g), allow_pickle=False) as d:
            top1 = gpu(d["top1"], torch.long)
            for m in ALL:
                out = gpu(d[m+"_out"], torch.long)
                raw = gpu(d[ORIGIN[m]+"_ids"], torch.long)
                row, win, err = summarize(y, out, raw, top1, g)
                data[g][m] = row
                records[m+"_"+g+"_error"] = err
                if g == "G2":
                    wins[m] = win
                    records[m+"_correct"] = win
                    records[m+"_abstain"] = (out < 0).all(1)
                    records[m+"_single"] = (out >= 0).sum(1) == 1
                    records["transform"] = y["t"]
                    records["pair"] = y["pair"]
                    records["condition"] = y["cond"]
    save_arrays(OUT/"outcomes.npz", records)
    return data, wins


def verdict(data, differences, family):
    spec = BRANCHES[family]
    tests, size = spec["tests"], spec["bounds"]
    far, lower, effects = {}, {}, {}
    for m in spec["methods"]:
        far[m] = {}
        for g in GROUPS:
            hi = bound(data[g][m]["wrong"], size)
            far[m][g] = dict(upper=hi, passed=hi <= DESIGN["far"])
        if m in B:
            lower[m] = 1.0-bound(N-data["G2"][m]["correct"], 2*tests)
    for key, test in differences.items():
        if test["reference"] not in far:
            continue
        passed = (test["b_only"] > test["reference_only"] and
                  test["log_p"] < math.log(DESIGN["alpha"]/tests))
        effects[key] = dict(passed=passed,
                            adjusted_log_p=min(0.,test["log_p"]+math.log(tests)))
    need(len(effects)+len(B) == tests and len(far)*len(GROUPS) == size, "Wrong family")
    eligible = {m:all(v["passed"] for v in rows.values()) for m,rows in far.items()}
    floor = all(v > DESIGN["original_floor"] for v in lower.values())
    target = all(v > DESIGN["target"] for v in lower.values())
    acceptable = all(eligible[m] for m in B)
    def vs(controls):
        selected = [k for k in effects if differences[k]["reference"] in controls]
        need(len(selected) == 3, "Missing seed comparison")
        return acceptable and all(eligible[ref] for ref in controls) and all(effects[k]["passed"] for k in selected)
    specific = dict(B_above_5pct=acceptable and floor, B_above_5_5pct=acceptable and target,
                    B_vs_locked_J=vs([f"J_s{s}" for s in SEEDS]),
                    B_vs_locked_R0=vs(["R0"]))
    if family == "expanded":
        specific.update(B_vs_matched_J=vs([f"J_s{s}_k7" for s in SEEDS]),
                        B_vs_matched_R0=vs(["R0_k7"]))
        specific["both_R0_comparisons"] = specific["B_vs_locked_R0"] and specific["B_vs_matched_R0"]
    joint = (floor if family == "original" else target) and all(eligible.values()) and all(
        rec["passed"] for rec in effects.values())
    return dict(tests=tests, bounds=size, lower=lower, far=far, eligible=eligible, comparisons=effects,
                endpoints=specific, joint="PASS" if joint else "HOLD")


def pstr(logp):
    if logp > -12:
        return f"{math.exp(logp):.6g}"
    exp = math.floor(logp/math.log(10))
    return f"{math.exp(logp-exp*math.log(10)):.5f}e{exp}"


def marker(passed):
    return "PASS" if passed else "HOLD"

def report(obj):
    data, dif = obj["groups"], obj["differences"]
    orig, exp = obj["original"], obj["expanded"]
    lines = ["# FI3 independent confirmation of B", "",
             f"Original 5% family (9 tests, 28 bounds) **{orig['joint']}**",
             f"Expanded 5.5% family (15 tests, 44 bounds) **{exp['joint']}**", "",
             "The expanded decision governs the joint claim. HOLD includes inconclusive evidence.",
             "We evaluated 45,000 fresh source pairs once. All seeds share these pairs.",
             "The k7 policies use the same CA2 error budget. J and R0 retain singleton outputs.",
             "These results do not change the original J study or its exploratory conclusions.", "",
             "## Expanded endpoints", ""]
    for k,v in exp["endpoints"].items():
        lines.append(f"- {k} **{marker(v)}**")
    lines += ["", "## G2 recovery and output coverage", "",
              "|Policy|Threshold|Proposed correct|Rejected correct|Recovered|Rate|Single|Abstain|Any correct ID|Pair precision|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ALL:
        a = data["G2"][m]
        pr = "NA" if a["precision"] is None else f"{a['precision']:.4%}"
        lines.append(f"|{m}|{obj['policies'][m]['tau']:.10g}|{a['proposed_correct']}|{a['rejected_correct']}|"
                     f"{a['correct']}|{a['recovery']:.4%}|{a['single']}|{a['abstention']:.4%}|{a['lead']}|{pr}|")
    lines += ["", "## Exact lower bounds", "", "|Seed model|Original|Expanded|Expanded > 5.5%|",
              "|---|---:|---:|---|"]
    for m in B:
        lo = exp["lower"][m]
        lines.append(f"|{m}|{orig['lower'][m]:.5%}|{lo:.5%}|{marker(lo > DESIGN['target'])}|")
    lines += ["", "## Paired comparisons", "",
              "Intervals are descriptive paired bootstrap intervals. Decisions use two-sided exact McNemar tests.",
              "", "|B minus reference|B only|Reference only|Difference (pp)|95% CI (pp)|Raw P|Expanded adjusted P|Expanded test|",
              "|---|---:|---:|---:|---|---:|---:|---|"]
    for k,v in dif.items():
        t = exp["comparisons"][k]
        a,b = v["ci_pp"]
        lines.append(f"|{k}|{v['b_only']}|{v['reference_only']}|{v['delta_pp']:+.4f}|[{a:+.4f}, {b:+.4f}]|"
                     f"{pstr(v['log_p'])}|{pstr(t['adjusted_log_p'])}|{marker(t['passed'])}|")
    lines += ["", "## Misattribution", "",
              "Each cell shows the error count and one-sided exact upper bound, adjusted across 44 cells.",
              "", "|Policy|G0|G1|G2|G3|Eligible|", "|---|---:|---:|---:|---:|---|"]
    for m in ALL:
        fields = [f"{data[g][m]['wrong']} ({exp['far'][m][g]['upper']:.5%})" for g in GROUPS]
        lines.append("|"+"|".join([m,*fields,marker(exp["eligible"][m])])+"|")
    lines += ["", "## Descriptive G2 recovery by transform", "",
              "|Policy|None|JPEG 80|JPEG 50|Resize 50%|All processed|","|---|---:|---:|---:|---:|---:|"]
    for m in ALL:
        by = data["G2"][m]["by_transform"]
        parts = [f"{by[k]['correct']}/{by[k]['n']}" for k in (*TRANSFORMS[:4], "processed")]
        lines.append("|"+"|".join([m,*parts])+"|")
    lines += ["", "The group-level error bound does not establish the same bound for each transform.",
              "Recovery describes two correct IDs. It does not measure the value of a single lead.",
              "The detailed counts, both multiplicity families and the input receipts are in results.json.", ""]
    tmp = REPORT.with_suffix(".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(REPORT)


def score(run, settings):
    check_seal(run)
    check_predictions()
    receipts = dict(lock=sha256_file(LOCK), seal=sha256_file(SEAL), predictions=sha256_file(PRED_INDEX))
    freeze(OUT/"evaluation_started.json", receipts)
    if not RESULT.exists():
        data, wins = collect(run)
        pairs = list(comparisons())
        intervals = bootstrap(wins, pairs)
        effects = {f"{m} - {r}":dict(method=m, reference=r,
                   **paired(wins[m], wins[r]), ci_pp=intervals[i]) for i,(m,r) in enumerate(pairs)}
        result = dict(inputs=receipts, policies=settings, groups=data, differences=effects,
                      outcome_sha256=sha256_file(OUT/"outcomes.npz"),
                      original=verdict(data,effects,"original"), expanded=verdict(data,effects,"expanded"))
        freeze(RESULT, result)
    result = read_json(RESULT)
    need(result["inputs"] == receipts, "Evaluation does not match frozen inputs")
    checked(OUT/"outcomes.npz", result["outcome_sha256"])
    report(result)
    freeze(FINAL, dict(state="COMPLETE", original=result["original"]["joint"],
                       expanded=result["expanded"]["joint"], results=sha256_file(RESULT),
                       report=sha256_file(REPORT)))
    print("Expanded decision", result["expanded"]["joint"], REPORT)
