"""We recompute FI3 calibration, inference statistics and the paired bootstrap."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

TRANSFORMS = ("none", "jpeg80", "jpeg50", "resize05")
SEEDS = (11, 22, 33)
GROUPS = ("G0", "G1", "G2", "G3")
B = tuple(f"B_s{s}" for s in SEEDS)
LOCKED = tuple(f"J_s{s}" for s in SEEDS) + ("R0",)
MATCHED = tuple(m+"_k7" for m in LOCKED)
RAW = B + LOCKED
ALL = RAW + MATCHED
N = 45000


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha256_file(path):
    with path.open("rb") as handle:
        h = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_design(root):
    spec = read_json(root/"design.json")
    cfg, policies = spec["design"], spec["policies"]
    need(spec["original_lock_sha256"] == read_json(root/"lock_receipt.json")["sha256"],
         "Design and FI3 lock receipt disagree")
    need(cfg["n"] == N and tuple(cfg["groups"]) == GROUPS and tuple(cfg["seeds"]) == SEEDS,
         "Unexpected FI3 sample, groups or training seeds")
    need(cfg["primary"] == list(B) and cfg["matched"] == list(MATCHED)
         and cfg["locked"] == list(LOCKED) and set(policies) == set(ALL),
         "Unexpected FI3 policy set")
    need(cfg["calibration"]["per_group"] == 40000 and cfg["calibration"]["k"] == 7
         and cfg["alpha"] == .05 and cfg["original_floor"] == .05 and cfg["target"] == .055
         and cfg["far"] == .001 and cfg["bootstrap"] == dict(draws=20000, seed=90503),
         "Unexpected FI3 calibration or analysis settings")
    for family, tests, bounds, arms in [("original", 9, 28, RAW), ("expanded", 15, 44, ALL)]:
        need(cfg["branches"][family] == dict(tests=tests, bounds=bounds, methods=list(arms)),
             f"Unexpected FI3 family: {family}")
    for m in ALL:
        need(cfg["arms"][m] == policies[m]["source"] == m.removesuffix("_k7"),
             f"Wrong raw policy for {m}")
    return spec


def ids_tensor(value, n, device, name):
    x = torch.as_tensor(value, dtype=torch.long, device=device)
    need(x.shape == (n, 2), f"Wrong ID shape for {name}")
    need(bool(((x >= -1) & (x < 1024)).all()), f"Out-of-range ID for {name}")
    need(not bool(((x[:, 0] >= 0) & (x[:, 0] == x[:, 1])).any()), f"Duplicate ID for {name}")
    return x


def scores_tensor(value, n, device, name):
    x = torch.as_tensor(value, dtype=torch.float64, device=device)
    need(x.shape == (n,) and bool(x.isfinite().all()), f"Invalid score for {name}")
    return x


def labels(archive, n, keys, device):
    y = {k: torch.as_tensor(archive[k], device=device, dtype=torch.long) for k in keys}
    need(all(x.shape == (n,) for x in y.values()), "Unexpected label shape")
    need(torch.equal(y["pair"], torch.arange(n, device=device)), "Unexpected source pair order")
    return y


def errors(ids, truth):
    return ((ids >= 0) & (ids != truth["id1"][:, None]) & (ids != truth["id2"][:, None])).any(1)


def exact(ids, truth):
    a, b = truth["id1"], truth["id2"]
    return ((a >= 0) & (b >= 0) & (a != b) &
            (((ids[:, 0] == a) & (ids[:, 1] == b)) |
             ((ids[:, 0] == b) & (ids[:, 1] == a))))


def calibrate(root, spec, device):
    """We refit the seven matched cutoffs on CA2 and retain the four historical cutoffs."""
    n = spec["design"]["calibration"]["per_group"]
    k = spec["design"]["calibration"]["k"]
    errors_by_model = {m: {} for m in RAW}
    for group in GROUPS:
        with np.load(root/f"calibration/CA2_{group}.npz", allow_pickle=False) as data:
            y = labels(data, n, ("id1", "id2", "pair"), device)
            for m in RAW:
                ids = ids_tensor(data[m+"_ids"], n, device, m)
                score = scores_tensor(data[m+"_score"], n, device, m)
                errors_by_model[m][group] = score.masked_fill(~errors(ids, y), -torch.inf)
    policies = {}
    for m in ALL:
        params = spec["policies"][m]
        source = params["source"]
        by_group = errors_by_model[source]
        matched = m in B or m in MATCHED
        ranks = {g: float(v.topk(k+1).values[-1]) for g, v in by_group.items()} if matched else None
        tau = max(ranks.values()) if matched else float(params["tau"])
        need(math.isfinite(tau) and tau == params["tau"], f"CA2 cutoff mismatch for {m}")
        counts = {g: int((v > tau).sum()) for g, v in by_group.items()}
        need(counts == params["ca2_false_returns"], f"CA2 count mismatch for {m}")
        need(max(counts.values()) <= (k if matched else 1), f"CA2 allowance exceeded for {m}")
        policies[m] = dict(source=source, tau=tau, ca2_false_returns=counts,
                           mode="matched_k7" if matched else "original_lock", rank8=ranks)
    return policies


@lru_cache(maxsize=None)
def bound(errors_count, family, alpha, device):
    """We invert the binomial lower tail in float64, as in the original FI3 analysis."""
    if errors_count >= N:
        return 1.0
    lo = torch.zeros((), dtype=torch.float64, device=device)
    hi = torch.ones_like(lo)
    k = torch.arange(errors_count+1, dtype=torch.float64, device=device)
    coef = torch.lgamma(k.new_tensor(N+1)) - torch.lgamma(k+1) - torch.lgamma(N-k+1)
    target = torch.log(lo.new_tensor(alpha/family))
    for _ in range(56):
        p = (lo+hi)*0.5
        log_cdf = torch.logsumexp(coef + k*p.log() + (N-k)*(-p).log1p(), dim=0)
        above = log_cdf > target
        lo, hi = torch.where(above, p, lo), torch.where(above, hi, p)
    return float((lo+hi)*0.5)


def comparisons():
    for s in SEEDS:
        for ref in (f"J_s{s}", "R0", f"J_s{s}_k7", "R0_k7"):
            yield f"B_s{s}", ref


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


def bootstrap(wins, contrasts, cfg, device):
    # We draw one vector of pair indices with replacement for all contrasts in each replicate.
    rng = torch.Generator(device=device).manual_seed(cfg["seed"])
    d = torch.stack([wins[m].float()-wins[r].float() for m,r in contrasts])
    counts = []
    for start in range(0, cfg["draws"], 128):
        size = min(128, cfg["draws"]-start)
        if start % 2048 == 0:
            print("Shared bootstrap", start, "/", cfg["draws"], flush=True)
        ix = torch.randint(N, (size, N), device=device, generator=rng)
        freq = torch.zeros((size,N), device=device)
        freq.scatter_add_(1, ix, torch.ones_like(freq))
        counts.append(freq @ d.T)
    pp = torch.cat(counts).double()*(100/N)
    return torch.quantile(pp, pp.new_tensor([.025,.975]), dim=0).T.tolist()


def summarize(y, out, raw, top1, g):
    err = errors(out,y)
    size = (out >= 0).sum(1)
    any_true = ((out >= 0) & ((out == y["id1"][:,None]) | (out == y["id2"][:,None]))).any(1)
    row = dict(n=N, wrong=int(err.sum()), abstain=int((size == 0).sum()),
               single=int((size == 1).sum()), pairs=int((size == 2).sum()), lead=int(any_true.sum()),
               error_free_lead=int(((size > 0) & ~err).sum()))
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


def collect(root, pred, spec, settings, outdir, device):
    data, wins, records = {}, {}, {}
    index_path = pred.parent/"predictions.json"
    index = read_json(index_path) if index_path.exists() else None
    receipts = dict(lock=spec["original_lock_sha256"], design=sha256_file(root/"design.json"),
                    predictions={}, labels={}, calibration={}, index=None)
    if index is not None:
        need(index["lock"] == receipts["lock"], "FI3 prediction lock mismatch")
        receipts["index"] = sha256_file(index_path)
        receipts["seal"] = index.get("seal")
        if "calibration_sha256" in index:
            calibration = pred.parent/"calibration.json"
            need(index["calibration_sha256"] == sha256_file(calibration),
                 "Prediction calibration digest mismatch")
            supplied = read_json(calibration)
            for m in ALL:
                need(supplied[m]["tau"] == settings[m]["tau"], f"Prediction cutoff mismatch for {m}")
    for g in GROUPS:
        print("FI3", g, flush=True)
        path = pred/f"FI3_{g}.npz"
        query = root/f"queries/FI3_{g}.npz"
        receipts["labels"][g] = sha256_file(query)
        receipts["calibration"][g] = sha256_file(root/f"calibration/CA2_{g}.npz")
        receipts["predictions"][g] = sha256_file(path)
        if index is not None:
            need(index["groups"][g] == receipts["predictions"][g], f"Changed predictions for {g}")
        with np.load(query, allow_pickle=False) as lab:
            y = labels(lab, N, ("id1","id2","pair","t","grp","cond"), device)
            if g == "G2":
                weights = torch.as_tensor(lab["alpha"], device=device)
                need(weights.shape == (N,) and bool(weights.isfinite().all()), "Invalid blend weights")
                need(bool(((y["id1"] >= 0) & (y["id2"] >= 0) & (y["id1"] != y["id2"])).all()),
                     "G2 requires two distinct registered IDs")
        need(bool((y["grp"] == int(g[1])).all()) and bool(((y["t"] >= 0)&(y["t"] < 4)).all()),
             "Wrong group or transform")
        data[g] = {}
        with np.load(path, allow_pickle=False) as d:
            top1 = ids_tensor(d["top1"], N, device, g+"/top1")
            for m in ALL:
                source = settings[m]["source"]
                raw = ids_tensor(d[source+"_ids"], N, device, source)
                scores = scores_tensor(d[source+"_score"], N, device, source)
                out = raw.masked_fill(~(scores > settings[m]["tau"])[:, None], -1)
                need(torch.equal(out, ids_tensor(d[m+"_out"], N, device, m)),
                     f"Incorrect thresholded response in {g}/{m}")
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
                    if m in B or source == "R0":
                        chosen = (raw >= 0).any(1)
                        differs = (top1.sort(1).values != raw.sort(1).values).any(1)
                        row["candidate_disagreements"] = int((differs & chosen).sum())
                        row["nnls_top1_not_proposed"] = int((exact(top1, y) & ~exact(raw, y)).sum())
                        row["retention"] = (row["correct"]/row["nnls_top1_correct"]
                                            if row["nnls_top1_correct"] and not row["candidate_disagreements"]
                                            else None)
    np.savez_compressed(outdir/"outcomes.npz", **{k:v.cpu().numpy() for k,v in records.items()})
    return data, wins, receipts, strata(wins, records["transform"], weights)


def strata(wins, t, weights):
    masks = [(key, t == i) for i, key in enumerate(TRANSFORMS)]
    masks += [("processed", t != 0)]
    masks += [(f"weight={float(a):.2f}", weights == a) for a in torch.unique(weights)]
    masks += [("all", t >= 0)]
    results = {}
    for label, mask in masks:
        n = int(mask.sum())
        need(n > 0, f"Empty FI3 stratum {label}")
        counts = {m:int((mask & wins[m]).sum()) for m in ALL}
        def mean(models):
            return sum(counts[m] for m in models)/(len(models)*n)
        results[label] = dict(n=n, correct=counts, B=mean(B),
                              J=mean(tuple(f"J_s{s}_k7" for s in SEEDS)), R0=mean(("R0_k7",)))
    return results


def verdict(data, differences, family, design, device):
    spec = design["branches"][family]
    tests, size = spec["tests"], spec["bounds"]
    far, lower, effects = {}, {}, {}
    for m in spec["methods"]:
        far[m] = {}
        for g in GROUPS:
            hi = bound(data[g][m]["wrong"], size, design["alpha"], device)
            far[m][g] = dict(upper=hi, passed=hi <= design["far"])
        if m in B:
            lower[m] = 1.0-bound(N-data["G2"][m]["correct"], 2*tests, design["alpha"], device)
    for key, test in differences.items():
        if test["reference"] not in far:
            continue
        passed = (test["b_only"] > test["reference_only"] and
                  test["log_p"] < math.log(design["alpha"]/tests))
        effects[key] = dict(passed=passed,
                            adjusted_log_p=min(0.,test["log_p"]+math.log(tests)))
    need(len(effects)+len(B) == tests and len(far)*len(GROUPS) == size, "Wrong family")
    eligible = {m:all(v["passed"] for v in rows.values()) for m,rows in far.items()}
    floor = all(v > design["original_floor"] for v in lower.values())
    target = all(v > design["target"] for v in lower.values())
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

def report(obj, design, outdir):
    data, dif = obj["groups"], obj["differences"]
    orig, exp = obj["original"], obj["expanded"]
    lines = ["# FI3 independent confirmation of B", "",
             f"Original 5% family (9 tests, 28 bounds) **{orig['joint']}**",
             f"Expanded 5.5% family (15 tests, 44 bounds) **{exp['joint']}**", "",
             "We use the expanded decision for the joint claim. HOLD includes inconclusive evidence.",
             "We use the same 45,000 FI3 source pairs for every seed.",
             "We use the same CA2 error allowance for the matched policies.",
             "We count a nonempty response with no absent ID as an error-free lead.", "",
             "## Expanded endpoints", ""]
    for k,v in exp["endpoints"].items():
        lines.append(f"- {k} **{marker(v)}**")
    lines += ["", "## G2 recovery and output coverage", "",
              "|Policy|Threshold|Proposed correct|Rejected correct|Recovered|Rate|Single|Abstain|Any correct ID|Error-free leads|Pair precision|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ALL:
        a = data["G2"][m]
        pr = "NA" if a["precision"] is None else f"{a['precision']:.4%}"
        lines.append(f"|{m}|{obj['policies'][m]['tau']:.10g}|{a['proposed_correct']}|{a['rejected_correct']}|"
                     f"{a['correct']}|{a['recovery']:.4%}|{a['single']}|{a['abstention']:.4%}|{a['lead']}|{a['error_free_lead']}|{pr}|")
    lines += ["", "## Exact lower bounds", "", "|Seed model|Original|Expanded|Expanded > 5.5%|",
              "|---|---:|---:|---|"]
    for m in B:
        lo = exp["lower"][m]
        lines.append(f"|{m}|{orig['lower'][m]:.5%}|{lo:.5%}|{marker(lo > design['target'])}|")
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
              "We include the detailed counts, both multiplicity families and input digests in results.json.", ""]
    lines += ["## FI3-G2 matched recovery by stratum", "",
              "|Stratum|Pairs|B seed 11|B seed 22|B seed 33|B mean|J mean|R0|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, v in obj["strata"].items():
        entries = [str(v["correct"][m]) for m in B] + [f"{v[m]:.3%}" for m in ("B", "J", "R0")]
        lines.append("|"+"|".join([key, str(v["n"]), *entries])+"|")
    lines += ["", "## Candidate agreement and retention", "",
              "|Policy|Correct first choices|Lost before proposal|Lost at cutoff|Exact|Retained|Different candidate IDs among nonempty proposals|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m in (*B, "R0_k7"):
        row = data["G2"][m]
        fraction = "NA" if row["retention"] is None else f"{row['retention']:.3%}"
        lines.append(f"|{m}|{row['nnls_top1_correct']}|{row['nnls_top1_not_proposed']}|"
                     f"{row['rejected_correct']}|{row['correct']}|{fraction}|{row['candidate_disagreements']}|")
    lines += ["", "## Numerical environment", "",
              f"We drew {design['bootstrap']['draws']:,} paired bootstrap samples on "
              f"{obj['runtime']['device']} with PyTorch {obj['runtime']['torch']} "
              f"and seed {design['bootstrap']['seed']}.",
              "Random streams may differ across CPU and CUDA implementations. "
              "Bootstrap endpoints can therefore differ from the archived intervals.",
              "We use exact paired tests for decisions. We treat all subgroup rates as descriptive.", ""]
    (outdir/"report.md").write_text("\n".join(lines), encoding="utf-8")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory containing the FI3 design, CA2 scores and FI3 query records.")
    parser.add_argument("--predictions", type=Path,
                        help="Folder containing FI3_G0.npz through FI3_G3.npz. Default: ROOT/predictions.")
    parser.add_argument("--out", type=Path, required=True, help="New directory for numerical results.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu for a CPU replay.")
    root = args.root.resolve()
    pred = (args.predictions or root/"predictions").resolve()
    outdir = args.out.resolve()
    if outdir.exists():
        parser.error(f"Output directory already exists: {outdir}")
    spec = read_design(root)
    cfg = spec["design"]
    settings = calibrate(root, spec, device)
    outdir.mkdir(parents=True, exist_ok=False)
    data, wins, receipts, by_condition = collect(root, pred, spec, settings, outdir, device)
    pairs = list(comparisons())
    intervals = bootstrap(wins, pairs, cfg["bootstrap"], device)
    effects = {f"{m} - {r}":dict(method=m, reference=r, **paired(wins[m], wins[r]), ci_pp=ci)
               for (m, r), ci in zip(pairs, intervals, strict=True)}
    result = dict(inputs=receipts, policies=settings, groups=data, differences=effects, strata=by_condition,
                  outcome_sha256=sha256_file(outdir/"outcomes.npz"),
                  runtime=dict(torch=str(torch.__version__), cuda=torch.version.cuda, device=str(device),
                               gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None),
                  original=verdict(data, effects, "original", cfg, device),
                  expanded=verdict(data, effects, "expanded", cfg, device))
    write_json(outdir/"results.json", result)
    report(result, cfg, outdir)
    write_json(outdir/"complete.json", dict(state="COMPLETE", original=result["original"]["joint"],
               expanded=result["expanded"]["joint"], results=sha256_file(outdir/"results.json"),
               report=sha256_file(outdir/"report.md")))
    print("Expanded decision", result["expanded"]["joint"], outdir/"report.md")


if __name__ == "__main__":
    main()
