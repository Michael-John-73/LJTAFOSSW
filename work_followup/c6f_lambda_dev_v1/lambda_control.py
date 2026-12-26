"""We select the penalty on development data and fix it before FI2 evaluation."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import math
import subprocess
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "ss_overlap_followup_v1"
sys.path.insert(0, str(ROOT / "src"))
from prc_ss import cands, judges
from ss_followup import cuda_analysis as ca
from ss_followup.common import derived_seed

GRID = (0., .005, .01, .02, .03, .04, .05, .075, .10, .125, .15, .175,
        .20, .225, .25, .30, .35, .40, .45, .50, .60, .75, 1.00)
GROUPS = ("G0", "G1", "G2", "G3")
SEEDS = (11, 22, 33)
SPLIT_SEED = 80404
B = 20000
ALPHA = .05
TARGET = .001
SCREEN_FAMILY = len(GRID) * len(GROUPS)
FI2_FAMILY = 104 + len(GROUPS)
BATCH = 4096


def log(i, message):
    print(f"[{'#' * i}{'.' * (20 - i)}] {5 * i:3d}% {datetime.now():%H:%M:%S} {message}", flush=True)
    if i in (1, 6, 10, 14, 18):
        subprocess.run(["nvidia-smi.exe", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader"], check=False)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and value == -math.inf:
        return "-inf"
    return value


def save(path, data):
    path.write_text(json.dumps(json_safe(data), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_gpu(source, dtype=None):
    return torch.as_tensor(source, dtype=dtype, device="cuda")


def load_split(split, group):
    name = f"{split}_{group}"
    if split == "DV":
        directory = ROOT / "work" / "data"
        feat = directory / "features" / "open"
        manifest = directory / "manifests"
    else:
        directory = BASE / "data"
        feat = directory / ("features" if split == "CA2" else "sealed/features")
        manifest = directory / ("manifests" if split == "CA2" else "sealed/queries")
    f = load_gpu(np.load(feat / f"{name}.npy", allow_pickle=False), torch.float32)
    with np.load(manifest / f"queries_{name}.npz", allow_pickle=False) as q:
        a, b, pair = (load_gpu(q[k], torch.long) for k in ("id1", "id2", "pair"))
    n = {"DV": 2000, "CA2": 40000, "FI2": 50000}[split]
    if f.shape != (n, 48) or any(x.shape != (n,) for x in (a, b, pair)):
        raise ValueError(f"Unexpected feature or label shape for {name}")
    if pair.unique().numel() != n or not f.isfinite().all():
        raise ValueError(f"Non-unique pair rows or nonfinite features for {name}")
    return f, a, b, pair


def predict(f, keys, grid):
    n = len(f)
    ids = torch.empty((len(grid), n, 2), device="cuda", dtype=torch.long)
    scores = torch.empty((len(grid), n, 2), device="cuda", dtype=torch.float64)
    for start in range(0, n, BATCH):
        sl = slice(start, start+BATCH)
        packed = cands.pack(f[sl], keys, 32)
        for index, penalty in enumerate(grid):
            result = judges.rule_ls(packed, penalty)
            ids[index, sl] = result["ids"]
            scores[index, sl] = result["score"]
    if not scores.isfinite().all():
        raise FloatingPointError("Nonfinite R_LS score")
    return ids, scores


def accepted(ids, scores, threshold):
    return torch.where((ids >= 0) & (scores > threshold), ids, -1)


def metrics(out, a, b, family, cache, *, recovery=False):
    n = len(out)
    bad = ((out >= 0) & (out != a[:, None]) & (out != b[:, None])).any(1)
    errors = int(bad.sum())
    key = (n, errors, family)
    if key not in cache:
        cache[key] = ca.cp_upper(errors, n, ALPHA / family)
    result = dict(n=n, wrong=errors, far=errors/n, upper=cache[key], ok=cache[key]<=TARGET)
    if recovery:
        exact = ca.full_match(out, a, b)
        result.update(exact=int(exact.sum()), exact_rate=float(exact.double().mean()))
    else:
        exact = None
    return result, bad, exact


def development(keys, method):
    gen = torch.Generator(device="cuda").manual_seed(SPLIT_SEED)
    permutation = torch.randperm(40000, generator=gen, device="cuda")
    fit, screen = permutation[:20000], permutation[20000:]
    partitions = torch.full_like(permutation, -1)
    partitions[fit], partitions[screen] = 0, 1
    fit_wrong = [dict() for _ in GRID]
    full_wrong = [dict() for _ in GRID]
    screening = {}
    for g_index, g in enumerate(GROUPS):
        f, a, b, pair = load_split("CA2", g)
        ids_by_lambda, score_by_lambda = predict(f, keys, GRID)
        fit_rows = (partitions[pair] == 0).nonzero(as_tuple=True)[0]
        screen_rows = (partitions[pair] == 1).nonzero(as_tuple=True)[0]
        if len(fit_rows) != 20000 or len(screen_rows) != 20000:
            raise ValueError(f"Unbalanced CA2 pair split for {g}")
        for i, (ids, scores) in enumerate(zip(ids_by_lambda, score_by_lambda)):
            wrong = ca.wrong_scores(ids, scores, a, b)
            fit_wrong[i][g] = wrong[fit_rows]
            full_wrong[i][g] = wrong
        screening[g] = ids_by_lambda[:, screen_rows], score_by_lambda[:, screen_rows], a[screen_rows], b[screen_rows]
        log(3 + g_index, f"CA2 {g}, 23 penalties, 20,000 calibration + 20,000 screening")
    np.savez_compressed(HERE / "ca2_partition.npz", calibration_pairs=fit.cpu().numpy(),
                        screening_pairs=screen.cpu().numpy())
    f,a,b,_=load_split("DV", "G2")
    dv_ids, dv_score = predict(f,keys,GRID)
    records = []
    cache = {}
    for i, penalty in enumerate(GRID):
        info = ca.select_tau(fit_wrong[i], 1)
        screen_threshold = info["tau"]
        deployment_calibration = ca.select_tau(full_wrong[i], 1)
        threshold = deployment_calibration["tau"]
        if threshold < screen_threshold:
            raise RuntimeError("Full CA2 calibration cannot relax the screening threshold")
        by_group = {}
        for g, (ids, scores, truth_a, truth_b) in screening.items():
            out = accepted(ids[i], scores[i], screen_threshold)
            by_group[g], _, _ = metrics(out, truth_a, truth_b, SCREEN_FAMILY, cache, recovery=(g=="G2"))
        dv_exact = int(ca.full_match(accepted(dv_ids[i], dv_score[i], threshold), a, b).sum())
        proposed = int(ca.full_match(dv_ids[i], a, b).sum())
        records.append(dict(penalty=penalty, threshold=threshold, ca2_fit=info,
                            ca2_full=deployment_calibration, ca2_screen=by_group, eligible=all(v["ok"] for v in by_group.values()),
                            dv_g2_n=len(a), dv_g2_exact=dv_exact, dv_g2_proposed=proposed,
                            dv_g2_rate=dv_exact/len(a)))
    eligible = [r for r in records if r["eligible"]]
    save(HERE / "development.json", records)
    if not eligible:
        raise RuntimeError("No penalty meets the development FAR criterion. FI2 was not opened.")
    best = min(eligible, key=lambda r: (-r["dv_g2_exact"], r["penalty"]))
    lock = dict(record=best, method=method, eligible_count=len(eligible),
                development_sha256=hashlib.sha256((HERE/"development.json").read_bytes()).hexdigest(),
                locked=datetime.now().astimezone().isoformat())
    save(HERE / "selection_lock.json", lock)
    log(10, f'LOCK: lambda={best["penalty"]:.3f}, tau={best["threshold"]:.8g}, '
            f'DV G2={best["dv_g2_exact"]}/{best["dv_g2_n"]}, eligible={len(eligible)}/{len(GRID)}')
    return lock


def compare(x, y, seed):
    counts = torch.stack(((x & ~y).sum(), (~x & y).sum(), (x & y).sum(), (~x & ~y).sum())).tolist()
    j_only, ls_only, both, neither = counts
    discordant = j_only + ls_only
    k = torch.arange(min(j_only, ls_only) + 1, dtype=torch.float64, device="cuda")
    n = k.new_tensor(discordant)
    log_p = (torch.logsumexp((n+1).lgamma()-(k+1).lgamma()-(n-k+1).lgamma(), 0)
             + (1-n)*k.new_tensor(2).log()).clamp(max=0.) / k.new_tensor(10).log()
    dist = x.double() - y.double()
    generator = torch.Generator(device="cuda").manual_seed(seed)
    boot = torch.empty(B, dtype=torch.float64, device="cuda")
    for offset in range(0, B, 500):
        sample = torch.randint(len(x), (500, len(x)), generator=generator, device="cuda")
        boot[offset:offset+500] = dist[sample].mean(1)
    return dict(j_only=j_only, ls_only=ls_only, both=both, neither=neither,
                gain_pp=100*float(dist.mean()), ci95_pp=(torch.quantile(boot, boot.new_tensor([.025,.975]))*100).tolist(),
                bootstrap_draws=B, bootstrap_seed=seed, log10_p=float(log_p), p=scientific(float(log_p)))


def scientific(log10):
    exponent = math.floor(log10)
    return f"{10**(log10-exponent):.6f}e{exponent:+d}"


def fi2(keys, lock, started):
    penalty, threshold = (float(lock["record"][k]) for k in ("penalty", "threshold"))
    archived = read(BASE / "evaluation" / "far_bounds.json")["configs"]
    comparisons = {}
    metrics_by_method = {k: {} for k in ("R_LS_dev", *(f"J_s{s}" for s in SEEDS))}
    joint = {s: np.load(BASE/"evaluation"/"predictions"/f"FI2_J_s{s}.npz",allow_pickle=False) for s in SEEDS}
    cache = {}
    rows = {}
    try:
        for i,g in enumerate(GROUPS):
            f,a,b,pair=load_split("FI2",g)
            ids,scores=predict(f,keys,(penalty,))
            out=accepted(ids[0],scores[0],threshold)
            group,bad,exact=metrics(out,a,b,FI2_FAMILY,cache,recovery=(g=="G2"))
            metrics_by_method["R_LS_dev"][g] = group
            rows["R_LS_dev_"+g+"_far"] = bad.cpu().numpy()
            if g=="G2":
                rows["G2_pair"] = pair.cpu().numpy()
                rows["R_LS_dev_G2_exact"] = exact.cpu().numpy()
                rows["R_LS_dev_G2_proposed"] = ca.full_match(ids[0],a,b).cpu().numpy()
            for s,z in joint.items():
                name=f"J_s{s}"
                js,bad,j_exact=metrics(load_gpu(z[g+"_out"],torch.long),a,b,FI2_FAMILY,cache,recovery=(g=="G2"))
                metrics_by_method[name][g]=js
                rows[name+"_"+g+"_far"]=bad.cpu().numpy()
                if js["wrong"]!=archived[name][g]["errors"]:
                    raise ValueError(f"Locked J {s}/{g} FAR mismatch")
                if g=="G2":
                    if js["exact"]!=archived[name]["G2_full_recovery"]:
                        raise ValueError(f"Locked J {s}/G2 recovery mismatch")
                    rows[name+"_G2_exact"]=j_exact.cpu().numpy()
                    rng=derived_seed(80403,"paired_bootstrap","C6-F","dev_lambda",s)
                    comparisons[s]=compare(j_exact,exact,rng)
            log(12+2*i,f'FI2 {g}: R_LS errors {group["wrong"]}/{group["n"]}, upper {100*group["upper"]:.5f}%')
    finally:
        for z in joint.values():
            z.close()
    log_ps = load_gpu([comparisons[s]["log10_p"] for s in SEEDS],torch.float64)
    ordered, order = log_ps.sort()
    adjusted = (ordered+ordered.new_tensor([3.,2.,1.]).log10()).cummax(0).values.clamp(max=0)
    for i,index in enumerate(order.tolist()):
        s=SEEDS[index]
        comparisons[s]["holm_log10_p"]=float(adjusted[i])
        comparisons[s]["holm_p"]=scientific(float(adjusted[i]))
    m11=comparisons[11]
    far_ok=all(v["ok"] for groups in metrics_by_method.values() for v in groups.values())
    supported=far_ok and m11["ci95_pp"][0]>0 and m11["holm_log10_p"]<math.log10(.05) and all(
        comparisons[s]["gain_pp"]>0 for s in SEEDS[1:])
    opposite=far_ok and m11["ci95_pp"][1]<0 and m11["holm_log10_p"]<math.log10(.05)
    verdict="POSITIVE" if supported else ("NEGATIVE" if opposite else "INCONCLUSIVE")
    prior_data=read(BASE/"evaluation"/"contrasts.json")["contrasts"]["C6-F"]
    np.savez_compressed(HERE/"fi2_outcomes.npz",**rows)
    save(HERE/"results.json",dict(selected_penalty=penalty,threshold=threshold,fi2=metrics_by_method,
        comparisons=comparisons, original_c6f=read(BASE/"report"/"verdicts.json")["verdicts"]["C6-F"]["verdict"],
        original_recovery_R_LS=prior_data["rates"]["control"],original_gain_pp=100*prior_data["diff"],
        far_ok=far_ok,reused_fi2_contrast=verdict,fi2_family=FI2_FAMILY,
        started=started.isoformat(),finished=datetime.now().astimezone().isoformat(),
        peak_mib=torch.cuda.max_memory_allocated()/1048576))
    log(20, f'FI2 seed 11: J gain {m11["gain_pp"]:+.3f} pp. FAR gate {far_ok}. {verdict}')


def main():
    started=datetime.now().astimezone()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    log(1, f"CUDA {torch.cuda.get_device_name()}")
    mode=sys.argv[1] if len(sys.argv)>1 else "all"
    lock_path=HERE/"selection_lock.json"
    if mode not in ("all","fi2") or (mode=="all" and lock_path.exists()):
        raise RuntimeError("Use a fresh directory for development or the fi2 option with a saved lock.")
    if mode=="fi2" and (HERE/"results.json").exists():
        raise RuntimeError("The selected candidate was already evaluated. See results.json.")
    method=dict(grid=GRID, top_l=32, cuda=torch.cuda.get_device_name(),torch=torch.__version__,
      ca2_split_seed=SPLIT_SEED,calibration_half_n_group=20000,screening_n_group=20000,final_calibration_n_group=40000,
      fit="Strict > max(groupwise second-largest wrong-set score). One allowed error per group.",
      selection=("0.001 per-group upper bound on CA2 screening half at the independently fit cutoff. "
                 "Rank by DV G2 exact at the full-CA2 cutoff, ties lower penalty. The full-CA2 cutoff "
                 "is at least the screening cutoff because both fit procedures allow one error per group."),
      dev_far_family=SCREEN_FAMILY, fi2_far_family=FI2_FAMILY,
      endpoint="At lambda >= 0.5, a two-ID score cannot exceed empty-set score; 1.00 is a no-pair endpoint.",
      fi2="Only the selected penalty and its saved threshold, same 50,000 rows per group as stored J. Post hoc reuse.")
    keys=cands.keys_pm(load_gpu(np.load(ROOT/"work/data/manifests/keys.npy",allow_pickle=False)[:1024]))
    if keys.shape!=(1024,48):
        raise ValueError("Unexpected registry dimensions")
    if mode=="all":
        save(HERE/"method.json",method)
        development(keys,method)
    lock=read(lock_path)
    if hashlib.sha256((HERE/"development.json").read_bytes()).hexdigest()!=lock["development_sha256"]:
        raise ValueError("Development results and selection lock disagree")
    fi2(keys,lock,started)

if __name__=="__main__":
    with torch.inference_mode():
        main()
