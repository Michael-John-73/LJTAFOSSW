from __future__ import annotations

import time

import numpy as np

from prc_ss import h2, progress, stats
from prc_ss.methods import cid

from .common import (Blocked, Run, derived_seed, read_json, save_npz, sha256_file, sha256_json, stage,
                     write_json)
from .cuda_analysis import (check_scores, decide, expected_calibration_error, fit_h2, h2_covariates, per_pair_brier,
                            predict_h2, tensor)
from .data import load_features, load_labels
from .evaluate import lock_path, verify_lock
from .legacy import Legacy

MAIN = ("B", "B_rho_eps")
EXPLORATORY = ("B_rho", "B_eps")


def _paths(run: Run) -> dict:
    hd, ld = run.d("h2"), run.d("lock")
    return {"dev": hd / "development.json", "fit": hd / "explainer_fit.json", "eval": hd / "evaluation.json",
            "pred_d": hd / "predictions_H2d2_J.npz", "pred_f": hd / "predictions_H2f2_J.npz",
            "lock": ld / "explainer_lock.json", "inelig": ld / "explainer_ineligible.json"}


def _judge(run: Run, lg: Legacy, lock: dict, split: str, stage_name: str, pred_p) -> tuple[np.ndarray, dict, float]:
    import torch
    s0 = run.cfg["seeds"]["primary_model_seed"]
    c = cid("J", s0)
    tau = float(lock["taus"][c])
    f = np.ascontiguousarray(np.asarray(load_features(run, split, stage_name, f"{split} J_s11 (model input)"),
                                        np.float32))
    dev = torch.device("cuda")
    K = lg.K_pm(dev)
    o = lg.loader(dev).predict("J", s0, f, K, lg.judge_batch(), desc=f"{c} {split}")
    ids = np.asarray(o["ids"], np.int64)
    check_scores(o["score"], ids, f"{c} {split}")
    out = decide(ids, o["score"], tau)
    keep = {k: np.asarray(o[k]) for k in ("score", "cand", "s", "g", "h", "k")}
    save_npz(pred_p, ids=ids, out=out, tau=np.float64(tau), **keep)
    return f, {**keep, "ids": ids, "out": out}, tau


def _event(out: np.ndarray, lab: dict):
    ids = tensor(out)
    a, b = tensor(lab["id1"]), tensor(lab["id2"])
    return ((ids == a[:, None]).any(1) & (a >= 0)) & ((ids == b[:, None]).any(1) & (b >= 0))


def _counts(y, pair: np.ndarray) -> dict:
    success, pairs = tensor(y).bool(), tensor(pair)
    return {"rows": int(len(y)), "success_queries": int(success.sum()),
            "unique_success_pairs": int(pairs[success].unique().numel()),
            "unique_failure_pairs": int(pairs[~success].unique().numel()), "unique_pairs": int(pairs.unique().numel()),
            "note": "one pair can be in both the success and the failure set; 38 conditions are not 38 pairs"}


def _fit_json(fit: dict) -> dict:
    return {n: {"cols": m["cols"], "mu": m["mu"], "sd": m["sd"], "coef": m["fit"]["coef"],
                "converged": m["converged"], "iters": m["fit"]["iters"]} for n, m in fit["models"].items()}


def _fit_from_json(d: dict) -> dict:
    return {"models": {n: {"cols": m["cols"], "mu": np.asarray(m["mu"], float), "sd": np.asarray(m["sd"], float),
                           "fit": {"coef": np.asarray(m["coef"], float), "converged": m["converged"]},
                           "converged": m["converged"]} for n, m in d.items()}}


def fit_main(a) -> None:
    run = Run(a.project_root, a.run_id, a.protocol)
    if run.status("fit-explainer") == "COMPLETE":
        raise SystemExit("fit-explainer is already COMPLETE; the fit is fixed (use a new --run-id)")
    with stage(run, "fit-explainer", "H2d2 event counts and explainer fit",
               requires=("design", "make-data", "calibrate", "lock")):
        hc = run.cfg["h2f"]
        lg = Legacy()
        lock = verify_lock(run, lg)
        P = _paths(run)
        f, o, tau = _judge(run, lg, lock, "H2d2", "fit-explainer", P["pred_d"])
        lab = load_labels(run, "H2d2", "fit-explainer", "explainer fit labels (post hoc)")
        y = _event(o["out"], lab)
        cnt = _counts(y, lab["pair"])
        Kpm = tensor(lg.keys01()[: lg.M]).double().mul_(2).sub_(1)
        cov = h2_covariates(f, Kpm, lab["id1"], lab["id2"], lab["alpha"], o)
        fit = fit_h2(cov, y, h2.MODELS, hc["l2"])
        ev_ok = cnt["unique_success_pairs"] >= hc["min_success_pairs"] and \
            cnt["unique_failure_pairs"] >= hc["min_failure_pairs"]
        conv = {n: bool(fit["models"][n]["converged"]) for n in fit["models"]}
        eligible = bool(ev_ok and conv["B"] and conv["B_rho_eps"])
        reasons = ([] if ev_ok else [f"events: success pairs {cnt['unique_success_pairs']} / failure pairs "
                                     f"{cnt['unique_failure_pairs']} < {hc['min_success_pairs']}/"
                                     f"{hc['min_failure_pairs']}"]) + \
            [f"model {n} not converged" for n in MAIN if not conv[n]]
        fj = write_json(P["fit"], _fit_json(fit))
        dev = {"split": "H2d2", "judge": cid("J", run.cfg["seeds"]["primary_model_seed"]), "tau": tau,
               "event": "J accepts both true IDs", "counts": cnt, "base_rate": float(y.double().mean()),
               "events_ok": bool(ev_ok), "converged": conv, "eligible": eligible, "ineligible_reasons": reasons,
               "l2": hc["l2"], "standardisation": "H2d2 mean/sd; zero-variance columns -> 0 after centring",
               "objective": "summed log-likelihood + l2/2 ||w||^2, intercept unpenalised, Newton (CUDA)",
               "feature_order": {n: fit["models"][n]["cols"] for n in fit["models"]},
               "fit_file": str(fj), "fit_sha": sha256_file(fj), "prediction_sha": sha256_file(P["pred_d"])}
        dp = write_json(P["dev"], dev)
        run.set_status("fit-explainer", "COMPLETE", [dp, fj, P["pred_d"]], eligible=eligible)
        progress.log(f"fit-explainer COMPLETE: eligible {eligible} counts {cnt}")


def lock_main(a) -> None:
    run = Run(a.project_root, a.run_id, a.protocol)
    with stage(run, "lock-explainer", "explainer lock (or ineligibility record)",
               requires=("design", "lock", "fit-explainer")):
        lg = Legacy()
        lock = verify_lock(run, lg)
        P = _paths(run)
        dev = read_json(P["dev"])
        if sha256_file(P["fit"]) != dev["fit_sha"]:
            raise Blocked("explainer_fit.json changed after fit-explainer")
        c = dev["judge"]
        content = {"evaluation_lock_sha": sha256_file(lock_path(run)), "development_sha": sha256_file(P["dev"]),
                   "fit_sha": dev["fit_sha"], "judge": c, "judge_model_sha": lock["models"][c],
                   "tau": dev["tau"], "tau_sha": sha256_json({"config": c, "tau": dev["tau"]}),
                   "feature_order": dev["feature_order"], "coefficients_sha": sha256_json(read_json(P["fit"])),
                   "eligible": dev["eligible"], "reasons": dev["ineligible_reasons"]}
        target, other = (P["lock"], P["inelig"]) if dev["eligible"] else (P["inelig"], P["lock"])
        if other.exists():
            raise Blocked(f"{other.name} already exists; explainer status cannot change in this run_id")
        if target.exists():
            if read_json(target).get("content_sha") != sha256_json(content):
                raise Blocked(f"{target.name} exists with different content; a new --run-id is required")
        else:
            write_json(target, {**content, "content_sha": sha256_json(content),
                                "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        run.set_status("lock-explainer", "COMPLETE", [target], eligible=dev["eligible"])
        progress.log(f"lock-explainer COMPLETE: {target.name}")


def skill_ci(lb: np.ndarray, le: np.ndarray, B: int, seed: int, floor: float, chunk: int = 500) -> dict:
    import torch
    tb = torch.as_tensor(lb, dtype=torch.float64, device="cuda")
    te = torch.as_tensor(le, dtype=torch.float64, device="cuda")
    n = len(tb)
    g = torch.Generator(device="cuda").manual_seed(seed)
    vals, degenerate = [], 0
    for s in range(0, B, chunk):
        m = min(chunk, B - s)
        idx = torch.randint(n, (m, n), generator=g, device="cuda")
        mb, me = tb[idx].mean(1), te[idx].mean(1)
        ok = mb > floor
        degenerate += int((~ok).sum())
        vals.append((1 - me / mb)[ok])
        progress.checkpoint()
    v = torch.cat(vals)
    ci = None
    if len(v):
        q = torch.quantile(v, torch.tensor([0.025, 0.975], dtype=v.dtype, device=v.device))
        ci = [float(q[0]), float(q[1])]
    return {"ci95": ci, "B": B, "seed": seed, "degenerate_resamples": degenerate,
            "ci_support_withheld": degenerate > 0 or ci is None}


def score_main(a) -> None:
    run = Run(a.project_root, a.run_id, a.protocol)
    if run.status("score-h2") == "COMPLETE":
        raise SystemExit("score-h2 is already COMPLETE: H2f2 is evaluated once per run_id")
    with stage(run, "score-h2", "H2f2 single evaluation after the explainer lock",
               requires=("design", "lock", "fit-explainer", "lock-explainer")):
        hc = run.cfg["h2f"]
        lg = Legacy()
        lock = verify_lock(run, lg)
        P = _paths(run)
        dev = read_json(P["dev"])
        if P["inelig"].exists():
            ev = {"status": "NOT_ESTIMATED", "H2f2": "sealed (not opened)",
                  "reason": read_json(P["inelig"])["reasons"], "development_counts": dev["counts"]}
            ep = write_json(P["eval"], ev)
            run.set_status("score-h2", "COMPLETE", [ep], note="H2-F NOT_ESTIMATED (H2d2 ineligible)")
            progress.log("score-h2: H2d2 ineligible -> H2f2 stays sealed, H2-F NOT_ESTIMATED")
            return
        el = read_json(P["lock"])
        if el["fit_sha"] != sha256_file(P["fit"]) or el["development_sha"] != sha256_file(P["dev"]) or \
                el["evaluation_lock_sha"] != sha256_file(lock_path(run)):
            raise Blocked("explainer lock mismatch (fit / development / evaluation lock changed)")
        fit = _fit_from_json(read_json(P["fit"]))
        f, o, tau = _judge(run, lg, lock, "H2f2", "score-h2", P["pred_f"])
        if tau != el["tau"]:
            raise Blocked("tau differs from the explainer lock")
        lab = load_labels(run, "H2f2", "score-h2", "explainer evaluation labels")
        y = _event(o["out"], lab)
        cnt = _counts(y, lab["pair"])
        ev_ok = cnt["unique_success_pairs"] >= hc["min_success_pairs"] and \
            cnt["unique_failure_pairs"] >= hc["min_failure_pairs"]
        Kpm = tensor(lg.keys01()[: lg.M]).double().mul_(2).sub_(1)
        cov = h2_covariates(f, Kpm, lab["id1"], lab["id2"], lab["alpha"], o)
        _, inv = tensor(lab["pair"]).unique(return_inverse=True)
        yf = y.double()
        pred = {n: predict_h2(fit, n, cov) for n in fit["models"]}
        pb = {n: per_pair_brier(p, yf, inv) for n, p in pred.items()}
        L = {n: float(v.mean()) for n, v in pb.items()}
        ref = {"always_0": float(per_pair_brier(yf.new_zeros(yf.shape), yf, inv).mean()),
               "H2d2_base_rate": float(per_pair_brier(yf.new_full(yf.shape, dev["base_rate"]), yf, inv).mean())}
        mean_pred = {n: {"success": float(p[y].mean()) if cnt["success_queries"] else None,
                         "failure": float(p[~y].mean()) if cnt["success_queries"] < len(y) else None}
                     for n, p in pred.items()}
        res = {"split": "H2f2", "judge": dev["judge"], "tau": tau, "counts": cnt, "events_ok": bool(ev_ok),
               "success_rate": float(yf.mean()), "mean_brier_per_pair": L, "reference_brier": ref,
               "mean_prediction_by_class": mean_pred}
        floor, Bn = hc["loss_floor"], hc["bootstrap"]
        lb, le = pb["B"], pb["B_rho_eps"]
        LB, LE = L["B"], L["B_rho_eps"]
        hf: dict = {"L_B": LB, "L_E": LE, "abs_improvement": LB - LE,
                    "skill": (1 - LE / LB) if LB > floor else None,
                    "ratio_undecidable": not (LB > floor), "ece_ext": expected_calibration_error(pred["B_rho_eps"], yf, hc["ece_bins"]),
                    "ece_bins": hc["ece_bins"], "n_pairs": int(len(lb))}
        if ev_ok:
            hf["skill_bootstrap"] = skill_ci(lb, le, Bn, derived_seed(run.cfg["seeds"]["bootstrap"], "H2-F", "skill"),
                                             floor)
            hf["ci95"] = hf["skill_bootstrap"]["ci95"]
            sp = derived_seed(run.cfg["seeds"]["bootstrap"], "H2-F", "studentized")
            hf["p"] = stats.studentized_bootstrap_p(lb - le, Bn, sp)
            hf["p_seed"] = sp
            hf["p_undecidable"] = hf["p"] is None
        else:
            hf.update({"ci95": None, "p": None, "descriptive_only": True,
                       "reason": "H2f2 events below the minimum; descriptive statistics only"})
        withheld = hf.get("skill_bootstrap", {}).get("ci_support_withheld", True)
        ci = hf.get("ci95")
        hf["conditions"] = {"events_dev_ok": bool(dev["events_ok"]), "events_eval_ok": bool(ev_ok),
                            "converged_B": bool(dev["converged"]["B"]),
                            "converged_B_rho_eps": bool(dev["converged"]["B_rho_eps"]),
                            "skill_ge_min": hf["skill"] is not None and hf["skill"] >= hc["skill_min"],
                            "ci_lower_gt_0": bool(ci is not None and not withheld and ci[0] > 0),
                            "ci_upper_lt_0": bool(ci is not None and not withheld and ci[1] < 0),
                            "ece_ok": bool(hf["ece_ext"] <= hc["ece_max"])}
        res["H2-F"] = hf
        expl = {}
        for k, n in zip(("C8", "C9"), EXPLORATORY):
            if n in pb:
                d = pb[n] - le
                expl[k] = {"model": n, "mean_brier": L[n], "skill_vs_B": (1 - L[n] / LB) if LB > floor else None,
                           "diff_vs_B_rho_eps": float(d.mean()),
                           "p_studentized": stats.studentized_bootstrap_p(
                               d, Bn, derived_seed(run.cfg["seeds"]["bootstrap"], k, "studentized")) if ev_ok else None,
                           "role": "exploratory table only"}
        res["exploratory"] = expl
        ep = write_json(P["eval"], res)
        rows = save_npz(run.d("h2") / "rows_H2f2.npz", y=y.cpu().numpy(), pair=lab["pair"],
                        **{f"p_{n}": v.cpu().numpy() for n, v in pred.items()})
        run.set_status("score-h2", "COMPLETE", [ep, rows, P["pred_f"]])
        progress.log(f"score-h2 COMPLETE: skill {hf['skill']} CI {hf.get('ci95')} p {hf.get('p')} "
                     f"ECE {hf['ece_ext']:.4f}")
