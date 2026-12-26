from __future__ import annotations

import time

import numpy as np

from prc_ss import progress, stats
from prc_ss.methods import cid

from . import cells
from . import diagnostics as D
from .calib import Predictor, check_table, config_table, predict_split
from .common import (CONFIG_PATH, Blocked, Run, code_hashes, derived_seed, load_npz, rate, read_json, save_npz,
                     sha256_file, sha256_json, stage, write_json)
from .cuda_analysis import (a1, a3_row, full_match, group_metrics, mcnemar_exact, misattribution_bounds,
                            outcomes, tensor, transition)
from .data import load_labels, set_names
from .legacy import Legacy

LOCK_EXCLUDE = ("ss_followup/alt.py", "ss_followup/__main__.py")


def _verify_index(files: dict, what: str) -> None:
    for name, rec in files.items():
        pairs = [(rec["queries"], rec["queries_sha256"]), (rec["features"], rec["features_sha256"])] \
            if "queries" in rec else [(rec["path"], rec["sha256"])]
        for p, h in pairs:
            if sha256_file(p) != h:
                raise Blocked(f"{what} file changed after seal: {p}")


def lock_content(run: Run, lg: Legacy) -> dict:
    proto, cfg = run.protocol(), run.cfg
    dd, cd = run.dir / "data", run.dir / "calibration"
    seal_p, idx_p = dd / "seal_index.json", dd / "data_index.json"
    thr_p, cnt_p, pidx_p = cd / "thresholds.json", cd / "counts.json", cd / "predictions" / "index.json"
    for p in (seal_p, idx_p, thr_p, cnt_p, pidx_p):
        if not p.exists():
            raise Blocked(f"lock input missing: {p}")
    seal, idx = read_json(seal_p), read_json(idx_p)
    _verify_index(seal["files"], "sealed")
    _verify_index(idx["files"], "open")
    for k in ("sources", "summary"):
        if sha256_file(idx[k]["path"]) != idx[k]["sha256"]:
            raise Blocked(f"{k} changed after seal")
    old = lg.input_hashes()
    if sha256_json(old["files"]) != proto["old_inputs_sha"]:
        raise Blocked("old-run inputs (models/keys/manifests) changed since design")
    models = {}
    for m in cfg["learned_methods"]:
        for s in cfg["seeds"]["model_seeds"]:
            p = lg.md / f"{m}_s{s}.pt"
            lg.need(p)
            models[cid(m, s)] = sha256_file(p)
    for n in ("capacity.json", "cost.json", "rls_lambda.json"):
        lg.need(lg.md / n)
        models[n] = sha256_file(lg.md / n)
    thr = read_json(thr_p)
    rules = {"effects": cfg["effects"], "contrasts": proto["contrasts"], "h2f": proto["h2f"],
             "calibration": proto["calibration"], "status_vocab": proto["status_vocab"]}
    return {"design_id": proto["design_id"], "run_id": run.run_id,
            "protocol_sha": sha256_file(run.protocol_path), "followup_config_sha": sha256_file(CONFIG_PATH),
            "old_inputs_sha": proto["old_inputs_sha"], "old_study_config_hash": old["study_config_hash"],
            "models": models,
            "seal_index_sha": sha256_file(seal_p), "data_index_sha": sha256_file(idx_p),
            "tables_sha": idx["tables_sha"],
            "thresholds_sha": sha256_file(thr_p), "counts_sha": sha256_file(cnt_p),
            "calibration_predictions_index_sha": sha256_file(pidx_p),
            "taus": {c: v["tau"] for c, v in thr["configs"].items()},
            "code_sha": {k: v for k, v in code_hashes().items() if k not in LOCK_EXCLUDE},
            "report_rules": rules, "report_rules_sha": sha256_json(rules)}


def lock_path(run: Run):
    return run.dir / "lock" / "evaluation_lock.json"


def verify_lock(run: Run, lg: Legacy) -> dict:
    p = lock_path(run)
    rec = run.statuses()["stages"].get("lock", {})
    if not p.exists() or rec.get("status") != "COMPLETE" or sha256_file(p) != rec.get("lock_sha"):
        raise Blocked("evaluation_lock.json missing, changed, or the lock stage is not COMPLETE")
    lock = read_json(p)
    now = lock_content(run, lg)
    diff = [k for k in now if sha256_json(now[k]) != sha256_json(lock.get(k))]
    if diff:
        raise Blocked(f"lock mismatch in {diff}; a changed setting after the lock needs a new --run-id")
    return lock


def lock_main(a) -> None:
    run = Run(a.project_root, a.run_id, a.protocol)
    with stage(run, "lock", "evaluation lock (hash list)", requires=("design", "make-data", "calibrate")):
        lg = Legacy()
        content = lock_content(run, lg)
        p = lock_path(run)
        if p.exists():
            if read_json(p).get("content_sha") != sha256_json(content):
                raise Blocked("evaluation_lock.json exists with different content; a new --run-id is required")
            progress.log("evaluation lock unchanged (re-verified)")
        else:
            write_json(p, {**content, "content_sha": sha256_json(content),
                           "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        run.set_status("lock", "COMPLETE", [p], lock_sha=sha256_file(p))
        progress.log(f"lock COMPLETE: {p}")


def _boot_seed(run: Run, *parts) -> int:
    return derived_seed(run.cfg["seeds"]["bootstrap"], *parts)


def compare(run: Run, x: np.ndarray, y: np.ndarray, *seed_parts) -> dict:
    n = len(x)
    mc = mcnemar_exact(x, y)
    tx, ty = tensor(x).bool(), tensor(y).bool()
    B = run.cfg["effects"]["bootstrap"]
    seed = _boot_seed(run, "paired_bootstrap", *seed_parts)
    bs = stats.paired_bootstrap_diff(tx, ty, B, seed)
    both = int((tx & ty).sum())
    none = int((~tx & ~ty).sum())
    return {"n": n, "diff": bs["diff"], "ci95": bs["ci95"], "p": mc["p"],
            "table_2x2": {"both_success": both, "experimental_only": mc["b_x_only"],
                          "control_only": mc["c_y_only"], "both_fail": none},
            "extra_full_per_1000": 1000 * bs["diff"], "rates": {"experimental": float(tx.double().mean()),
                                                                 "control": float(ty.double().mean())},
            "bootstrap": {"B": B, "seed": seed, "algorithm": "paired percentile, torch CUDA generator"}}


def _cfgs_for(method: str, seeds: list[int]) -> list[str]:
    return ["R_LS"] if method == "R_LS" else [cid(method, s) for s in seeds]


def _exposure(run: Run) -> dict | None:
    p = run.dir / "dev" / "exposure.json"
    if not p.exists():
        return None
    e = read_json(p)
    return {k: e.get(k) for k in ("schedules", "nominal_role_weights_per_step", "backward_calls_per_step",
                                  "measured_cost_per_step")}


def _prop_acc(pre_ids, out, id1, id2) -> dict:
    pre = full_match(pre_ids, id1, id2)
    fin = full_match(out, id1, id2)
    n = len(id1)
    return {"n": n, "pre_threshold_correct": int(pre.sum()), "final_correct": int(fin.sum()),
            "proposal_accuracy": rate(int(pre.sum()), n),
            "correct_proposal_acceptance": rate(int((pre & fin).sum()), int(pre.sum()))}


def score_main(a) -> None:
    import torch
    run = Run(a.project_root, a.run_id, a.protocol)
    if run.status("score") == "COMPLETE":
        raise SystemExit("score is already COMPLETE: FI2 is opened once per run_id (use a new --run-id)")
    with stage(run, "score", "FI2 single evaluation with the locked tau",
               requires=("design", "make-data", "calibrate", "lock")):
        proto, cfg = run.protocol(), run.cfg
        lg = Legacy()
        lock = verify_lock(run, lg)
        table = config_table(cfg)
        check_table(table, proto)
        taus = lock["taus"]
        ed = run.d("evaluation")
        P = Predictor(lg, cfg, torch.device("cuda"))
        pdir = ed / "predictions"
        index = predict_split(run, P, table, "FI2", "score", pdir, "final evaluation (model input only)", taus)


        write_json(ed / "labels_opened.json", {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                               "lock_sha": sha256_file(lock_path(run)),
                                               "prediction_index_sha": sha256_file(pdir / "index.json")})
        names = set_names("FI2")
        lab = {n: load_labels(run, n, "score", "final evaluation labels") for n in names}
        pred = {c: load_npz(pdir / f"FI2_{c}.npz") for c in progress.bar(list(table), desc="load predictions",
                                                                        unit="cfg")}
        q2 = lab["FI2_G2"]
        id1, id2, pair = q2["id1"], q2["id2"], q2["pair"]
        seeds, s0 = cfg["seeds"]["model_seeds"], cfg["seeds"]["primary_model_seed"]


        cal = cfg["calibration"]
        delta = cal["alpha"] / cal["family_size"]
        mis, groups, full, pa = {}, {}, {}, {}
        for c in table:
            pr = pred[c]
            mis[c], groups[c] = {}, {}
            for gi, n in enumerate(names):
                g = f"G{gi}"
                oc = outcomes(pr[f"{g}_out"], lab[n]["id1"], lab[n]["id2"])
                mis[c][g] = oc["mis"]
                groups[c][g] = group_metrics(pr[f"{g}_ids"], pr[f"{g}_out"], lab[n]["id1"], lab[n]["id2"])
            full[c] = outcomes(pr["G2_out"], id1, id2)["full"]
            pa[c] = _prop_acc(pr["G2_ids"], pr["G2_out"], id1, id2)
        far = {c: misattribution_bounds(mis[c], delta, cal["target_rate"]) for c in table}
        n_bounds = sum(len([g for g in far[c] if g != "all_ok"]) for c in table if table[c]["family"])
        if n_bounds != cal["family_size"]:
            raise RuntimeError(f"FAR family has {n_bounds} bounds, registered {cal['family_size']}")
        for c in table:
            far[c]["family_member"] = table[c]["family"]
            far[c]["G2_full_recovery"] = int(full[c].sum())
            far[c]["all_held"] = all(groups[c][g]["nonempty_output_rate"] == 0 for g in groups[c])
        far_p = write_json(ed / "far_bounds.json",
                           {"delta": delta, "target": cal["target_rate"], "family_size": cal["family_size"],
                            "bound": "one-sided Clopper-Pearson upper, U(k,n)=BetaQuantile(1-delta;k+1,n-k)",
                            "max_errors_for_target_FI2": proto["design_checks"]["FI2_max_errors_for_target"],
                            "configs": far,
                            "note": "a method holding everything has FAR 0 and full recovery 0 (both shown)"})


        cost, cap = lg.cost(), lg.capacity()
        lo_c, hi_c = cfg["effects"]["capacity_ratio"]
        exposure = _exposure(run)
        res = {}
        for h, (x, y) in progress.bar(list(cfg["contrasts"].items()), desc="contrasts", unit="contrast"):
            cx, cy = proto["contrasts"][h]["primary"]
            r = compare(run, full[cx], full[cy], h, "primary", cx, cy)
            r.update({"experimental": cx, "control": cy})
            rep = {}
            for s, (rx, ry) in proto["contrasts"][h]["replication"].items():
                rr = compare(run, full[rx], full[ry], h, "replication", rx, ry)
                rep[s] = {"experimental": rx, "control": ry, "diff": rr["diff"], "ci95": rr["ci95"], "p": rr["p"],
                          "positive": bool(rr["diff"] > 0), "negative": bool(rr["diff"] < 0)}
            far_cfgs = sorted(set(_cfgs_for(x, seeds) + _cfgs_for(y, seeds)))
            cond = {"ci_lower_gt_0": bool(r["ci95"][0] > 0), "ci_upper_lt_0": bool(r["ci95"][1] < 0),
                    "replication_all_positive": all(v["positive"] for v in rep.values()),
                    "replication_all_negative": all(v["negative"] for v in rep.values()),
                    "far_all_ok": all(far[c]["all_ok"] for c in far_cfgs)}
            extra = {}
            if h == "H1-F":
                tj, ti = cost["J"]["total_flops"], cost["I"]["total_flops"]
                inc = (tj - ti) / ti
                extra = {"flops_J_total": tj, "flops_I_total": ti, "flops_increase_rel": inc,
                         "flops_source": "old cost.json (extractor included)"}
                cond["flops_ok"] = bool(inc <= cfg["effects"]["flops_tolerance"])
                cond["target_margin_met_reported_only"] = bool(r["diff"] >= cfg["effects"]["target_margin_pp"] / 100)
            elif h == "C1-F":
                ratio = cap["I_cap"]["params"] / cap["N_J"]
                extra = {"N_Icap": cap["I_cap"]["params"], "N_J": cap["N_J"], "ratio": ratio,
                         "cost": {"J": cost["J"], "I_cap": cost["I_cap"]}}
                cond["capacity_ok"] = bool(lo_c <= ratio <= hi_c)
            elif h == "C2-F":
                ratio = cap["J_sep"]["params"] / cap["N_J0"]
                g1 = set_names("FI2")[1]
                second = {}
                for c in _cfgs_for("J_0", seeds) + _cfgs_for("J_sep", seeds):
                    gm = groups[c]["G1"]
                    second[c] = {"queries_with_wrong_second_id_proposed": gm["queries_with_wrong_proposed"],
                                 "wrong_ids_proposed": gm["wrong_ids_proposed"],
                                 "wrong_ids_accepted": gm["wrong_ids_accepted"],
                                 "misattributed_queries": gm["misattribution"]}
                extra = {"N_Jsep": cap["J_sep"]["params"], "N_J0": cap["N_J0"], "ratio": ratio,
                         "G1_second_id": second, "G1_set": g1,
                         "note": "G1 labels used only in this evaluation tally"}
                cond["capacity_ok"] = bool(lo_c <= ratio <= hi_c)
            elif h == "C3-F":
                extra = {"note": "ratio head does not enter the inference set score; no positive difference "
                                 "-> not supported / inconclusive"}
            elif h in ("C4-F", "C5-F"):
                extra = {"exposure_dev_record": exposure if exposure is not None else "unobserved (dev-controls)",
                         "claim_matched_gradient_compute": False,
                         "note": "fixed saved weights; no claim about new training seeds"}
            elif h == "C6-F":
                extra = {"lambda": cfg["rls_lambda"], "proposal_acceptance": {"J": pa[cx], "R_LS": pa[cy]}}
            r.update({"replication": rep, "far_configs": far_cfgs, "conditions": cond, "extra": extra,
                      "proposal_acceptance": {"experimental": pa[cx], "control": pa[cy]}})
            res[h] = r
            progress.log(f"{h}: diff {r['diff']:+.4f} CI {r['ci95']} p {r['p']:.3g} cond {cond}")
        con_p = write_json(ed / "contrasts.json",
                           {"denominator": f"FI2_G2 {len(id1)} pairs", "seed_primary": s0, "contrasts": res,
                            "note": "Holm over the 8-member effect family and verdicts are in report"})


        geo = a1(float(taus["R_corr"]), lg.keys01(), id1, id2, pair, pred["R_corr"]["G2_ids"],
                 pred["R_corr"]["G2_out"])
        Kpm = tensor(lg.keys01()[: lg.M]).double().mul_(2).sub_(1)
        from .data import load_features
        f2 = np.asarray(load_features(run, "FI2_G2", "score", "A2 ranks"))
        a2 = D.a2(f2, Kpm, id1, id2, cfg["rank_L_grid"], pred[cid("J", s0)].get("G2_cand"), full, lg.L,
                  device="cuda")
        fails, cats = {}, {}
        for c in table:
            r = a3_row(pred[c]["G2_ids"], pred[c]["G2_out"], pred[c].get("G2_cand"), id1, id2)
            cats[c] = r["_cat"]
            fails[c] = r
        trans, deco = {}, {}
        for h in cfg["contrasts"]:
            cx, cy = proto["contrasts"][h]["primary"]
            trans[h] = {"experimental": cx, "control": cy, **transition(cats[cx], cats[cy])}
            deco[h] = {"experimental": cx, "control": cy,
                       **D.decomposition(fails[cx]["pre_threshold_correct"], fails[cx]["final_correct"],
                                         fails[cy]["pre_threshold_correct"], fails[cy]["final_correct"])}
        a4_pre = {c: full_match(pred[c]["G2_ids"], id1, id2) for c in cfg["a4"]["cells"]}
        a4_fin = {c: full[c] for c in cfg["a4"]["cells"]}
        corr = (index.get("A4_soft_joint") or {}).get("rls_correspondence")
        a4 = {"pre_threshold_full_set": cells.contrasts(a4_pre, device="cuda"),
              "final_full_recovery": cells.contrasts(a4_fin, device="cuda"),
              "x_zero_rows": {c: int(tensor(pred[c]["G2_x_zero"]).sum()) for c in cfg["a4"]["cells"]},
              "soft_joint_method_mapping": {"cell": "A4_soft_joint", "equivalent_to": "R_LS + 1 (non-zero input)",
                                            "correspondence_by_group": corr},
              "role": "pre-specified descriptive comparison (no repeated-training label)"}
        diag_p = write_json(ed / "diagnostics.json",
                            {"group": "FI2_G2", "A1": D.strip_rows(geo), "A2": D.strip_rows(a2),
                             "A3": {"categories": list(D.CATS), "per_config": D.strip_rows(fails),
                                    "transitions": trans, "decomposition": deco,
                                    "nested_not_summed": ["partial_hold_rate", "full_hold_rate"]},
                             "A4": a4, "groups_G0_G3": groups, "proposal_acceptance_G2": pa})
        rows_p = save_npz(ed / "rows_FI2_G2.npz", row=np.arange(len(id1)), pair=pair, id1=id1, id2=id2,
                          d=geo["per_row"]["d"], eligible_geometry=geo["per_row"]["eligible_geometry"],
                          rank1=a2["per_row"]["rank1"], rank2=a2["per_row"]["rank2"],
                          **{f"cat_{c}": cats[c].cpu().numpy() for c in table},
                          **{f"full_{c}": full[c].cpu().numpy() for c in table})
        run.set_status("score", "COMPLETE", [far_p, con_p, diag_p, rows_p, pdir / "index.json"],
                       lock_sha=sha256_file(lock_path(run)))
        progress.log("score COMPLETE (verdicts after score-h2 in report)")
