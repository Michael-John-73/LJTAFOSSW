from __future__ import annotations

import numpy as np

from prc_ss import progress
from prc_ss.calibrate import decide, outcomes
from prc_ss.methods import cid, configs

from . import diagnostics as D
from .common import Blocked, Run, save_npz, sha256_file, stage, write_json
from .legacy import GROUPS, Legacy

TAG = "historical_diagnostic"

SPEC_S2 = {"pre": {"J": 977, "I": 956, "I_cap": 951, "J_0": 977, "J_sep": 180, "J_plain48": 853,
                   "J_plain64": 822, "R_LS": 748},
           "final": {"J": 456, "I": 11, "I_cap": 21, "J_0": 456, "J_sep": 56, "J_plain48": 298,
                     "J_plain64": 272, "R_LS": 156}}
JOIN_MIN_MATCH = 0.99


def _topL(f: np.ndarray, Kpm: np.ndarray, L: int) -> np.ndarray:
    c = np.asarray(f, np.float64) @ Kpm.astype(np.float64).T
    order = np.lexsort((np.broadcast_to(np.arange(Kpm.shape[0]), c.shape), -c), axis=1)
    return np.sort(order[:, :L], 1)


def join_check(lg: Legacy, f: np.ndarray, Kpm: np.ndarray, pred: dict, g: int, c: str) -> dict:
    res = {"config": c, "group": f"G{g}", "rows": int(len(pred[f"G{g}_pre_ids"]))}
    out = decide(pred[f"G{g}_pre_ids"], pred[f"G{g}_score"], float(pred["tau"]))
    res["out_recomputed_equal"] = bool((out == pred[f"G{g}_out"]).all())
    if f"G{g}_cand" in pred:
        cand = np.sort(pred[f"G{g}_cand"], 1)
        top = _topL(f, Kpm, cand.shape[1])
        same = (cand == top).all(1)
        res["cand_set_match_rate"] = float(same.mean())
        res["cand_set_mismatch_rows"] = int((~same).sum())
    return res


def main(a) -> None:
    run = Run(a.project_root, a.run_id, a.protocol)
    with stage(run, "historical", "A1-A3 on old FI (historical_diagnostic)", requires=("design",)):
        proto = run.protocol()
        run.access("old_FI", "historical", "A1-A3 historical diagnostic")
        lg = Legacy()
        M, L = lg.M, lg.L
        keys01 = lg.keys01()
        Kpm = keys01[:M].astype(np.float64) * 2 - 1
        cfgs = [cid(m, s) for m, s in configs(lg.cfg)]
        q = {g: lg.q(f"FI_{g}") for g in GROUPS}
        pred = {}
        for c in progress.bar(cfgs, desc="load old FI predictions", unit="cfg"):
            pred[c] = lg.fi_pred(c)
            for gi, g in enumerate(GROUPS):
                if len(pred[c][f"G{gi}_pre_ids"]) != len(q[g]["id1"]):
                    raise Blocked(f"row count mismatch {c} {g}: prediction vs query manifest")
        f2 = np.asarray(lg.f("FI_G2"))
        if len(f2) != len(q["G2"]["id1"]):
            raise Blocked("FI_G2 features and query manifest differ in length")
        hd = run.d("historical")


        joins = [join_check(lg, f2, Kpm, pred[c], 2, c) for c in progress.bar(cfgs, desc="join check", unit="cfg")]
        bad = [j for j in joins if not j["out_recomputed_equal"]
               or j.get("cand_set_match_rate", 1.0) < JOIN_MIN_MATCH]
        join_rec = {"tag": TAG, "manifest_sha": {g: sha256_file(lg.q_path(f"FI_{g}")) for g in GROUPS},
                    "feature_sha_FI_G2": sha256_file(lg.f_path("FI_G2")),
                    "prediction_sha": {c: sha256_file(lg.pred / f"FI_{c}.npz") for c in cfgs},
                    "row_key": "row number of queries_FI_G{g}.npz (one row per pair; column `pair`)",
                    "min_cand_set_match": JOIN_MIN_MATCH, "checks": joins}
        write_json(hd / "join.json", join_rec)
        if bad:
            raise Blocked(f"old FI join verification failed for {[j['config'] for j in bad]}")

        qg = q["G2"]
        id1, id2, pair = qg["id1"], qg["id2"], qg["pair"]
        ok = {c: outcomes(pred[c]["G2_out"], id1, id2)["full"] for c in cfgs}


        tau_corr = float(pred["R_corr"]["tau"])
        geo = {"tag": TAG, "B": D.NB, "tau": tau_corr,
               "FI_G2": D.a1(tau_corr, keys01, id1, id2, pair, pred["R_corr"]["G2_pre_ids"],
                             pred["R_corr"]["G2_out"]),
               "keybook_pair_distance_hist": D.keybook_distance_hist(keys01[:M]).tolist(),
               "note": "d <= 2r is necessary, not sufficient; binomial curve is a reference only"}
        mp = lg.pred / "MAP_R_corr.npz"
        if mp.exists() and lg.q_path("MAP").exists():
            qm = lg.q("MAP")
            with np.load(mp) as dm:
                pre_m = dm["pre_ids"]
                tau_m = float(dm["tau"])
                out_m = decide(pre_m, dm["score"], tau_m)
            geo["MAP"] = D.a1(tau_m, keys01, qm["id1"], qm["id2"], qm["pair"], pre_m, out_m)
            geo["MAP"]["note"] = "pair distance histogram counts each pair once (not once per condition)"
        else:
            geo["MAP"] = {"status": "unobserved", "reason": "MAP_R_corr predictions or MAP manifest missing"}
        a1_rows = geo["FI_G2"]["per_row"]
        write_json(hd / "geometry.json", D.strip_rows(geo))


        a2 = D.a2(f2, Kpm, id1, id2, run.cfg["rank_L_grid"], pred[cid("J", lg.s0)].get("G2_cand"), ok, L)
        a2["tag"] = TAG
        a2["note"] = ("R_L is the recovery cap of a fixed L top-correlation search on these features only; "
                      "not an information bound of other searches or of the frozen features")
        write_json(hd / "ranks.json", D.strip_rows(a2))


        fails, groups, cats = {}, {}, {}
        for c in cfgs:
            p = pred[c]
            r = D.a3_row(p["G2_pre_ids"], p["G2_out"], p.get("G2_cand"), id1, id2)
            cats[c] = r["_cat"]
            fails[c] = r
            groups[c] = {g: D.group_metrics(p[f"G{gi}_pre_ids"], p[f"G{gi}_out"], q[g]["id1"], q[g]["id2"])
                         for gi, g in enumerate(GROUPS)}
        write_json(hd / "failures.json", {"tag": TAG, "group": "FI_G2", "categories": list(D.CATS),
                                          "order": "full > candidate miss > pre-threshold set error > acceptance",
                                          "nested_not_summed": ["partial_hold_rate", "full_hold_rate"],
                                          "per_config": D.strip_rows(fails), "groups_G0_G3": groups})


        s0 = lg.s0
        trans, deco = {}, {}
        for h, (x, y) in run.cfg["contrasts"].items():
            cx, cy = cid(x, s0), cid(y, None if y == "R_LS" else s0)
            trans[h] = {"experimental": cx, "control": cy, **D.transition(cats[cx], cats[cy])}
            d = D.decomposition(fails[cx]["pre_threshold_correct"], fails[cx]["final_correct"],
                                fails[cy]["pre_threshold_correct"], fails[cy]["final_correct"])
            d.update({"experimental": cx, "control": cy})
            deco[h] = d
        check = {}
        for m in SPEC_S2["pre"]:
            c = cid(m, None if m == "R_LS" else s0)
            check[m] = {"pre": fails[c]["pre_threshold_correct"], "final": fails[c]["final_correct"],
                        "spec_pre": SPEC_S2["pre"][m], "spec_final": SPEC_S2["final"][m]}
            check[m]["matches_spec"] = (check[m]["pre"] == check[m]["spec_pre"]
                                        and check[m]["final"] == check[m]["spec_final"])
        write_json(hd / "transitions.json", {"tag": TAG, "group": "FI_G2", "seed": s0, "per_contrast": trans})
        write_json(hd / "decomposition.json", {"tag": TAG, "group": "FI_G2", "seed": s0,
                                               "identity": "final = proposal diff + acceptance-fail reduction",
                                               "per_contrast": deco, "spec_section2_check": check,
                                               "note": "arithmetic decomposition; additive terms are not causal"})
        rows = save_npz(hd / "rows_FI_G2.npz", row=np.arange(len(id1)), pair=pair, id1=id1, id2=id2,
                        d=a1_rows["d"], eligible_geometry=a1_rows["eligible_geometry"],
                        corr_proposed_both=a1_rows["proposed_both"], corr_accepted_both=a1_rows["accepted_both"],
                        rank1=a2["per_row"]["rank1"], rank2=a2["per_row"]["rank2"],
                        **{f"cat_{c}": cats[c] for c in cfgs})
        outs = [hd / n for n in ("join.json", "geometry.json", "ranks.json", "failures.json",
                                 "transitions.json", "decomposition.json")] + [rows]
        run.set_status("historical", "COMPLETE", outs, protocol_sha=sha256_file(run.protocol_path),
                       spec_section2_match=all(v["matches_spec"] for v in check.values()),
                       design_id=proto["design_id"])
        progress.log(f"historical COMPLETE · §2 table match: {all(v['matches_spec'] for v in check.values())}")
