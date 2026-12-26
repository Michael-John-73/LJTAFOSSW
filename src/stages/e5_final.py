from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from _common import Stage, args, keys_pm, load_q, models_dir, results_dir

from prc_ss import calibrate, methods, progress, stats
from prc_ss.extract import load_features
from prc_ss.manifests import TRANSFORMS

COMPARISONS = {"C1": ("J", "I_cap"), "C2": ("J_0", "J_sep"), "C3": ("J", "J_0"), "C4": ("J", "J_plain48"),
               "C5": ("J", "J_plain64"), "C6": ("J", "R_LS"), "C7": ("R_LS", "R_corr")}
AUX_LEARNED = ["J", "I_cap", "J_0", "J_sep", "J_plain48", "J_plain64"]
RHO_EDGES = [0.0, 0.0625, 0.125, 0.1875, 0.25, 1.0001]


def _latest(runs: Path, stage_prefix: str, name: str) -> dict | None:
    c = sorted(runs.glob(f"{stage_prefix}*/{name}"))
    return json.loads(c[-1].read_text(encoding="utf-8")) if c else None


def _cond_table(q: dict, ok: np.ndarray) -> list[dict]:
    rows = []
    keys = sorted(set(zip(np.round(q["alpha"], 4).tolist(), q["t"].tolist())), key=lambda x: (x[1], x[0]))
    for a, t in keys:
        m = (np.round(q["alpha"], 4) == a) & (q["t"] == t)
        k, n = int(ok[m].sum()), int(m.sum())
        lo, hi = stats.wilson(k, n)
        rows.append({"alpha": a, "T": TRANSFORMS[t], "n": n, "rate": k / n, "wilson_lo": lo, "wilson_hi": hi})
    return rows


def _write_csv(p: Path, rows: list[dict]) -> Path:
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return p


def main() -> None:
    args()
    import torch
    with Stage("E5", None, "최종 평가") as S:
        cfg, P = S.cfg, S.cfg["paths"]
        dev = torch.device("cuda")
        K = keys_pm(cfg, dev)
        Kn = K.cpu().numpy()
        md, rd = models_dir(cfg), results_dir(cfg)
        LD = methods.Loader(cfg, md, dev)
        taus = json.loads((md / "tau.json").read_text(encoding="utf-8"))
        cost = json.loads((md / "cost.json").read_text(encoding="utf-8"))
        from prc_ss import gpu
        b = gpu.cached_batch("judge_predict", Path(P["state"]) / "batch_profile_judges.json") or 2048
        cal, st_ = cfg["calibration"], cfg["statistics"]
        seeds, s0 = cfg["seeds"]["judges"], cfg["seeds"]["primary_judge_seed"]
        Bn, bseed = st_["bootstrap"], cfg["seeds"]["bootstrap"]

        fi = {g: (load_features(cfg, f"FI_G{g}", S.state, "E5", "final evaluation"), load_q(cfg, f"FI_G{g}"))
              for g in range(4)}
        full, mis, fail, cond, rates = {}, {}, {}, {}, {}
        pred_dir = rd / "predictions"
        pred_dir.mkdir(exist_ok=True)
        pred_files = []
        for m, s in progress.bar(methods.configs(cfg), desc="FI predictions 23 configurations", unit="cfg"):
            c = methods.cid(m, s)
            mis[c] = {}
            saved = {}
            for g, (f, q) in fi.items():
                o = LD.predict(m, s, f, K, b, desc=f"{c} FI_G{g}")
                out = calibrate.decide(o["ids"], o["score"], taus[c]["tau"])
                saved.update({f"G{g}_pre_ids": o["ids"], f"G{g}_score": o["score"], f"G{g}_out": out})
                if o["cand"] is not None:
                    saved[f"G{g}_cand"] = o["cand"]
                oc = calibrate.outcomes(out, q["id1"], q["id2"])
                mis[c][f"G{g}"] = oc["mis"]
                if g == 2:
                    full[c] = oc["full"]
                    fail[c] = calibrate.failure_breakdown(o["ids"], out, o["cand"], q["id1"], q["id2"])
                    fail[c]["held_any"] = int(((o["ids"] >= 0) & (out < 0)).any(1).sum())
                    cond[c] = _cond_table(q, oc["full"])
            pp = pred_dir / f"FI_{c}.npz"
            np.savez_compressed(pp, tau=np.float64(taus[c]["tau"]), **saved)
            pred_files.append(pp)
            k = int(full[c].sum())
            rates[c] = {"rate": k / len(full[c]), "k": k, "n": len(full[c]), "wilson": stats.wilson(k, len(full[c]))}


        tgt = cal["target_rate"]
        d_h1 = cal["alpha"] / cal["h1_family_size"]
        d_aux = cal["alpha"] / cal["aux_family_size"]
        h1_b = {methods.cid(m, s): calibrate.misattribution_bounds(mis[methods.cid(m, s)], d_h1, tgt)
                for m in ("I", "J") for s in seeds}
        aux_cfgs = [methods.cid(m, s) for m in AUX_LEARNED for s in seeds] + ["R_corr", "R_LS"]
        aux_b = {c: calibrate.misattribution_bounds(mis[c], d_aux, tgt) for c in aux_cfgs}
        n_h1 = {m: sum(len([g for g in h1_b[methods.cid(m, s)] if g != "all_ok"]) for s in seeds)
                for m in ("I", "J")}
        n_aux = sum(len([g for g in v if g != "all_ok"]) for v in aux_b.values())

        assert all(v == cal["h1_family_size"] for v in n_h1.values()) and n_aux == cal["aux_family_size"], \
            (n_h1, n_aux)


        def compare(a: str, bb: str, seed_a, seed_b, boot_seed):
            ca_, cb_ = methods.cid(a, seed_a), methods.cid(bb, seed_b)
            mc = stats.mcnemar_exact(full[ca_], full[cb_])
            bs = stats.paired_bootstrap_diff(full[ca_], full[cb_], Bn, boot_seed)
            return {"a": ca_, "b": cb_, "diff": bs["diff"], "ci95": bs["ci95"], "p": mc["p"],
                    "discordant": [mc["b_x_only"], mc["c_y_only"]],
                    "extra_full_per_1000": 1000 * bs["diff"]}

        h1 = compare("J", "I", s0, s0, bseed)
        h1["replication"] = {str(s): compare("J", "I", s, s, bseed + s)["diff"] for s in seeds if s != s0}
        h1["replication_same_direction"] = all(np.sign(v) == np.sign(h1["diff"]) for v in h1["replication"].values())
        h1["misattribution_ok"] = all(v["all_ok"] for v in h1_b.values())
        h1["flops_eligible"] = bool(cost["flops_eligible"])
        h1["flops_J_minus_I_rel"] = cost["J_minus_I_rel"]
        h1["eligible"] = h1["misattribution_ok"] and h1["flops_eligible"]
        h1["target_margin"] = st_["target_margin_pp"] / 100
        h1["target_met"] = bool(h1["diff"] >= h1["target_margin"])
        h1["rates"] = {"J": rates[methods.cid("J", s0)], "I": rates[methods.cid("I", s0)]}
        h1["failure"] = {"J": fail[methods.cid("J", s0)], "I": fail[methods.cid("I", s0)]}
        progress.log(f"H1 raw: diff {h1['diff']:+.4f} CI {h1['ci95']} p {h1['p']:.3g} eligible {h1['eligible']}")


        cap = LD.capacity
        cres = {}
        for k, (a, bb) in COMPARISONS.items():
            sa = None if a in methods.RULES else s0
            sb = None if bb in methods.RULES else s0
            r = compare(a, bb, sa, sb, bseed + 100 + int(k[1:]))
            per_seed = {}
            if not (a in methods.RULES and bb in methods.RULES):
                for s in seeds:
                    if s == s0:
                        continue
                    r_s = compare(a, bb, None if a in methods.RULES else s, None if bb in methods.RULES else s,
                                  bseed + 1000 * s + int(k[1:]))
                    per_seed[str(s)] = r_s["diff"]
            r["replication"] = per_seed
            r["replication_same_direction"] = all(np.sign(v) == np.sign(r["diff"]) for v in per_seed.values())
            elig = all(aux_b[c]["all_ok"] for c in (r["a"], r["b"]))
            if k == "C1":
                elig = elig and cap["I_cap"]["eligible"]
            if k == "C2":
                elig = elig and cap["J_sep"]["eligible"]
            r["eligible"] = bool(elig)
            cres[k] = r
            progress.log(f"{k}: diff {r['diff']:+.4f} p {r['p']:.3g} eligible {elig}")


        fm = np.asarray(load_features(cfg, "MAP", S.state, "E5", "RQ1 operating map"))
        qm = load_q(cfg, "MAP")
        rho = np.abs((Kn[qm["id1"]] * Kn[qm["id2"]]).sum(1)) / 48
        sgn = np.where(fm > 0, 1.0, -1.0)
        bit_a = (sgn == Kn[qm["id1"]]).mean(1)
        bit_b = (sgn == Kn[qm["id2"]]).mean(1)
        rq1 = {"conditions": [], "rho_bins": {}, "source_bits": []}
        rows_map = []
        for m in ("R_corr", "R_LS", "I", "J"):
            s = None if m in methods.RULES else s0
            c = methods.cid(m, s)
            o = LD.predict(m, s, fm, K, b, desc=f"{c} MAP")
            ok = calibrate.outcomes(calibrate.decide(o["ids"], o["score"], taus[c]["tau"]), qm["id1"], qm["id2"])["full"]
            pp = pred_dir / f"MAP_{c}.npz"
            np.savez_compressed(pp, tau=np.float64(taus[c]["tau"]), pre_ids=o["ids"], score=o["score"])
            pred_files.append(pp)
            for r in _cond_table(qm, ok):
                rows_map.append({"method": c, **r})
            bins = np.digitize(rho, RHO_EDGES) - 1
            rq1["rho_bins"][c] = [{"rho_lo": RHO_EDGES[i], "rho_hi": RHO_EDGES[i + 1], "n": int((bins == i).sum()),
                                   "rate": float(ok[bins == i].mean()) if (bins == i).any() else None}
                                  for i in range(len(RHO_EDGES) - 1)]
        for a, t in sorted(set(zip(np.round(qm["alpha"], 4).tolist(), qm["t"].tolist())), key=lambda x: (x[1], x[0])):
            msk = (np.round(qm["alpha"], 4) == a) & (qm["t"] == t)
            rq1["source_bits"].append({"alpha": a, "T": TRANSFORMS[t], "bit_acc_A": float(bit_a[msk].mean()),
                                       "bit_acc_B": float(bit_b[msk].mean())})
        rq1["conditions"] = rows_map


        runs = Path(P["runs"])
        quality = {"E0": _latest(runs, "E0_repro", "e0_report.json"), "E1": _latest(runs, "E1_embed", "e1_report.json")}

        res = {"rates_FI_G2": rates, "failure_FI_G2": fail, "per_condition_FI_G2": cond,
               "misattribution": {"H1_family": h1_b, "aux_family": aux_b, "delta_h1": d_h1, "delta_aux": d_aux},
               "H1_raw": h1, "C1_C7_raw": cres, "RQ1": rq1, "cost": cost, "capacity": cap,
               "quality": quality, "tau": taus,
               "note": "H1 verdict needs the main-family Holm with H2 (E6)"}
        out = rd / "e5_results.json"
        out.write_text(json.dumps(res, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                       encoding="utf-8")
        files = [out, _write_csv(rd / "rq1_map.csv", rows_map),
                 _write_csv(rd / "rq1_source_bits.csv", rq1["source_bits"]),
                 _write_csv(rd / "fi_g2_rates.csv", [{"config": c, "rate": v["rate"], "k": v["k"], "n": v["n"],
                                                      "wilson_lo": v["wilson"][0], "wilson_hi": v["wilson"][1],
                                                      **{f"fail_{kk}": vv for kk, vv in fail[c].items()}}
                                                     for c, v in rates.items()])]
        S.state.finish("E5", "TECH_PASS", files + pred_files, note="FI evaluated with locked tau; verdicts in E6")
        progress.log("E5 TECH_PASS")


if __name__ == "__main__":
    main()
