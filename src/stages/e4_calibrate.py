from __future__ import annotations

import json
from pathlib import Path

from _common import Stage, args, keys_pm, load_q, models_dir

from prc_ss import calibrate, methods, progress, stats
from prc_ss.extract import load_features


def main() -> None:
    args()
    import torch
    with Stage("E4", None, "보정") as S:
        cfg, P = S.cfg, S.cfg["paths"]
        dev = torch.device("cuda")
        K = keys_pm(cfg, dev)
        md = models_dir(cfg)
        LD = methods.Loader(cfg, md, dev)
        from prc_ss import gpu
        b = gpu.cached_batch("judge_predict", Path(P["state"]) / "batch_profile_judges.json") or 2048
        ca = {g: (load_features(cfg, f"CA_G{g}", S.state, "E4", "tau calibration"), load_q(cfg, f"CA_G{g}"))
              for g in range(4)}
        maxe = cfg["calibration"]["max_errors_per_group"]
        taus = {}
        for m, s in progress.bar(methods.configs(cfg), desc="calibrate 23 configurations", unit="cfg"):
            ws, outs = {}, {}
            for g, (f, q) in ca.items():
                o = LD.predict(m, s, f, K, b, desc=f"{methods.cid(m, s)} CA_G{g}")
                ws[f"G{g}"] = calibrate.wrong_scores(o["ids"], o["score"], q["id1"], q["id2"])
                outs[f"G{g}"] = o
            t = calibrate.select_tau(ws, maxe)
            t["ca_accept_rate"] = {g: float((calibrate.decide(o["ids"], o["score"], t["tau"]) >= 0).any(1).mean())
                                   for g, o in outs.items()}
            t["all_held"] = all(v == 0.0 for v in t["ca_accept_rate"].values())
            taus[methods.cid(m, s)] = t
            progress.log(f"tau[{methods.cid(m, s)}] = {t['tau']:.6g}  errors {t['calib_errors']}")
        tau_p = md / "tau.json"
        tau_p.write_text(json.dumps(taus, indent=2), encoding="utf-8")


        s0 = cfg["seeds"]["primary_judge_seed"]
        f2 = load_features(cfg, "DV_G2", S.state, "E4", "power report")
        q2 = load_q(cfg, "DV_G2")
        succ = {}
        for m in ("I", "J"):
            o = LD.predict(m, s0, f2, K, b, desc=f"{m} DV_G2")
            out = calibrate.decide(o["ids"], o["score"], taus[methods.cid(m, s0)]["tau"])
            succ[m] = calibrate.outcomes(out, q2["id1"], q2["id2"])["full"]
        p_disc = float((succ["I"] != succ["J"]).mean())
        delta = cfg["statistics"]["target_margin_pp"] / 100
        n_fi = cfg["splits"]["FI"] // 2
        power = {"dv_rate_I": float(succ["I"].mean()), "dv_rate_J": float(succ["J"].mean()),
                 "dv_discordance": p_disc, "target_delta": delta, "n_pairs_FI": n_fi,
                 "power_mcnemar_normal_approx": stats.mcnemar_power(p_disc, delta, n_fi),
                 "note": "report only; FI sample size is fixed and is not changed"}
        out = S.write("e4_report.json", {"tau": taus, "power": power})
        S.state.finish("E4", "TECH_PASS", [tau_p, out], note="tau saved for 23 configurations")
        progress.log(f"E4 TECH_PASS (DV discordance {p_disc:.4f}, power {power['power_mcnemar_normal_approx']})")


if __name__ == "__main__":
    main()
