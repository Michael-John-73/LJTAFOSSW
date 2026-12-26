from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from _common import Stage, args, keys_pm, load_q, models_dir, results_dir, st

from prc_ss import calibrate, h2, methods, progress, stats
from prc_ss.extract import load_features


def _dump(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def h1_verdict(h1: dict, holm_h1: dict) -> str:
    if not h1["eligible"]:
        return "INCONCLUSIVE"
    lo, hi = h1["ci95"]
    if hi < 0 and holm_h1["reject"]:
        return "OPPOSITE"
    if lo > 0 and holm_h1["reject"]:
        return "SUPPORTED"
    return "INCONCLUSIVE"


def judged(cfg, LD, K, b, f, q, tau, s0):
    o = LD.predict("J", s0, f, K, b, desc="J H2 queries")
    out = calibrate.decide(o["ids"], o["score"], tau)
    y = calibrate.outcomes(out, q["id1"], q["id2"])["full"].astype(float)
    cov = h2.covariates(np.asarray(f), K.cpu().numpy(), q["id1"], q["id2"], q["alpha"], o)
    return cov, y


def main() -> None:
    args()
    import torch
    with Stage("E6", None, "H2와 최종 판정") as S:
        cfg, P = S.cfg, S.cfg["paths"]
        dev = torch.device("cuda")
        K = keys_pm(cfg, dev)
        md, rd = models_dir(cfg), results_dir(cfg)
        LD = methods.Loader(cfg, md, dev)
        taus = json.loads((md / "tau.json").read_text(encoding="utf-8"))
        from prc_ss import gpu
        b = gpu.cached_batch("judge_predict", Path(P["state"]) / "batch_profile_judges.json") or 2048
        s0 = cfg["seeds"]["primary_judge_seed"]
        tau = taus[methods.cid("J", s0)]["tau"]
        hc = cfg["h2"]

        fit_p, fit_pk = rd / "h2_fit.json", rd / "h2_fit.pkl"
        r6 = S.state.s["stage_results"]["E6"]
        if r6.get("parts", {}).get("fit") == "TECH_PASS" and fit_pk.exists():

            if st.sha256_file(fit_pk) != r6["outputs"].get(str(fit_pk)):
                raise st.GateError("h2_fit.pkl changed after the fit part passed")
            fit = pickle.loads(fit_pk.read_bytes())
            progress.log("H2d fit reused (hash verified)")
        else:
            S.state.start("E6", "fit")
            fd, qd = load_features(cfg, "H2d", S.state, "E6", "H2 fit"), load_q(cfg, "H2d")
            cov_d, y_d = judged(cfg, LD, K, b, fd, qd, tau, s0)
            fit = h2.fit_all(cov_d, y_d, qd["pair"], hc["l2"], hc["min_class_pairs"])
            fit_pk.write_bytes(pickle.dumps(fit))
            fit_p.write_text(json.dumps(fit, indent=2, default=_dump), encoding="utf-8")
            S.state.finish_part("E6", "fit", [fit_p, fit_pk])
        progress.log(f"H2d fit fixed: eligible {fit['eligible']} (success pairs {fit['success_pairs']}, "
                     f"failure pairs {fit['failure_pairs']})")

        S.state.start("E6", "evaluate")
        ff, qf = load_features(cfg, "H2f", S.state, "E6", "H2 final evaluation"), load_q(cfg, "H2f")
        cov_f, y_f = judged(cfg, LD, K, b, ff, qf, tau, s0)
        (rd / "predictions").mkdir(exist_ok=True)
        h2_pred = rd / "predictions" / "H2f_J.npz"
        np.savez_compressed(h2_pred, y=y_f, pair=qf["pair"], **{k: np.asarray(v) for k, v in cov_f.items()})
        if fit["eligible"]:
            ev = h2.evaluate(fit, cov_f, y_f, qf["pair"], cfg)
        else:
            ev = {"H2": {"reduction": None, "p": None, "reason": "H2d fit not eligible (§8)"},
                  "C8": {"diff": None, "p": None}, "C9": {"diff": None, "p": None}}
        ev["H2f_success_rate"] = float(y_f.mean())

        e5 = json.loads((rd / "e5_results.json").read_text(encoding="utf-8"))
        h1 = e5["H1_raw"]
        main_h = stats.holm({"H1": h1["p"], "H2": ev["H2"]["p"]}, cfg["statistics"]["holm_alpha"])
        v1 = h1_verdict(h1, main_h["H1"])
        v2 = "INCONCLUSIVE" if not fit["eligible"] else h2.verdict(ev["H2"], main_h["H2"]["p_holm"],
                                                                   main_h["H2"]["reject"], cfg)
        aux_p = {k: v["p"] for k, v in e5["C1_C7_raw"].items()}
        aux_p.update({"C8": ev["C8"]["p"], "C9": ev["C9"]["p"]})
        aux_h = stats.holm(aux_p, cfg["statistics"]["holm_alpha"])
        missing_p = any(v is None for v in aux_p.values())
        aux = {}
        for k, hh in aux_h.items():
            r = e5["C1_C7_raw"].get(k) or ev[k]
            d = r.get("diff")
            ci = r.get("ci95")
            pos = (d is not None and ci is not None and d > 0 and ci[0] > 0 and hh["reject"]
                   and r.get("replication_same_direction", True) and r.get("eligible", True))
            ref = min(1.0, 9 * hh["p"]) if (missing_p and hh["p"] is not None) else None
            aux[k] = {**r, "p_holm": hh["p_holm"], "reject": hh["reject"], "positive_evidence": bool(pos),
                      "p_reference_min1_9p": ref}

        S.state.s["hypotheses"] = {"H1": v1, "H2": v2}
        S.state.s["hypothesis_detail"] = {"H1_target_met": h1["target_met"], "H1_eligible": h1["eligible"],
                                          "H2_fit_eligible": fit["eligible"]}
        S.state.save()
        final = {"H1": {**h1, "holm": main_h["H1"], "verdict": v1},
                 "H2": {**ev["H2"], "holm": main_h["H2"], "verdict": v2, "fit_eligible": fit["eligible"],
                        "mean_brier": ev.get("mean_brier")},
                 "aux_family": aux, "H2f_success_rate": ev["H2f_success_rate"]}
        out = rd / "final_results.json"
        out.write_text(json.dumps(final, indent=2, default=_dump), encoding="utf-8")
        md_lines = ["# 최종 판정 (자동 생성, 해석 문장 없음)", "",
                    f"- H1: **{v1}** — diff {h1['diff']:+.4f}, 95% CI {h1['ci95']}, p {h1['p']:.4g}, "
                    f"Holm {main_h['H1']['p_holm']}, eligible {h1['eligible']}, 5%p target met {h1['target_met']}",
                    f"- H2: **{v2}** — reduction {ev['H2'].get('reduction')}, CI {ev['H2'].get('ci95')}, "
                    f"p {ev['H2'].get('p')}, Holm {main_h['H2']['p_holm']}, ECE {ev['H2'].get('ece_ext')}", "",
                    "| ID | diff | 95% CI | p | Holm p | eligible | seed 방향 일치 | 양의 효과 근거 |",
                    "|---|---:|---|---:|---:|---|---|---|"]
        for k in sorted(aux, key=lambda x: int(x[1:])):
            a = aux[k]
            md_lines.append(f"| {k} | {a.get('diff')} | {a.get('ci95')} | {a.get('p')} | {a['p_holm']} | "
                            f"{a.get('eligible', '-')} | {a.get('replication_same_direction', '-')} | "
                            f"{a['positive_evidence']} |")
        mdp = rd / "final_results.md"
        mdp.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        S.state.finish_part("E6", "evaluate", [out, mdp, h2_pred])
        S.state.finish("E6", "TECH_PASS", [fit_p, fit_pk, out, mdp, h2_pred], note=f"H1={v1}, H2={v2}",
                       required_parts=["fit", "evaluate"])
        progress.log(f"E6 TECH_PASS: H1={v1}, H2={v2}")


if __name__ == "__main__":
    main()
