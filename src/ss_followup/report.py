from __future__ import annotations

import json
import time

from prc_ss import progress

from .cuda_analysis import holm

from .common import STAGES, Run, read_json, stage, write_json, write_text
from .legacy import Legacy

ELIG_KEYS = ("far_all_ok", "flops_ok", "capacity_ok")


def _holm_ok(hh: dict, alpha: float) -> bool:
    return hh["p_holm"] is not None and hh["p_holm"] < alpha


def contrast_verdict(r: dict | None, hh: dict, alpha: float) -> tuple[str, dict]:
    if r is None or r.get("p") is None:
        return "NOT_ESTIMATED", {}
    c = r["conditions"]
    holm = _holm_ok(hh, alpha)
    elig = {k: c[k] for k in ELIG_KEYS if k in c}
    sup = {"ci_lower_gt_0": c["ci_lower_gt_0"], "holm_p_lt_alpha": holm,
           "replication_all_positive": c["replication_all_positive"], **elig}
    opp = {"effect_negative": r["diff"] < 0, "ci_upper_lt_0": c["ci_upper_lt_0"], "holm_p_lt_alpha": holm, **elig}
    if all(sup.values()):
        v = "SUPPORTED"
    elif all(opp.values()):
        v = "OPPOSITE"
    else:
        v = "INCONCLUSIVE"
    return v, {"support": sup, "opposite": opp}


def h2_verdict(h: dict | None, hh: dict, alpha: float) -> tuple[str, dict]:
    if h is None or h.get("p") is None or h.get("skill") is None:
        return "NOT_ESTIMATED", {}
    c = h["conditions"]
    holm = _holm_ok(hh, alpha)
    elig = {k: c[k] for k in ("events_dev_ok", "events_eval_ok", "converged_B", "converged_B_rho_eps")}
    sup = {**elig, "skill_ge_min": c["skill_ge_min"], "ci_lower_gt_0": c["ci_lower_gt_0"],
           "holm_p_lt_alpha": holm, "ece_ok": c["ece_ok"]}
    opp = {**elig, "skill_negative": h["skill"] < 0, "ci_upper_lt_0": c["ci_upper_lt_0"], "holm_p_lt_alpha": holm}
    if all(sup.values()):
        v = "SUPPORTED"
    elif all(opp.values()):
        v = "OPPOSITE"
    else:
        v = "INCONCLUSIVE"
    return v, {"support": sup, "opposite": opp}


def _fmt(x, nd: int = 4) -> str:
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return "예" if x else "아니오"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(_fmt(v, nd) for v in x) + "]"
    return str(x)


def _load(run: Run, stage_name: str, rel: str):
    p = run.dir / rel
    return read_json(p) if run.status(stage_name) == "COMPLETE" and p.exists() else None


def main(a) -> None:
    run = Run(a.project_root, a.run_id, a.protocol)
    with stage(run, "report", "8-member Holm, verdicts, Korean report", requires=("design",)):
        cfg = run.cfg
        alpha = cfg["effects"]["holm_alpha"]
        fam = cfg["effects"]["family"]
        con = _load(run, "score", "evaluation/contrasts.json")
        far = _load(run, "score", "evaluation/far_bounds.json")
        diag = _load(run, "score", "evaluation/diagnostics.json")
        h2e = _load(run, "score-h2", "h2/evaluation.json")
        h2f = (h2e or {}).get("H2-F")
        rows = {h: (con or {}).get("contrasts", {}).get(h) for h in fam if h != "H2-F"}
        p = {h: (rows[h] or {}).get("p") for h in rows}
        p["H2-F"] = (h2f or {}).get("p")
        adjusted = holm({h: p[h] for h in fam}, alpha)
        verdicts = {}
        for h in fam:
            if h == "H2-F":
                v, cond = h2_verdict(h2f, adjusted[h], alpha)
                reason = None if v != "NOT_ESTIMATED" else (
                    (h2e or {}).get("reason") or (h2f or {}).get("reason") or "score-h2 not COMPLETE")
            else:
                v, cond = contrast_verdict(rows[h], adjusted[h], alpha)
                reason = None if v != "NOT_ESTIMATED" else "score not COMPLETE or p missing"
            verdicts[h] = {"verdict": v, "p": p[h], "p_holm": adjusted[h]["p_holm"], "holm_reject": adjusted[h]["reject"],
                           "conditions": cond, "reason_not_estimated": reason}
        stages = {s: run.statuses()["stages"].get(s, {"status": "PLANNED"}) for s in STAGES}
        lg = Legacy()
        old_p = lg.res / "final_results.json"
        old = json.loads(old_p.read_text(encoding="utf-8")) if old_p.exists() else None
        out = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "family": fam, "holm_alpha": alpha,
               "verdicts": verdicts, "stage_status": {s: v.get("status") for s, v in stages.items()},
               "old_results": ({"H1": old["H1"]["verdict"], "H2": old["H2"]["verdict"],
                                "source": str(old_p)} if old else "unavailable"),
               "note": "old verdicts are unchanged; the follow-up is a separate confirmation family"}
        vp = write_json(run.d("report") / "verdicts.json", out)

        L = [f"# 후속 확인 실험 보고서 ({run.run_id})", "",
             f"자동 생성: {out['time']}. 해석 문장은 포함하지 않는다. NA = 미완 또는 미추정.", "",
             "## 1. 단계 상태", "", "| 단계 | 상태 | 비고 |", "|---|---|---|"]
        for s, v in stages.items():
            L.append(f"| {s} | {v.get('status')} | {str(v.get('note', '')).replace('|', '/')[:120]} |")
        L += ["", "## 2. 기존 결과 (변경 없음)", ""]
        if old:
            L += [f"- 기존 H1: **{old['H1']['verdict']}**, 기존 H2: **{old['H2']['verdict']}** "
                  f"(출처 `{old_p}`)", "- 후속 판정은 기존 판정을 수정하지 않는다."]
        else:
            L.append("- 기존 최종 판정 파일을 찾지 못함 (NA).")
        L += ["", "## 3. 새 확인 결과 (8개 효과 가족, Holm 0.05)", "",
              "| 가설 | 실험군 | 대조군 | Δ 또는 skill | 95% CI | p | Holm p | 판정 |", "|---|---|---|---:|---|---:|---:|---|"]
        for h in fam:
            v = verdicts[h]
            if h == "H2-F":
                L.append(f"| {h} | B_rho_eps | B | {_fmt((h2f or {}).get('skill'))} | {_fmt((h2f or {}).get('ci95'))} | "
                         f"{_fmt(v['p'])} | {_fmt(v['p_holm'])} | **{v['verdict']}** |")
            else:
                r = rows[h] or {}
                L.append(f"| {h} | {r.get('experimental', 'NA')} | {r.get('control', 'NA')} | {_fmt(r.get('diff'))} | "
                         f"{_fmt(r.get('ci95'))} | {_fmt(v['p'])} | {_fmt(v['p_holm'])} | **{v['verdict']}** |")
        L += ["", "### 조건별 참·거짓", ""]
        for h in fam:
            cond = verdicts[h]["conditions"]
            if not cond:
                L.append(f"- {h}: NA ({verdicts[h]['reason_not_estimated']})")
                continue
            L.append(f"- {h} 지지 조건: " + ", ".join(f"{k}={_fmt(x)}" for k, x in cond["support"].items()))
            r = rows.get(h) or {}
            if r.get("replication"):
                L.append("  - 반복 seed Δ: " + ", ".join(f"s{s} {_fmt(x['diff'])}" for s, x in r["replication"].items()))
            if h == "H1-F" and r:
                L.append(f"  - +{cfg['effects']['target_margin_pp']}%p 목표 도달(별도 열): "
                         f"{_fmt(r['conditions'].get('target_margin_met_reported_only'))}")
        L += ["", "## 4. 오귀속 상한 (FI2, 104개 가족)", ""]
        if far:
            fam_cfg = [c for c, v in far["configs"].items() if v.get("family_member")]
            ok = [c for c in fam_cfg if far["configs"][c]["all_ok"]]
            L += [f"- δ = {_fmt(far['delta'])}, 목표 {far['target']}: 네 집단 모두 충족한 구성 {len(ok)}/{len(fam_cfg)}",
                  "", "| 구성 | G0 | G1 | G2 | G3 | 전부 충족 | G2 완전 복원 | 전부 보류 |", "|---|---|---|---|---|---|---:|---|"]
            for c, v in far["configs"].items():
                cells = " | ".join(f"{v[g]['errors']} ({_fmt(v[g]['cp_upper'], 3)})" for g in ("G0", "G1", "G2", "G3"))
                tag = "" if v.get("family_member") else " (기술)"
                L.append(f"| {c}{tag} | {cells} | {_fmt(v['all_ok'])} | {v['G2_full_recovery']} | {_fmt(v['all_held'])} |")
        else:
            L.append("- NA (score 미완)")
        L += ["", "## 5. H2-F", ""]
        if h2e is None:
            L.append("- NA (score-h2 미완)")
        elif h2e.get("status") == "NOT_ESTIMATED":
            L.append(f"- NOT_ESTIMATED: {h2e.get('reason')} (H2f2 봉인 유지)")
        else:
            L += [f"- 사건 수: {h2e['counts']}", f"- 쌍 평균 Brier: {h2e['mean_brier_per_pair']}",
                  f"- 참고 Brier: {h2e['reference_brier']}", f"- 클래스별 평균 예측: {h2e['mean_prediction_by_class']}",
                  f"- ECE(B_rho_eps): {_fmt((h2f or {}).get('ece_ext'))}",
                  f"- 탐색 표(C8/C9): {h2e.get('exploratory')}"]
        L += ["", "## 6. 기술 진단 (확인 가족 아님)", ""]
        if diag:
            L.append(f"- A1 (R_corr, FI2_G2): radius {diag['A1']['radius']}, eligible_geometry "
                     f"{diag['A1']['eligible_geometry']}, proposed_both {diag['A1']['proposed_both']}, "
                     f"accepted_both {diag['A1']['accepted_both']}")
            L.append(f"- A2 R_L: {diag['A2']['R_L']}")
            L.append("- A3 분해 (제안차 + 수락실패 감소 = 최종차):")
            for h, d in diag["A3"]["decomposition"].items():
                L.append(f"  - {h}: {d['proposal_diff']} + {d['acceptance_fail_reduction']} = {d['final_diff']}")
            a4 = diag["A4"]
            L.append(f"- A4 임계값 전 완전 집합: {a4['pre_threshold_full_set']}")
            L.append(f"- A4 최종 완전 복원: {a4['final_full_recovery']}")
        else:
            L.append("- FI2 진단 NA (score 미완)")
        for rel, what in (("historical/decomposition.json", "기존 FI 분해(historical_diagnostic)"),
                          ("dev/acceptance.json", "A5 공통 수락기(개발)"), ("dev/power_scenarios.json", "검정력 시나리오"),
                          ("alt/C3R/summary.json", "C3-R 개발 대안"), ("alt/C45R/summary.json", "C4/5-R 개발 대안")):
            L.append(f"- {what}: {'`' + str(run.dir / rel) + '`' if (run.dir / rel).exists() else 'NA'}")
        mp = write_text(run.d("report") / "followup_report.md", "\n".join(L) + "\n")
        run.set_status("report", "COMPLETE", [vp, mp],
                       verdicts={h: v["verdict"] for h, v in verdicts.items()})
        progress.log("report COMPLETE: " + ", ".join(f"{h}={v['verdict']}" for h, v in verdicts.items()))
