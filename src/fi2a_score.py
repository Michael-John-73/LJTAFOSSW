"""We score the saved FI2 conditions for the secondary Brier contrast."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from prc_ss import h2, progress, stats, train
from ss_followup import h2f
from ss_followup.common import (Blocked, derived_seed, read_json, save_npz, sha256_json,
                                write_json, write_text)
from ss_followup.cuda_analysis import (check_scores, decide, expected_calibration_error,
                                       h2_covariates, per_pair_brier, predict_h2, tensor)

N_PAIRS, N_CONDITIONS = 50_000, 38
N_ROWS = N_PAIRS * N_CONDITIONS
JUDGE = "J_s11"
EXT = "B_rho_eps"
P_CUTOFF = 0.05


def _locked_models(parent, lock):
    el = read_json(parent.dir / "lock" / "explainer_lock.json")
    dev = read_json(parent.dir / "h2" / "development.json")
    fits = read_json(parent.dir / "h2" / "explainer_fit.json")
    tau = float(lock["taus"][JUDGE])
    if (lock["run_id"] != parent.run_id or parent.cfg["seeds"]["primary_model_seed"] != 11
            or not el["eligible"] or not dev["eligible"] or dev["split"] != "H2d2"
            or el["judge"] != JUDGE or dev["judge"] != JUDGE
            or el["judge_model_sha"] != lock["models"][JUDGE]
            or el["tau"] != tau or dev["tau"] != tau
            or el["coefficients_sha"] != sha256_json(fits)
            or el["feature_order"] != h2.MODELS or set(fits) != set(h2.MODELS)):
        raise Blocked("FI2A requires the locked J_s11, CA2 threshold and eligible H2d2 explainers")
    fit = h2f._fit_from_json(fits)
    for name, model in fit["models"].items():
        if (model["cols"] != h2.MODELS[name] or model["converged"] != dev["converged"][name]
                or not np.isfinite(model["mu"]).all() or not np.isfinite(model["sd"]).all()
                or not (model["sd"] > 0).all() or not np.isfinite(model["fit"]["coef"]).all()):
            raise Blocked(f"Invalid frozen H2d2 parameters for {name}")
    return tau, fit, dev, el


def _judge(lg, features, tau, path):
    dev = torch.device("cuda")
    keys = lg.K_pm(dev)
    judge = lg.loader(dev).get("J", 11)
    batch = min(lg.judge_batch(), 2048)
    chunk = 32 * batch
    outputs = {}
    for start in range(0, N_ROWS, chunk):
        sl = slice(start, min(start + chunk, N_ROWS))
        f = np.array(features[sl], dtype=np.float32, order="C", copy=True)
        if not torch.isfinite(tensor(f)).all():
            raise Blocked(f"Non-finite FI2A features in rows {sl.start}:{sl.stop}")
        block = train.predict(judge, f, keys, lg.L, dev, batch,
                              desc=f"FI2A {JUDGE} rows {sl.start}:{sl.stop}")
        ids = np.asarray(block["ids"], np.int64)
        check_scores(block["score"], ids, JUDGE)
        block["ids"] = ids
        block["out"] = decide(ids, block["score"], tau)
        for name in ("ids", "score", "cand", "s", "g", "h", "k", "out"):
            arr = block[name]
            if name not in outputs:
                outputs[name] = np.empty((N_ROWS,) + arr.shape[1:], dtype=arr.dtype)
            outputs[name][sl] = arr
    save_npz(path, tau=np.float64(tau), **outputs)
    return {k: outputs[k] for k in ("out", "s", "g", "h", "k")}


def _grid(labels, registered):
    for name in ("pair", "cond", "id1", "id2", "alpha"):
        if labels[name].shape != (N_ROWS,):
            raise Blocked(f"FI2A grid has invalid {name} shape")
    shape = (N_CONDITIONS, N_PAIRS)
    pair, cond, a, b, alpha = (labels[k].reshape(shape) for k in ("pair", "cond", "id1", "id2", "alpha"))
    if (not (pair == np.arange(N_PAIRS)).all() or not (cond == np.arange(N_CONDITIONS)[:, None]).all()
            or not (a == a[0]).all() or not (b == b[0]).all()
            or min(a.min(), b.min()) < 0 or max(a.max(), b.max()) >= registered or (a == b).any()
            or not (alpha == alpha[:, :1]).all() or not ((alpha > 0) & (alpha < 1)).all()):
        raise Blocked("FI2A needs 38 ordered conditions over the same 50,000 registered pairs")


def _predict(lg, features, labels, diag, fit):
    keys = lg.K_pm(torch.device("cuda")).double()
    pred = {name: torch.empty(N_ROWS, device="cuda", dtype=torch.float64) for name in h2.MODELS}
    for start in range(0, N_ROWS, N_PAIRS):
        sl = slice(start, start + N_PAIRS)
        f = np.array(features[sl], dtype=np.float32, order="C", copy=True)
        cov = h2_covariates(f, keys, labels["id1"][sl], labels["id2"][sl], labels["alpha"][sl],
                            {k: diag[k][sl] for k in ("s", "g", "h", "k")})
        for name, p in pred.items():
            p[sl] = predict_h2(fit, name, cov)
        progress.checkpoint()
    for name, p in pred.items():
        if not torch.isfinite(p).all():
            raise Blocked(f"Non-finite FI2A probabilities from {name}")
    return pred


def _skill(base, extended, floor):
    return 1 - extended / base if base > floor else None


def _influence(lb, le, floor):
    delta = lb - le
    i = int(delta.abs().argmax())
    total = float(delta.sum())
    keep = torch.arange(len(lb), device=lb.device) != i
    return {"selection": "largest abs(pair Brier B - pair Brier B_rho_eps), first pair on ties",
            "pair": i, "pair_improvement": float(delta[i]), "total_improvement": total,
            "signed_share": float(delta[i]) / total if total != 0 else None,
            "skill_without_pair": _skill(float(lb[keep].mean()), float(le[keep].mean()), floor),
            "role": "descriptive_only"}


def _contrast(parent, dev, counts, losses, ece):
    hc = parent.cfg["h2f"]
    floor, reps = hc["loss_floor"], hc["bootstrap"]
    lb, le = losses["B"], losses[EXT]
    base, ext = float(lb.mean()), float(le.mean())
    skill = _skill(base, ext, floor)
    events_ok = (counts["unique_success_pairs"] >= hc["min_success_pairs"]
                 and counts["unique_failure_pairs"] >= hc["min_failure_pairs"])
    seed = parent.cfg["seeds"]["bootstrap"]
    ci_seed = derived_seed(seed, "FI2A", "skill")
    p_seed = derived_seed(seed, "FI2A", "studentized")
    boot = ci = p = None
    if events_ok:
        boot = h2f.skill_ci(lb, le, reps, ci_seed, floor)
        ci = boot["ci95"]
        p = stats.studentized_bootstrap_p(lb - le, reps, p_seed)
    checks = {"events_dev_ok": dev["events_ok"], "events_eval_ok": events_ok,
              "converged_B": dev["converged"]["B"], "converged_B_rho_eps": dev["converged"][EXT],
              "ratio_defined": skill is not None, "skill_ge_min": skill is not None and skill >= hc["skill_min"],
              "ci_lower_gt_0": ci is not None and not boot["ci_support_withheld"] and ci[0] > 0,
              "ece_ok": ece <= hc["ece_max"], "p_raw_lt_alpha": p is not None and p < P_CUTOFF}
    return {"L_B": base, "L_E": ext, "abs_improvement": base - ext, "skill": skill,
            "ece_ext": ece, "ece_bins": hc["ece_bins"], "n_pairs": len(lb), "ci95": ci,
            "skill_bootstrap": boot, "bootstrap_replicates_requested": reps, "ci_seed": ci_seed,
            "p_raw": p, "p_seed": p_seed, "p_method": "two-sided centred studentized pair bootstrap of L_B - L_E",
            "p_adjustment": "none", "conditions": checks, "technical_criteria_met": all(checks.values()),
            "thresholds": {**{k: hc[k] for k in ("min_success_pairs", "min_failure_pairs", "skill_min",
                                                  "loss_floor", "ece_max")}, "alpha_raw": P_CUTOFF},
            "inference_skipped": None if events_ok else "insufficient success or failure pairs"}


def _report(result):
    def number(x):
        return "산출 불가" if x is None else f"{x:.8g}"

    def percent(x):
        return "산출 불가" if x is None else f"{x:.4%}"

    cnt, dev = result["counts"], result["development_counts"]
    contrast, inf = result["contrast"], result["influence"]
    cut = contrast["thresholds"]
    ci = contrast["ci95"]
    bounds = "산출 불가" if ci is None else f"[{percent(ci[0])}, {percent(ci[1])}]"
    checks = contrast["conditions"]
    lines = [
        "# 실험 A · FI2 원천 쌍을 재사용한 보조 분석",
        "",
        "H2d2에서 고정한 설명모형에 ρ와 ε을 함께 넣으면 두 등록 ID가 모두 수락될 확률을 더 잘 예측하는지 살폈다.",
        "기존 FI2 원천을 재사용했으므로 독립적인 확증 결과로 해석할 수 없다. 기존 H2-F와 C3-F의 판정은 유지한다.",
        "",
        "## 분석 단위와 사건",
        "",
        f"J_s11의 CA2 임계값 τ = {result['tau']!r}을 고정하고 점수가 τ보다 큰 ID만 수락했다.",
        "정답 키와 혼합 비율은 판별기 예측을 저장한 뒤 설명모형에 사용했다. H2d2 평균, 표준편차와 계수를 그대로 썼다.",
        f"FI2의 {cnt['unique_pairs']:,}쌍마다 38개 조건의 Brier 손실을 평균한 뒤 쌍에 동일한 가중치를 부여했다.",
        f"총 {cnt['rows']:,}건 중 {cnt['success_queries']:,}건에서 두 ID를 모두 수락했다"
        f"({percent(result['success_rate'])}). 같은 쌍이 조건에 따라 성공과 실패 양쪽에 포함될 수 있다.",
        "",
        "| 자료 | 성공 경험 쌍 | 실패 경험 쌍 |",
        "|---|---:|---:|",
        f"| H2d2 | {dev['unique_success_pairs']:,} | {dev['unique_failure_pairs']:,} |",
        f"| FI2A | {cnt['unique_success_pairs']:,} | {cnt['unique_failure_pairs']:,} |",
        "",
        "## 예측 손실",
        "",
        "| 모형 | 쌍별 평균 Brier | B 대비 상대 개선율 | H2d2 수렴 |",
        "|---|---:|---:|---|",
    ]
    for name, loss in result["mean_brier_per_pair"].items():
        skill = "기준" if name == "B" else percent(_skill(contrast["L_B"], loss, cut["loss_floor"]))
        conv = "예" if result["converged"][name] else "아니요"
        lines.append(f"| {name} | {number(loss)} | {skill} | {conv} |")
    lines += [
        "",
        "B_rho와 B_eps는 기술통계만 제시한다. 주 비교는 B와 B_rho_eps 간의 보조 분석이다.",
        f"절대 손실 감소는 {number(contrast['abs_improvement'])}, 상대 개선율은 {percent(contrast['skill'])}이다.",
        f"상대 개선율의 95% 쌍 부트스트랩 구간은 {bounds}이며 확장 모형의 10구간 ECE는 {number(contrast['ece_ext'])}이다.",
        f"쌍별 손실 차이에 대한 양측 중심화 studentized 부트스트랩의 원 p값은 {number(contrast['p_raw'])}이다.",
        "이 p값은 다중비교 보정을 거치지 않았으며 기존 검정군에 추가하지 않는다.",
    ]
    boot = contrast["skill_bootstrap"]
    if boot is None:
        lines.append("성공 또는 실패 쌍 수가 부족해 부트스트랩 신뢰구간과 원 p값을 산출하지 않았다.")
    else:
        lines.append(f"각 부트스트랩을 원천 쌍 단위로 {boot['B']:,}회 수행했다. "
                     f"기준 손실이 하한 이하인 재표본은 {boot['degenerate_resamples']:,}개다.")
        if boot["ci_support_withheld"]:
            lines.append("재표본의 기준 손실 문제로 신뢰구간 하한 기준의 충족을 인정하지 않는다.")
    verdict = "모두 충족" if contrast["technical_criteria_met"] else "일부 미충족 또는 산출 불가"
    lines += ["", "## 보조 분석의 수치 기준", "", f"종합 결과는 **{verdict}**이다.", ""]
    criteria = {
        "events_dev_ok": f"H2d2 성공 {cut['min_success_pairs']}쌍 이상, 실패 {cut['min_failure_pairs']}쌍 이상",
        "events_eval_ok": f"FI2A 성공 {cut['min_success_pairs']}쌍 이상, 실패 {cut['min_failure_pairs']}쌍 이상",
        "converged_B": "H2d2 기준 모형 수렴", "converged_B_rho_eps": "H2d2 확장 모형 수렴",
        "ratio_defined": f"기준 모형 손실 > {cut['loss_floor']:g}",
        "skill_ge_min": f"상대 개선율 ≥ {cut['skill_min']:.0%}",
        "ci_lower_gt_0": "유효한 95% 신뢰구간 하한 > 0",
        "ece_ok": f"확장 모형 ECE ≤ {cut['ece_max']:g}",
        "p_raw_lt_alpha": f"양측 원 p값 < {cut['alpha_raw']:g}",
    }
    for key, label in criteria.items():
        lines.append(f"- {label} — {'충족' if checks[key] else '미충족 또는 산출 불가'}")
    lines += [
        "", "## 한 쌍의 영향", "",
        f"쌍별 Brier 차이의 절댓값이 가장 큰 쌍은 {inf['pair']:,}번이다(0부터 시작). "
        f"이 쌍의 손실 감소량은 {number(inf['pair_improvement'])}이며 "
        f"전체 순감소량 합계에서 차지하는 부호 있는 비율은 {percent(inf['signed_share'])}이다.",
        "양수와 음수의 상쇄로 이 비율이 100%를 넘거나 음수가 될 수 있다. 전체 순감소량이 0이면 비율을 계산하지 않는다.",
        f"해당 쌍을 제외한 상대 개선율은 {percent(inf['skill_without_pair'])}이다. "
        "이 값은 참고용이며 위 분석에는 모든 쌍을 포함했다.", "",
    ]
    return "\n".join(lines)


@torch.no_grad()
def score(parent, lg, dest: Path, features: np.ndarray, labels: dict, lock: dict) -> None:
    if features.shape != (N_ROWS, 48) or features.dtype != np.float32 or lg.L != 32:
        raise Blocked("Expected 1,900,000 x 48 float32 FI2A features and top-32 candidates")
    tau, fit, dev, el = _locked_models(parent, lock)
    diag = _judge(lg, features, tau, dest / "predictions_FI2A_J.npz")
    _grid(labels, lg.M)
    y = h2f._event(diag["out"], labels)
    counts = h2f._counts(y, labels["pair"])
    pred = _predict(lg, features, labels, diag, fit)
    save_npz(dest / "rows_FI2A.npz", pair=labels["pair"], cond=labels["cond"], y=y.cpu().numpy(),
             **{f"p_{name}": p.cpu().numpy() for name, p in pred.items()})

    pair = tensor(labels["pair"]).long()
    yf = y.double()
    losses = {name: per_pair_brier(p, yf, pair) for name, p in pred.items()}
    means = {name: float(loss.mean()) for name, loss in losses.items()}
    ece = expected_calibration_error(pred[EXT], yf, parent.cfg["h2f"]["ece_bins"])
    contrast = _contrast(parent, dev, counts, losses, ece)
    floor = contrast["thresholds"]["loss_floor"]
    result = {
        "split": "FI2A", "parent_run_id": parent.run_id, "analysis_role": "secondary_FI2_reuse",
        "formal_claim_update": False, "unchanged_claims": ["H2-F", "C3-F"],
        "judge": JUDGE, "tau": tau, "explainer_lock_content_sha": el["content_sha"],
        "fit_sha": el["fit_sha"], "standardisation": "frozen H2d2", "converged": dev["converged"],
        "event": "both true IDs accepted", "conditions_per_pair": N_CONDITIONS,
        "counts": counts, "development_counts": dev["counts"], "success_rate": float(yf.mean()),
        "mean_brier_per_pair": means, "contrast": contrast,
        "exploratory": {name: {"role": "descriptive_only", "mean_brier": means[name],
                               "skill_vs_B": _skill(means["B"], means[name], floor)}
                        for name in h2f.EXPLORATORY},
        "influence": _influence(losses["B"], losses[EXT], floor),
    }
    write_json(dest / "evaluation.json", result)
    write_text(dest / "report.md", _report(result))
