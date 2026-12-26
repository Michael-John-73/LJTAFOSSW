from __future__ import annotations

import platform
import sys
import time

from scipy import stats as st

from prc_ss import progress

from .common import (CONFIG_PATH, Blocked, Run, code_hashes, dumps, sha256_bytes, sha256_file, sha256_json,
                     stage, write_json)
from .legacy import Legacy

GROUP_DEF = {
    "G0": "unmarked: subtype A single D0(a); subtype B D0(a)+D0(b) mix (ids -1)",
    "G1": "one registered source: subtype A ka(a)+D0(b), w1=alpha; subtype B single ka(a), w1=1",
    "G2": "two different registered sources: ka(a)+kb(b), w1=alpha, w2=1-alpha",
    "G3": "unregistered included: subtype A ka(a)+U(b), id2=-1; subtype B U(a)+U(b), ids -1",
}


def configs26(cfg: dict) -> list[str]:
    from prc_ss.methods import cid
    seeds = cfg["seeds"]["model_seeds"]
    return [cid(m, s) for m in cfg["learned_methods"] for s in seeds] + ["R_LS"] + list(cfg["a4"]["cells"])


def max_errors(n: int, delta: float, target: float) -> int:
    from prc_ss.stats import cp_upper
    k = -1
    while cp_upper(k + 1, n, delta) <= target:
        k += 1
    return k


def design_checks(cfg: dict) -> dict:
    cal, h = cfg["calibration"], cfg["h2f"]
    delta = cal["alpha"] / cal["family_size"]
    n_ca, n_fi = cfg["splits"]["CA2"], cfg["splits"]["FI2"]
    k_ca = max_errors(n_ca, delta, cal["design_p"])
    k_fi = max_errors(n_fi, delta, cal["target_rate"])
    p_pass = float(st.binom.cdf(k_fi, n_fi, cal["design_p"]))
    n_h2 = cfg["splits"]["H2d2"]
    p_h2 = float(st.binom.sf(h["min_success_pairs"] - 1, n_h2, h["design_pair_success_p"]))
    out = {"delta": delta,
           "CA2_max_errors_for_design_p": k_ca, "CA2_expected": cal["expected_ca2_max_errors"],
           "FI2_max_errors_for_target": k_fi, "FI2_expected": cal["expected_fi2_max_errors"],
           "P_group_pass_given_design_p": p_pass,
           "P_h2_success_pairs_ge_min_given_design": p_h2,
           "note": "design scenarios only; not measured values or family-wide pass probability"}
    out["consistent"] = (k_ca == cal["expected_ca2_max_errors"] and k_fi == cal["expected_fi2_max_errors"])
    return out


def split_access(cfg: dict) -> dict:
    return {
        "old_FI": {"stages": {"historical": None}, "role": "historical_diagnostic (read-only)"},
        "old_TR": {"stages": {"dev-controls": None, "alt-c3r": None, "alt-c45r": None},
                   "role": "development (A5 training, C3/C4/C5 diagnostics, alt training)"},
        "old_DV": {"stages": {"dev-controls": None, "alt-c3r": None, "alt-c45r": None},
                   "role": "development (A5 halves, power scenarios, alt selection)"},
        "CA2": {"stages": {"make-data": None, "calibrate": None}, "role": "tau selection only"},
        "FI2": {"stages": {"make-data": None, "score": "evaluation_lock.json"},
                "role": "confirmation; opened once after lock"},
        "H2d2": {"stages": {"make-data": None, "fit-explainer": "evaluation_lock.json"},
                 "role": "explainer fit and base rate (after J/tau lock)"},
        "H2f2": {"stages": {"make-data": None, "score-h2": "explainer_lock.json"},
                 "role": "explainer single evaluation after explainer lock"},
    }


def build(run: Run, lg: Legacy) -> tuple[dict, dict]:
    from prc_ss import manifests
    from prc_ss.methods import cid
    cfg, oc = run.cfg, lg.cfg
    if cfg["candidates_L"] != lg.L:
        raise Blocked(f"candidates_L {cfg['candidates_L']} != old run {lg.L}")
    if cfg["seeds"]["model_seeds"] != lg.seeds:
        raise Blocked("model seeds differ from the old run")
    rls = lg.rls_lambda()
    if abs(rls - cfg["rls_lambda"]) > 1e-12:
        raise Blocked(f"old R_LS lambda {rls} != registered {cfg['rls_lambda']}")
    if list(oc["conditions"]["h2_T"]) != list(cfg["h2f"]["T"]):
        raise Blocked("H2 transforms differ from the old configuration")
    main = [{"cond_id": i, "alpha": a, "T": manifests.TRANSFORMS[t]}
            for i, (a, t) in enumerate(manifests.main_conditions(oc))]
    h2 = [{"cond_id": i, "alpha": a, "T": manifests.TRANSFORMS[t]}
          for i, (a, t) in enumerate(manifests.grid(oc["conditions"]["map_alpha"], oc["conditions"]["h2_T"]))]
    c26 = configs26(cfg)
    fam = [{"config": c, "group": g} for c in c26 for g in cfg["groups"]]
    if len(fam) != cfg["calibration"]["family_size"]:
        raise Blocked(f"calibration family {len(fam)} != {cfg['calibration']['family_size']}")
    if len(cfg["effects"]["family"]) != 8:
        raise Blocked("effect family must have 8 members")
    checks = design_checks(cfg)
    if not checks["consistent"]:
        raise Blocked(f"design checks differ from registered values: {checks}")
    s0, seeds = cfg["seeds"]["primary_model_seed"], cfg["seeds"]["model_seeds"]
    contrasts = {}
    for h, (a, b) in cfg["contrasts"].items():
        rep = [s for s in seeds if s != s0]
        contrasts[h] = {"experimental": a, "control": b,
                        "primary": [cid(a, s0), cid(b, None if b == "R_LS" else s0)],
                        "replication": {str(s): [cid(a, s), cid(b, None if b == "R_LS" else s)] for s in rep},
                        "denominator": f"FI2 G2, {cfg['splits']['FI2']} pairs, one query per pair",
                        "outcome": "binary full recovery (hold and candidate miss count as failure)",
                        "test": "two-sided exact McNemar; paired bootstrap 95% CI "
                                f"({cfg['effects']['bootstrap']} resamples)",
                        "far_condition": "both methods, all seeds, all 4 groups: one-sided CP upper <= target"
                                         " (R_LS counted once)"}
    contrasts["H1-F"]["extra"] = {"flops_increase_max": cfg["effects"]["flops_tolerance"],
                                  "target_margin_pp_reported_separately": cfg["effects"]["target_margin_pp"]}
    contrasts["C1-F"]["extra"] = {"capacity_ratio": cfg["effects"]["capacity_ratio"], "ratio": "N_Icap/N_J"}
    contrasts["C2-F"]["extra"] = {"capacity_ratio": cfg["effects"]["capacity_ratio"], "ratio": "N_Jsep/N_J0"}
    contrasts["C4-F"]["extra"] = {"record": "identical unique-sample exposure (48/step)"}
    contrasts["C5-F"]["extra"] = {"record": "nominal loss terms 64 vs actual backward/FLOPs/time budget",
                                  "grad_compute_match_claim_requires_tol": cfg["effects"]["grad_flops_match_tol"]}
    old_in = lg.input_hashes()
    proto = {
        "design_id": cfg["design_id"], "design_version": cfg["design_version"], "run_id": run.run_id,
        "base_protocol": cfg["base_protocol"], "instruction_doc": cfg["instruction_doc"],
        "followup_config_sha": sha256_file(CONFIG_PATH),
        "old_study_config_hash": old_in["study_config_hash"],
        "old_inputs_sha": sha256_json(old_in["files"]),
        "code_sha": code_hashes(),
        "seeds": cfg["seeds"], "old_model_seeds": seeds,
        "splits": cfg["splits"], "groups": GROUP_DEF,
        "main_conditions": main, "main_conditions_sha": sha256_json(main),
        "h2_conditions": h2, "h2_conditions_sha": sha256_json(h2),
        "condition_assignment": "per pair and group: condition = H mod 20, subtype = H mod 2 (independent, "
                                "SHA-256 of synth seed, split, group, pair)",
        "keybook": {"registered": lg.M, "unregistered": oc["keys"]["unregistered"], "bits": oc["keys"]["bits"],
                    "unregistered_block_of": cfg["unregistered_block_of"]},
        "generation_inherited": {"generation": oc["generation"], "ss_official": oc["ss_official"],
                                 "extractor": oc["paths"]["extractor"], "sd_ckpt": oc["paths"]["sd_ckpt"]},
        "candidates_L": cfg["candidates_L"], "rls_lambda": cfg["rls_lambda"], "a4": cfg["a4"],
        "calibration": {**cfg["calibration"], "configs": c26, "family": fam,
                        "rule": "per config one tau shared by 4 groups; per group 2nd largest finite wrong "
                                "score (max_err=1); tau = max over groups; accept iff score > tau",
                        "descriptive_only": cfg["calibration"]["descriptive_configs"]},
        "effects": cfg["effects"], "contrasts": contrasts,
        "h2f": {**cfg["h2f"], "models": {"main": ["B", "B_rho_eps"], "exploratory": ["B_rho", "B_eps"]},
                "event": "J_s11 with its CA2 tau accepts both true IDs",
                "skill": "1 - L_E/L_B over per-pair mean Brier (38 conditions), pairs equally weighted",
                "p_value": "two-sided centred studentized paired bootstrap of per-pair loss differences"},
        "power": cfg["power"], "a5": cfg["a5"], "dev": cfg["dev"], "alt": cfg["alt"],
        "design_checks": checks, "split_access": split_access(cfg),
        "roles": {"historical": "historical_diagnostic (A1-A3 on old FI, A5 on old TR/DV)",
                  "dev-controls": "development only; never selects rules from FI2",
                  "confirmation": "FI2 (H1-F, C1-F..C6-F, FAR bounds), H2f2 (H2-F)",
                  "excluded": "C7 (not re-tested); alt C3-R/C4/5-R are separate study IDs"},
        "status_vocab": {"stage": ["PLANNED", "BLOCKED", "COMPLETE"],
                         "hypothesis": ["SUPPORTED", "OPPOSITE", "INCONCLUSIVE", "NOT_ESTIMATED"]},
        "row_id": ["run_id", "split", "pair_id", "group", "condition_id"],
        "prediction_key": ["run_id", "split", "pair_id", "group", "condition_id", "method", "seed"],
    }
    index = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "old_inputs": old_in,
             "missing_old_inputs": [p for p, h in old_in["files"].items() if h is None],
             "environment": {"python": sys.version, "platform": platform.platform()},
             "split_access": proto["split_access"], "calibration_family": fam,
             "design_checks": checks}
    return proto, index


def main(a) -> None:
    run = Run(a.project_root, a.run_id)
    with stage(run, "design", "protocol / input index / split access table"):
        lg = Legacy()
        proto, index = build(run, lg)
        if index["missing_old_inputs"]:
            raise Blocked(f"old-run inputs missing: {index['missing_old_inputs'][:10]}")
        pp = run.d("protocol") / "protocol.json"
        if run.status("design") == "COMPLETE" and pp.exists():
            if sha256_file(pp) != sha256_bytes(dumps(proto).encode("utf-8")):
                raise Blocked("protocol differs from the recorded design (config/code/old inputs changed); "
                              "use a new --run-id")
        write_json(pp, proto)
        ip = write_json(run.d("protocol") / "input_index.json", index)
        run.set_status("design", "COMPLETE", [pp], protocol_sha=sha256_file(pp), input_index=str(ip))
        progress.log(f"design COMPLETE: {pp}")
        progress.log(f"design checks: {proto['design_checks']}")
