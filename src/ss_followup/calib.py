from __future__ import annotations

from pathlib import Path

import numpy as np

from prc_ss import progress

from . import cells
from .common import Blocked, Run, load_npz, read_json, save_npz, sha256_array, sha256_file, stage, \
    write_json
from .cuda_analysis import check_scores, decide, full_match, group_metrics, outcomes, select_tau, wrong_scores
from .data import GROUPED, load_features, load_labels, set_names
from .legacy import Legacy


def config_table(cfg: dict) -> dict[str, dict]:
    from prc_ss.methods import cid
    t: dict[str, dict] = {}
    for m in cfg["learned_methods"]:
        for s in cfg["seeds"]["model_seeds"]:
            t[cid(m, s)] = {"kind": "learned", "method": m, "seed": s, "family": True}
    t["R_LS"] = {"kind": "rule", "method": "R_LS", "seed": None, "family": True}
    for c in cfg["a4"]["cells"]:
        t[c] = {"kind": "cell", "method": c, "seed": None, "family": True}
    for c in cfg["calibration"]["descriptive_configs"]:
        t[c] = {"kind": "rule", "method": c, "seed": None, "family": False}
    return t


def check_table(table: dict, proto: dict) -> None:
    fam = [c for c, s in table.items() if s["family"]]
    if fam != list(proto["calibration"]["configs"]):
        raise Blocked("configuration table differs from the protocol calibration family")


class Predictor:

    def __init__(self, lg: Legacy, cfg: dict, device):
        self.lg, self.cfg, self.dev = lg, cfg, device
        self.K = lg.K_pm(device)
        self.batch = lg.judge_batch()
        self.LD = lg.loader(device)
        if abs(self.LD.lam - cfg["rls_lambda"]) > 1e-12:
            raise Blocked(f"R_LS lambda {self.LD.lam} != registered {cfg['rls_lambda']}")

    def __call__(self, c: str, spec: dict, f: np.ndarray, desc: str) -> tuple[dict, dict | None]:
        a4 = self.cfg["a4"]
        if spec["kind"] == "cell":
            o = cells.predict(c, f, self.K, self.lg.L, self.dev, self.batch, a4["lambda"], a4["eps"], desc,
                              compare_rls=(c == "A4_soft_joint"))
            out = {"ids": o["ids"], "score": o["score"], "cand": o["cand"], "x_zero": o["x_zero"]}
            corr = o.get("_rls_correspondence")
        else:
            o = self.LD.predict(spec["method"], spec["seed"], f, self.K, self.batch, desc)
            out = {"ids": o["ids"], "score": o["score"]}
            if o.get("cand") is not None:
                out["cand"] = o["cand"]
            corr = None
        out["ids"] = np.asarray(out["ids"], np.int64)
        out["score"] = np.asarray(out["score"], np.float64)
        check_scores(out["score"], out["ids"], desc)
        return out, corr


def group_key(split: str, gi: int) -> str:
    return f"G{gi}_" if split in GROUPED else ""


def predict_split(run: Run, P: Predictor, table: dict, split: str, stage_name: str, out_dir: Path,
                  purpose: str, taus: dict | None = None) -> dict:
    names = set_names(split)
    feats = {n: np.ascontiguousarray(np.asarray(load_features(run, n, stage_name, purpose), np.float32))
             for n in names}
    fsha = {n: sha256_array(v) for n, v in feats.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_p = out_dir / "index.json"
    index = read_json(idx_p) if idx_p.exists() else {}
    for c, spec in progress.bar(list(table.items()), desc=f"{split} predictions {len(table)} configs", unit="cfg"):
        p = out_dir / f"{split}_{c}.npz"
        tau = None if taus is None else float(taus[c])
        rec = index.get(c)
        if (rec and p.exists() and rec.get("features_sha") == fsha and rec.get("tau") == tau
                and sha256_file(p) == rec.get("sha256")):
            continue
        saved: dict[str, np.ndarray] = {}
        corr = {}
        for gi, n in enumerate(names):
            o, cr = P(c, spec, feats[n], f"{c} {n}")
            k = group_key(split, gi)
            saved.update({f"{k}{key}": v for key, v in o.items()})
            if tau is not None:
                saved[f"{k}out"] = decide(o["ids"], o["score"], tau)
            if cr:
                corr[n] = cr
        if tau is not None:
            saved["tau"] = np.float64(tau)
        save_npz(p, **saved)
        index[c] = {"file": str(p), "sha256": sha256_file(p), "features_sha": fsha, "tau": tau,
                    "rows": {n: int(len(v)) for n, v in feats.items()}, "spec": spec,
                    "rls_correspondence": corr or None}
        write_json(idx_p, index)
        progress.checkpoint()
    return index


def _tau_kind(tau: float) -> str:
    if tau == float("-inf"):
        return "sentinel_-inf (at most max_err finite wrong scores in every group: every valid id accepted)"
    return "finite"


def main(a) -> None:
    import torch
    run = Run(a.project_root, a.run_id, a.protocol)
    with stage(run, "calibrate", "CA2 tau for 26 configurations (+ descriptive R_corr)",
               requires=("design", "make-data")):
        proto, cfg = run.protocol(), run.cfg
        table = config_table(cfg)
        check_table(table, proto)
        max_err = int(proto["design_checks"]["CA2_max_errors_for_design_p"])
        if max_err != cfg["calibration"]["expected_ca2_max_errors"]:
            raise Blocked(f"CA2 max errors {max_err} != registered {cfg['calibration']['expected_ca2_max_errors']}")
        lg = Legacy()
        P = Predictor(lg, cfg, torch.device("cuda"))
        cd = run.d("calibration")
        pdir = cd / "predictions"
        index = predict_split(run, P, table, "CA2", "calibrate", pdir, "tau calibration (model input only)")


        names = set_names("CA2")
        lab = {n: load_labels(run, n, "calibrate", "tau calibration labels") for n in names}
        thresholds, counts = {}, {}
        for c, spec in progress.bar(list(table.items()), desc="select tau", unit="cfg"):
            pr = load_npz(pdir / f"CA2_{c}.npz")
            ws = {f"G{gi}": wrong_scores(pr[f"G{gi}_ids"], pr[f"G{gi}_score"], lab[n]["id1"], lab[n]["id2"])
                  for gi, n in enumerate(names)}
            t = select_tau(ws, max_err)
            tau = t["tau"]
            per = {}
            for gi, n in enumerate(names):
                ids, sc = pr[f"G{gi}_ids"], pr[f"G{gi}_score"]
                id1, id2 = lab[n]["id1"], lab[n]["id2"]
                out = decide(ids, sc, tau)
                oc = outcomes(out, id1, id2)
                g = f"G{gi}"
                if int(oc["mis"].sum()) != t["calib_errors"][g]:
                    raise RuntimeError(f"{c} {g}: misattribution count differs from the tau rule count")
                metrics = group_metrics(ids, out, id1, id2)
                per[g] = {**metrics, "finite_wrong_scores": int(ws[g].isfinite().sum()),
                          "errors_at_tau": t["calib_errors"][g], "accept_any_rate": metrics["nonempty_output_rate"],
                          "pre_threshold_full": int(full_match(ids, id1, id2).sum()),
                          "full_recovery": int(oc["full"].sum())}
            g2 = per["G2"]
            thresholds[c] = {**spec, "tau": tau, "tau_kind": _tau_kind(tau), "per_group_tau": t["per_group_tau"],
                             "calib_errors": t["calib_errors"], "max_errors_per_group": max_err,
                             "n": {f"G{gi}": int(len(lab[n]["id1"])) for gi, n in enumerate(names)},
                             "G2_accept_any_rate": g2["accept_any_rate"],
                             "G2_full_recovery_rate": g2["full_recovery"] / g2["n"],
                             "all_held": all(per[g]["nonempty_output_rate"] == 0 for g in per),
                             "prediction_sha": index[c]["sha256"]}
            counts[c] = per
        rule = proto["calibration"]["rule"]
        tp = write_json(cd / "thresholds.json",
                        {"split": "CA2", "rule": rule, "max_errors_per_group": max_err,
                         "family": [c for c, s in table.items() if s["family"]],
                         "descriptive_only": [c for c, s in table.items() if not s["family"]],
                         "score_assignment": "I/I_cap: per-id score; J, R_LS, A4 cells: set score on every member",
                         "note": "CA2 selects tau only; FAR eligibility is concluded on FI2",
                         "configs": thresholds})
        cp = write_json(cd / "counts.json", {"split": "CA2", "configs": counts})
        run.set_status("calibrate", "COMPLETE", [tp, cp, pdir / "index.json"], thresholds_sha=sha256_file(tp))
        for c in table:
            progress.log(f"tau[{c}] = {thresholds[c]['tau']:.6g}  errors {thresholds[c]['calib_errors']}  "
                         f"G2 full {thresholds[c]['G2_full_recovery_rate']:.4f}")
        progress.log(f"calibrate COMPLETE: {tp}")
