from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from prc_ss import config, progress

TOL = 1e-9


def full_success(out: np.ndarray, id1: np.ndarray, id2: np.ndarray) -> np.ndarray:
    a = np.minimum(out[:, 0], out[:, 1]), np.maximum(out[:, 0], out[:, 1])
    t = np.minimum(id1, id2), np.maximum(id1, id2)
    return (a[0] == t[0]) & (a[1] == t[1])


def misattributed(out: np.ndarray, id1: np.ndarray, id2: np.ndarray) -> np.ndarray:
    bad = np.zeros(len(out), bool)
    for j in range(2):
        o = out[:, j]
        bad |= (o >= 0) & (o != id1) & (o != id2)
    return bad


def main() -> None:
    cfg = config.load()
    P = cfg["paths"]
    progress.init("VERIFY", P["logs"], control=Path(P["state"]) / "control.json")
    root = Path(P["root"])
    rd = root / "results"
    e5 = json.loads((rd / "e5_results.json").read_text(encoding="utf-8"))
    s0 = cfg["seeds"]["primary_judge_seed"]
    q = {}
    for g in range(4):
        with np.load(Path(P["manifests"]) / f"queries_FI_G{g}.npz") as d:
            q[g] = (d["id1"], d["id2"])
    checks, full = [], {}
    files = sorted((rd / "predictions").glob("FI_*.npz"))
    for p in progress.bar(files, desc="re-aggregate FI predictions", unit="cfg"):
        c = p.stem[3:]
        with np.load(p) as d:
            tau = float(d["tau"])
            for g in range(4):
                ids, sc, out = d[f"G{g}_pre_ids"], d[f"G{g}_score"], d[f"G{g}_out"]
                re_out = np.where((ids >= 0) & (sc.astype(np.float64) > tau), ids, -1)
                checks.append({"check": f"{c} G{g} decide", "ok": bool((re_out == out).all())})
                mis = misattributed(out, *q[g])
                ref = e5["misattribution"]
                fam = ref["H1_family"] if c in ref["H1_family"] else ref["aux_family"]
                if c in fam:
                    r = fam[c][f"G{g}"]
                    delta = ref["delta_h1"] if c in ref["H1_family"] else ref["delta_aux"]
                    k, n = int(mis.sum()), len(mis)
                    u = 1.0 if k == n else float(beta.ppf(1 - delta, k + 1, n - k))
                    checks.append({"check": f"{c} G{g} misattribution", "ok": k == r["errors"] and n == r["n"]
                                   and abs(u - r["cp_upper"]) < 1e-7, "k": k, "cp_upper": u})
                if g == 2:
                    full[c] = full_success(out, *q[2])
        if c in e5["rates_FI_G2"]:
            r = e5["rates_FI_G2"][c]
            checks.append({"check": f"{c} FI_G2 rate", "ok": int(full[c].sum()) == r["k"] and len(full[c]) == r["n"],
                           "k": int(full[c].sum())})
    a, b = full[f"J_s{s0}"], full[f"I_s{s0}"]
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if n10 + n01 == 0 else float(binomtest(n10, n10 + n01, 0.5).pvalue)
    h1 = e5["H1_raw"]
    checks.append({"check": "H1 diff", "ok": abs((a.mean() - b.mean()) - h1["diff"]) < TOL,
                   "diff": float(a.mean() - b.mean())})
    checks.append({"check": "H1 McNemar p", "ok": abs(p - h1["p"]) < 1e-9, "p": p,
                   "discordant": [n10, n01]})
    ok = bool(all(x["ok"] for x in checks))
    rep = {"status": "PASS" if ok else "FAIL", "n_checks": len(checks),
           "failed": [x for x in checks if not x["ok"]], "checks": checks}
    out = rd / "verification_report.json"
    out.write_text(json.dumps(rep, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    vr = validation_report(cfg, ok, out)
    progress.log(f"G7 independent re-aggregation: {rep['status']} ({len(checks)} checks, "
                 f"{len(rep['failed'])} failed) -> {out}")
    progress.log("validation G0-G7: " + ", ".join(f"{k}={v['status']}" for k, v in vr.items()))
    sys.exit(0 if ok and all(v["status"] == "PASS" for v in vr.values()) else 1)


def validation_report(cfg: dict, g7_ok: bool, g7_path: Path) -> dict:
    P = cfg["paths"]
    s = json.loads((Path(P["state"]) / "experiment_state.json").read_text(encoding="utf-8"))
    R = s["stage_results"]

    def stat(*stages):
        return all(R[x]["status"] == "TECH_PASS" for x in stages)

    tests = Path(P["state"]) / "unit_tests.status"
    runs = Path(P["runs"])
    wl = sorted(runs.glob("E0_repro*/weight_load_report.json"))
    health = sorted((Path(P["root"]) / "models_judges").glob("*.health.jsonl"))
    rep = {
        "G0_input": {"ok": R["E0"].get("parts", {}).get("prepare") == "TECH_PASS",
                     "evidence": "E0 prepare: assets, COCO split, manifests"},
        "G1_spec": {"ok": s.get("config_hash") is not None,
                    "evidence": "config.load schema+semantic checks; specs/parameter_registry.csv; config_hash in state"},
        "G2_independent_calc": {"ok": tests.exists() and tests.read_text().startswith("PASS"),
                                "evidence": str(tests)},
        "G3_data_weights": {"ok": bool(wl) and stat("E1", "E2"),
                            "evidence": [str(p) for p in wl[-1:]] + ["E1/E2 TECH_PASS (manifest counts)"]},
        "G4_diagnostic": {"ok": stat("E0") and len(health) > 0,
                          "evidence": ["E0 synthetic judge-training cost run", f"{len(health)} health logs"]},
        "G5_pilot": {"ok": stat("E0") and "E0_to_E1" in s.get("approvals", {}),
                     "evidence": "E0 gate + user approval E0_to_E1"},
        "G6_main": {"ok": stat("E3", "E4", "LOCK", "E5", "E6") and s.get("lock") is not None,
                    "evidence": "E3-E6 TECH_PASS with LOCK hashes"},
        "G7_reaggregation": {"ok": g7_ok, "evidence": str(g7_path)},
    }
    for v in rep.values():
        v["status"] = "PASS" if v.pop("ok") else "FAIL"
    (Path(P["root"]) / "results" / "validation_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


if __name__ == "__main__":
    main()
