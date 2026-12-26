from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from prc_ss import calibrate, config, stats
from prc_ss import state as st


class TestStats(unittest.TestCase):
    def test_cp_zero_errors(self):

        u = stats.cp_upper(0, 10000, 0.05 / 12)
        self.assertAlmostEqual(u, 1 - (0.05 / 12) ** (1 / 10000), places=10)
        self.assertLess(u, 1e-3)

    def test_cp_monotone(self):
        self.assertLess(stats.cp_upper(1, 10000, 0.01), stats.cp_upper(2, 10000, 0.01))
        self.assertEqual(stats.cp_upper(5, 5, 0.01), 1.0)

    def test_holm_keeps_missing_in_family(self):
        r = stats.holm({"a": 0.01, "b": 0.04, "c": None}, 0.05)
        self.assertAlmostEqual(r["a"]["p_holm"], 0.03)
        self.assertTrue(r["a"]["reject"])
        self.assertAlmostEqual(r["b"]["p_holm"], 0.08)
        self.assertFalse(r["b"]["reject"])
        self.assertIsNone(r["c"]["p_holm"])

    def test_holm_stepdown_stops(self):
        r = stats.holm({"a": 0.001, "b": 0.03, "c": 0.02}, 0.05)
        self.assertTrue(r["a"]["reject"])
        self.assertTrue(r["c"]["reject"])
        self.assertTrue(r["b"]["reject"])
        r = stats.holm({"a": 0.001, "b": 0.03, "c": 0.04}, 0.05)
        self.assertFalse(r["b"]["reject"])
        self.assertFalse(r["c"]["reject"])

    def test_mcnemar(self):
        x = np.array([1] * 10 + [0] * 5, bool)
        y = np.array([0] * 10 + [0] * 5, bool)
        r = stats.mcnemar_exact(x, y)
        self.assertEqual((r["b_x_only"], r["c_y_only"]), (10, 0))
        self.assertAlmostEqual(r["p"], 2 * 0.5 ** 10)
        self.assertEqual(stats.mcnemar_exact(x, x)["p"], 1.0)

    def test_bootstrap_ci_contains_diff(self):
        rng = np.random.default_rng(0)
        x = rng.random(500) < 0.6
        y = rng.random(500) < 0.5
        r = stats.paired_bootstrap_diff(x, y, 2000, 1)
        self.assertLess(r["ci95"][0], r["diff"])
        self.assertGreater(r["ci95"][1], r["diff"])

    def test_permutation_and_studentized(self):
        rng = np.random.default_rng(1)
        d0 = rng.normal(0, 1, 300)
        d1 = rng.normal(0.5, 1, 300)
        self.assertGreater(stats.paired_permutation_p(d0, 2000, 2), 0.01)
        self.assertLess(stats.paired_permutation_p(d1, 2000, 2), 0.001)
        self.assertLess(stats.studentized_bootstrap_p(d1, 2000, 3), 0.001)
        self.assertIsNone(stats.studentized_bootstrap_p(np.zeros(10), 100, 3))

    def test_logistic_matches_known_signal(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(4000, 2))
        p = 1 / (1 + np.exp(-(0.3 + 1.5 * X[:, 0])))
        y = (rng.random(4000) < p).astype(float)
        m = stats.fit_logistic(X, y, 1.0)
        self.assertTrue(m["converged"])
        self.assertAlmostEqual(m["coef"][1], 1.5, delta=0.15)
        self.assertAlmostEqual(m["coef"][2], 0.0, delta=0.1)
        self.assertLess(stats.ece(stats.predict_logistic(m, X), y), 0.03)

    def test_wilson(self):
        lo, hi = stats.wilson(50, 100)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertTrue(all(math.isnan(v) for v in stats.wilson(0, 0)))


class TestCalibrate(unittest.TestCase):
    def setUp(self):
        self.id1 = np.array([1, 2, 3, 4, 5])
        self.id2 = np.array([6, -1, 7, -1, -1])

    def test_outcomes(self):
        out = np.array([[6, 1], [-1, 2], [3, 9], [-1, -1], [5, 5]])
        o = calibrate.outcomes(out, self.id1, self.id2)
        self.assertEqual(o["full"].tolist(), [True, True, False, False, False])
        self.assertEqual(o["mis"].tolist(), [False, False, True, False, False])

    def test_wrong_scores_and_tau(self):
        ids = np.array([[1, 9], [2, -1], [3, 7], [8, -1], [5, -1]])
        sc = np.array([[5., 4.], [3., 0.], [2., 2.], [7., 0.], [1., 0.]])
        ws = calibrate.wrong_scores(ids, sc, self.id1, self.id2)
        self.assertEqual(ws[0], 4.0)
        self.assertEqual(ws[3], 7.0)
        self.assertTrue(np.isneginf(ws[1]))
        r = calibrate.select_tau({"g": ws}, max_err=0)
        self.assertEqual(r["tau"], 7.0)
        r1 = calibrate.select_tau({"g": ws}, max_err=1)
        self.assertEqual(r1["tau"], 4.0)
        r2 = calibrate.select_tau({"g": ws}, max_err=2)
        self.assertTrue(np.isneginf(r2["tau"]))
        out = calibrate.decide(ids, sc, r1["tau"])
        self.assertEqual(out[3].tolist(), [8, -1])
        self.assertEqual(out[0].tolist(), [1, -1])
        self.assertEqual(calibrate.decide(ids, sc, r["tau"])[3].tolist(), [-1, -1])

    def test_failure_breakdown_exclusive(self):
        pre = np.array([[1, 6], [2, -1], [3, 9], [8, -1], [5, -1]])
        out = np.array([[1, 6], [-1, -1], [3, 9], [-1, -1], [5, -1]])
        cand = np.array([[1, 6, 0], [2, 0, 0], [3, 9, 0], [9, 9, 9], [5, 0, 0]])
        fb = calibrate.failure_breakdown(pre, out, cand, self.id1, self.id2)
        self.assertEqual(fb["success"], 2)
        self.assertEqual(fb["candidate_miss"], 2)
        self.assertEqual(fb["acceptance_fail"], 1)
        self.assertEqual(fb["success"] + fb["candidate_miss"] + fb["set_error"] + fb["acceptance_fail"], 5)


class TestConfig(unittest.TestCase):
    def test_study_json_valid(self):
        cfg = config.load()
        self.assertEqual(sum(cfg["splits"].values()), 92000)
        self.assertEqual(cfg["calibration"]["h1_family_size"], 12)
        self.assertEqual(cfg["calibration"]["aux_family_size"], 80)

    def test_unknown_and_placeholder_rejected(self):
        cfg = config.load()
        bad = json.loads(json.dumps(cfg))
        bad["extra"] = 1
        with self.assertRaises(config.ConfigError):
            config.validate(bad)
        bad = json.loads(json.dumps(cfg))
        bad["paths"]["root"] = "TODO"
        with self.assertRaises(config.ConfigError):
            config.validate(bad)
        bad = json.loads(json.dumps(cfg))
        bad["splits"]["FI"] = 20002
        with self.assertRaises(config.ConfigError):
            config.validate(bad)


class TestLocalRun(unittest.TestCase):
    def test_run_lock_sees_live_pid(self):
        import subprocess
        self.assertTrue(st._pid_alive(os.getpid()))
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        self.assertFalse(st._pid_alive(p.pid))
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "stage.lock").write_text(f"E1 {os.getpid()} t", encoding="utf-8")
            with self.assertRaises(st.GateError):
                with st.run_lock(d, "E2"):
                    pass

    def test_pause_blocks_and_excludes_paused_time(self):
        import threading
        import time
        from prc_ss import progress
        with tempfile.TemporaryDirectory() as d:
            ctl = Path(d) / "control.json"
            progress.init("T", d, control=ctl)
            ctl.write_text('{"pause": true}', encoding="utf-8")
            threading.Timer(2.5, lambda: ctl.write_text('{"pause": false}', encoding="utf-8")).start()
            t0 = time.time()
            for _ in progress.bar(range(2), desc="t"):
                pass
            self.assertGreaterEqual(time.time() - t0, 2.0)
            pj = json.loads((Path(d) / "T.progress.json").read_text(encoding="utf-8"))
            self.assertEqual(pj["done"], 2)
            self.assertLess(pj["elapsed_s"], 1.5)
            progress.init("-", None)


class TestStateGating(unittest.TestCase):
    def test_chain(self):
        with tempfile.TemporaryDirectory() as d:
            S = st.State(d, "t", "p")
            with self.assertRaises(st.GateError):
                S.require("E1", "h")
            out = Path(d) / "o.txt"
            out.write_text("x")
            S.require("E0", "h")
            S.start("E0", "prepare")
            S.finish_part("E0", "prepare", [out])
            with self.assertRaises(st.GateError):
                S.finish("E0", "TECH_PASS", [out], required_parts=["prepare", "repro"])
            S.start("E0", "repro")
            S.finish_part("E0", "repro", [out])
            S.finish("E0", "TECH_PASS", [out], required_parts=["prepare", "repro"])
            with self.assertRaises(st.GateError):
                S.require("E1", "h")
            S.approve("E0_to_E1", "user", "ok")
            S.require("E1", "h")
            with self.assertRaises(st.GateError):
                S.require("E1", "other")
            out.write_text("changed")
            with self.assertRaises(st.GateError):
                S.require("E1", "h")
            self.assertEqual(st.State(d).s["approvals"]["E0_to_E1"]["by"], "user")

    def test_sealed_splits(self):
        with tempfile.TemporaryDirectory() as d:
            S = st.State(d, "t", "p")
            S.access("TR", "train", "E3")
            with self.assertRaises(st.GateError):
                S.access("CA", "calib", "E3")
            with self.assertRaises(st.GateError):
                S.access("FI", "eval", "E4")
            with self.assertRaises(st.GateError):
                S.access("FI", "eval", "E5")
            S.set_lock({})
            S.access("FI", "eval", "E5")
            self.assertTrue(S.s["test_accessed"])

    def test_no_margin_status(self):
        self.assertNotIn("MARGIN_NOT_MET", st.HYP_STATUS)


class TestIndependentReaggregation(unittest.TestCase):
    def test_matches_calibrate(self):
        sys.path.insert(0, str(SRC / "stages"))
        import verify_results as vr
        rng = np.random.default_rng(3)
        n = 5000
        id1 = rng.integers(0, 20, n)
        id2 = np.where(rng.random(n) < 0.3, -1, rng.integers(0, 20, n))
        out = rng.integers(-1, 20, (n, 2))
        out[:200] = np.stack([id2[:200], id1[:200]], 1)
        ref = calibrate.outcomes(out, id1, id2)
        np.testing.assert_array_equal(vr.full_success(out, id1, id2), ref["full"])
        np.testing.assert_array_equal(vr.misattributed(out, id1, id2), ref["mis"])
        x, y = rng.random(300) < 0.6, rng.random(300) < 0.5
        from scipy.stats import binomtest
        b, c = int((x & ~y).sum()), int((~x & y).sum())
        self.assertAlmostEqual(stats.mcnemar_exact(x, y)["p"], binomtest(b, b + c, 0.5).pvalue, places=12)

    def test_end_to_end_detects_tampering(self):
        sys.path.insert(0, str(SRC / "stages"))
        import verify_results as vr
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            P = {k: str(root / k) for k in ("manifests", "state", "runs", "logs")}
            P["root"] = str(root)
            for k in ("manifests", "state", "runs", "logs", "results/predictions"):
                (root / k).mkdir(parents=True, exist_ok=True)
            cfg = {"paths": P, "seeds": {"primary_judge_seed": 11}}
            n = 400
            q = {}
            for g in range(4):
                id1 = rng.integers(0, 50, n)
                id2 = rng.integers(0, 50, n) if g == 2 else np.full(n, -1)
                np.savez(root / "manifests" / f"queries_FI_G{g}.npz", id1=id1, id2=id2)
                q[g] = (id1, id2)
            e5 = {"misattribution": {"H1_family": {}, "aux_family": {}, "delta_h1": .05 / 12, "delta_aux": .05 / 80},
                  "rates_FI_G2": {}}
            full = {}
            for c in ("J_s11", "I_s11"):
                saved = {}
                fam = {}
                for g in range(4):
                    id1, id2 = q[g]
                    ids = np.stack([id1, id2], 1)
                    ids = np.where(rng.random((n, 2)) < 0.2, rng.integers(0, 50, (n, 2)), ids)
                    sc = rng.random((n, 2))
                    out = calibrate.decide(ids, sc, 0.3)
                    saved.update({f"G{g}_pre_ids": ids, f"G{g}_score": sc, f"G{g}_out": out})
                    oc = calibrate.outcomes(out, id1, id2)
                    k = int(oc["mis"].sum())
                    fam[f"G{g}"] = {"errors": k, "n": n, "cp_upper": stats.cp_upper(k, n, .05 / 12)}
                    if g == 2:
                        full[c] = oc["full"]
                np.savez(root / "results" / "predictions" / f"FI_{c}.npz", tau=np.float64(0.3), **saved)
                e5["misattribution"]["H1_family"][c] = fam
                e5["rates_FI_G2"][c] = {"k": int(full[c].sum()), "n": n}
            e5["H1_raw"] = {"diff": float(full["J_s11"].mean() - full["I_s11"].mean()),
                            "p": stats.mcnemar_exact(full["J_s11"], full["I_s11"])["p"]}
            (root / "results" / "e5_results.json").write_text(json.dumps(e5), encoding="utf-8")
            S = st.State(P["state"], "t", "t")
            S.save()
            orig = vr.config.load
            vr.config.load = lambda: cfg
            try:
                with self.assertRaises(SystemExit):
                    vr.main()
                rep = json.loads((root / "results" / "verification_report.json").read_text(encoding="utf-8"))
                self.assertEqual(rep["status"], "PASS", rep["failed"])
                val = json.loads((root / "results" / "validation_report.json").read_text(encoding="utf-8"))
                self.assertEqual(val["G7_reaggregation"]["status"], "PASS")
                self.assertEqual(val["G6_main"]["status"], "FAIL")
                e5["H1_raw"]["diff"] += 0.01
                (root / "results" / "e5_results.json").write_text(json.dumps(e5), encoding="utf-8")
                with self.assertRaises(SystemExit):
                    vr.main()
                rep = json.loads((root / "results" / "verification_report.json").read_text(encoding="utf-8"))
                self.assertEqual(rep["status"], "FAIL")
                self.assertEqual([x["check"] for x in rep["failed"]], ["H1 diff"])
            finally:
                vr.config.load = orig
                vr.progress.init("-", None)


if __name__ == "__main__":
    unittest.main()
