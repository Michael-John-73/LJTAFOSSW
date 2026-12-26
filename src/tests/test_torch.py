from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class TestCands(unittest.TestCase):
    def setUp(self):
        from prc_ss import cands
        self.c = cands
        g = torch.Generator().manual_seed(0)
        self.K = (torch.randint(0, 2, (64, 48), generator=g).float() * 2 - 1)
        self.L = 8

    def test_n_sets(self):
        self.assertEqual(self.c.n_sets(32), 529)

    def test_target_and_members_roundtrip(self):
        L = self.L
        f = 0.6 * self.K[3] + 0.4 * self.K[10] + 0.05 * torch.randn(48)
        f2 = 0.9 * self.K[5] + 0.05 * torch.randn(48)
        f3 = 0.01 * torch.randn(48)
        F = torch.stack([f, f2, f3])
        P = self.c.pack(F, self.K, L)
        id1 = torch.tensor([3, 5, -1])
        id2 = torch.tensor([10, -1, -1])
        t = self.c.target_sets(P["idx"], id1, id2, L)
        m = self.c.set_members(t, P["idx"], L)
        self.assertEqual(sorted(m[0].tolist()), [3, 10])
        self.assertEqual(sorted(m[1].tolist()), [-1, 5])
        self.assertEqual(m[2].tolist(), [-1, -1])
        self.assertEqual(int(t[2]), 0)

    def test_pair_positions_match_triu(self):
        L = self.L
        pi = self.c.pair_index(L)
        idx = torch.arange(L)[None].repeat(pi.shape[1], 1)
        t = self.c.target_sets(idx, pi[0], pi[1], L)
        self.assertTrue(torch.equal(t, 1 + L + torch.arange(pi.shape[1])))
        t2 = self.c.target_sets(idx, pi[1], pi[0], L)
        self.assertTrue(torch.equal(t, t2))

    def test_nnls_matches_scipy(self):
        from scipy.optimize import nnls
        g = torch.Generator().manual_seed(1)
        for _ in range(50):
            ki, kj = self.K[torch.randint(0, 64, (2,), generator=g)]
            f = torch.randn(48, generator=g) + 0.5 * ki - 0.3 * kj
            fn2 = (f * f).sum()
            a, b, r = self.c.nnls2((f * ki).sum(), (f * kj).sum(), (ki * kj).sum(), fn2)
            A = torch.stack([ki, kj], 1).double().numpy()
            x, rn = nnls(A, f.double().numpy())
            if torch.equal(ki, kj):
                continue
            self.assertAlmostEqual(float(r), rn ** 2 / float(fn2), places=4)


@unittest.skipIf(torch is None, "torch not installed")
class TestJudges(unittest.TestCase):
    def setUp(self):
        from prc_ss import config
        self.jcfg = config.load()["judges"]

    def test_capacity_matched(self):
        from prc_ss import judges
        cw = judges.capacity_widths(self.jcfg)
        for k in ("I_cap", "J_sep"):
            self.assertIsNotNone(cw[k]["width"], k)
            self.assertTrue(cw[k]["eligible"], cw[k])
        self.assertLessEqual(abs(cw["I_cap"]["params"] - cw["N_J"]) / cw["N_J"], self.jcfg["capacity_tolerance"])
        self.assertLessEqual(abs(cw["J_sep"]["params"] - cw["N_J0"]) / cw["N_J0"], self.jcfg["capacity_tolerance"])

    def test_same_seed_shared_init_J_J0(self):
        from prc_ss import judges
        torch.manual_seed(11)
        a = judges.build("J", self.jcfg)
        torch.manual_seed(11)
        b = judges.build("J_0", self.jcfg)
        sa, sb = a.state_dict(), b.state_dict()
        shared = [k for k in sb if k in sa]
        self.assertTrue(shared)
        for k in shared:
            self.assertTrue(torch.equal(sa[k], sb[k]), k)

    def test_propose_shapes_all_methods(self):
        from prc_ss import cands, judges
        cw = judges.capacity_widths(self.jcfg)
        widths = {"I_cap": cw["I_cap"]["width"], "J_sep": cw["J_sep"]["width"]}
        K = torch.randint(0, 2, (100, 48)).float() * 2 - 1
        f = torch.randn(6, 48)
        P = cands.pack(f, K, 32)
        for name in judges.LEARNED:
            o = judges.build(name, self.jcfg, widths).eval().propose(P)
            self.assertEqual(tuple(o["ids"].shape), (6, 2), name)
            self.assertEqual(tuple(o["score"].shape), (6, 2), name)
            if name in judges.SET_JUDGES:
                self.assertTrue(torch.equal(o["score"][:, 0], o["score"][:, 1]))
                for k in ("s", "g", "h", "k"):
                    self.assertIn(k, o)
        r = judges.rule_corr(f, K)
        self.assertTrue(((r["score"] >= 0) & (r["score"] <= 48)).all())
        ls = judges.rule_ls(P, 0.05)
        self.assertTrue((ls["score"] >= 0).all())

    def test_rule_corr_exact_key(self):
        from prc_ss import judges
        K = torch.randint(0, 2, (100, 48)).float() * 2 - 1
        r = judges.rule_corr(K[[7]] * 0.9, K)
        self.assertEqual(int(r["ids"][0, 0]), 7)
        self.assertEqual(int(r["score"][0, 0]), 48)


@unittest.skipIf(torch is None, "torch not installed")
@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
class TestTraining(unittest.TestCase):
    def _bank(self, n_tasks=4, per=40, M=60):
        rng = np.random.default_rng(0)
        K = torch.from_numpy(rng.integers(0, 2, (M, 48)).astype(np.float32) * 2 - 1)
        n = n_tasks * per
        id1 = rng.integers(0, M, n)
        id2 = np.where(rng.random(n) < 0.5, (id1 + 1 + rng.integers(0, M - 1, n)) % M, -1)
        a = rng.uniform(0.2, 0.8, n)
        Kn = K.numpy()
        f = np.where(id2[:, None] >= 0, a[:, None] * Kn[id1] + (1 - a[:, None]) * Kn[np.maximum(id2, 0)],
                     Kn[id1]) + 0.2 * rng.normal(size=(n, 48))
        q = {"id1": id1, "id2": id2, "w1": np.where(id2 >= 0, a, 1.0)}
        task_of = np.repeat(np.arange(n_tasks), per)
        lat_a = np.arange(n)
        lat_b = np.where(id2 >= 0, n + np.arange(n), -1)
        return K, f.astype(np.float32), q, task_of, lat_a, lat_b

    def test_schedule_disjoint(self):
        from prc_ss import train
        K, f, q, task_of, la, lb = self._bank()
        s = train.make_schedule(task_of, la, lb, q["id1"], q["id2"], 5, 4, 8, 4, 11)
        self.assertEqual(s.shape, (5, 4, 12))
        for st_ in s:
            for row in st_:
                self.assertEqual(len(set(row.tolist())), 12)
                self.assertEqual(len(set(task_of[row].tolist())), 1)
        s2 = train.make_schedule(task_of, la, lb, q["id1"], q["id2"], 5, 4, 8, 4, 11)
        self.assertTrue(np.array_equal(s, s2))

    def test_modes_run_and_learn(self):
        from prc_ss import config, judges, train
        jcfg = config.load()["judges"]
        fc = dict(jcfg["fomaml"])
        K, f, q, task_of, la, lb = self._bank()
        data = train.BankData(f, q, K, 32, torch.device("cuda"))
        sched = train.make_schedule(task_of, la, lb, q["id1"], q["id2"], 30, 4, 8, 4, 11)
        for name, mode in (("J", "fomaml"), ("I", "fomaml"), ("J_plain48", "plain48"), ("J_plain64", "plain64")):
            torch.manual_seed(11)
            m = judges.build(name, jcfg).cuda()
            P, y = data.batch(sched[0].reshape(-1))
            kw = {} if m.kind == "I" else {"ratio_w": 0.1}
            l0 = float(m.loss(P, y, **kw).mean().detach())
            r = train.train(m, mode, data, sched, fc, 0.1)
            l1 = float(m.loss(P, y, **kw).mean().detach())
            self.assertEqual(r["unique_samples_per_step"], 48)
            self.assertEqual(r["grad_sample_evals_per_step"], 48 if mode == "plain48" else 64)
            self.assertLess(l1, l0, name)

    def test_live_overrides_apply_and_log(self):
        import json
        import tempfile
        from prc_ss import config, judges, live, train
        jcfg = config.load()["judges"]
        fc = dict(jcfg["fomaml"])
        K, f, q, task_of, la, lb = self._bank()
        data = train.BankData(f, q, K, 32, torch.device("cuda"))
        sched = train.make_schedule(task_of, la, lb, q["id1"], q["id2"], 3, 4, 8, 4, 11)
        with tempfile.TemporaryDirectory() as d:

            torch.manual_seed(11)
            m0 = judges.build("J", jcfg).cuda()
            initial = {n: p.detach().clone() for n, p in m0.named_parameters()}
            r0 = train.train(m0, "fomaml", data, sched, fc, 0.1)
            torch.manual_seed(11)
            m1 = judges.build("J", jcfg).cuda()
            for n, p in m1.named_parameters():
                self.assertTrue(torch.equal(initial[n], p), f"initial parameter differs: {n}")
            r1 = train.train(m1, "fomaml", data, sched, fc, 0.1, live=live.Live(d))
            self.assertEqual(r1["live_changes"], [])
            self.assertEqual(r1["settings_final"], r0["settings_final"])
            for (n0, a), (n1, b) in zip(m0.named_parameters(), m1.named_parameters()):
                self.assertEqual(n0, n1)
                self.assertTrue(
                    torch.allclose(a, b, rtol=0.0, atol=1e-6),
                    f"{n0}: finite=({torch.isfinite(a).all().item()}, {torch.isfinite(b).all().item()}), "
                    f"max_abs_diff={(a - b).abs().nan_to_num().max().item()}",
                )
            (Path(d) / live.FILE).write_text(json.dumps({"values": {"outer_lr": 0.01, "ratio_loss_weight": 0.5}}),
                                             encoding="utf-8")
            r = train.train(judges.build("J", jcfg).cuda(), "fomaml", data, sched, fc, 0.1, live=live.Live(d))
            self.assertEqual(r["live_changes"][0]["step"], 0)
            self.assertEqual(r["settings_final"]["outer_lr"], 0.01)
            self.assertEqual(r["settings_final"]["ratio_loss_weight"], 0.5)
            r = train.train(judges.build("I", jcfg).cuda(), "fomaml", data, sched, fc, 0.0, live=live.Live(d))
            self.assertEqual(r["settings_final"]["ratio_loss_weight"], 0.0)
            self.assertEqual(r["settings_final"]["outer_lr"], 0.01)
        with self.assertRaises(ValueError):
            live.validate({"ratio_loss": "huber"})


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
class TestCudaMetrics(unittest.TestCase):
    def test_e0_chunked_quality_matches_full_batch(self):
        from prc_ss import metrics

        sys.path.insert(0, str(SRC / "stages"))
        from e0_env_repro import _image_quality

        a = torch.randint(0, 256, (9, 24, 24, 3), dtype=torch.uint8, device="cuda")
        b = torch.randint(0, 256, a.shape, dtype=torch.uint8, device="cuda")

        def distance(x, y):
            return (x - y).square().mean(dim=(1, 2, 3), keepdim=True)

        actual = _image_quality(a, b, distance, 4)
        expected = (metrics.psnr(a, b), metrics.ssim(a, b),
                    distance(a.permute(0, 3, 1, 2).float() / 127.5 - 1,
                             b.permute(0, 3, 1, 2).float() / 127.5 - 1).flatten())
        for x, y in zip(actual, expected):
            self.assertEqual(tuple(x.shape), (9,))
            torch.testing.assert_close(x, y, rtol=0, atol=1e-12)

    def test_ssim_matches_reference(self):
        from skimage.metrics import structural_similarity
        from prc_ss import metrics

        rng = np.random.default_rng(42)
        a = rng.integers(0, 256, (1, 24, 24, 3), dtype=np.uint8)
        b = rng.integers(0, 256, (1, 24, 24, 3), dtype=np.uint8)
        expected = structural_similarity(a[0], b[0], channel_axis=2, data_range=255)
        actual = metrics.ssim(torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda())
        self.assertAlmostEqual(float(actual[0]), expected, places=5)


@unittest.skipIf(torch is None, "torch not installed")
class TestOfficialProgress(unittest.TestCase):
    def test_batch_display_keeps_official_output_in_log(self):
        import io
        import time
        from unittest.mock import patch

        from prc_ss import progress, ss_official

        terminal, log = io.StringIO(), io.StringIO()
        output = progress._Tee(terminal, log)

        def official(loader):
            self.assertEqual(len(loader), 2)
            seen = []
            for value in loader:
                seen.append(value)
                print(f"official metric {value}")
                time.sleep(1.05)
            return seen

        with patch("sys.stdout", output), patch("tqdm.std._screen_shape_wrapper", return_value=lambda _: (80, 24)):
            result = ss_official._run_with_progress([3, 5], "SS 검증", official)

        self.assertEqual(result, [3, 5])
        updates = [s for s in terminal.getvalue().split("\r") if "1/2" in s]
        self.assertTrue(updates)
        self.assertRegex(updates[-1], r"경과 .* 남음 .* 현재 \d{2}:\d{2}:\d{2} 종료 \d{2}-\d{2} \d{2}:\d{2}")
        self.assertNotIn("official metric", terminal.getvalue())
        self.assertIn("official metric 3", log.getvalue())
        self.assertIn("official metric 5", log.getvalue())

    def test_cached_loader_yields_identical_batches(self):
        from torch.utils.data import DataLoader

        from prc_ss import ss_official

        class Slow(torch.utils.data.Dataset):
            def __len__(self):
                return 10

            def __getitem__(self, i):
                return torch.full((2,), float(i))

        orig = DataLoader(Slow(), batch_size=3, shuffle=True, num_workers=0, pin_memory=False)
        cached = ss_official._cached_loader(orig)
        for _ in range(2):
            torch.manual_seed(7)
            a = [b.clone() for b in orig]
            torch.manual_seed(7)
            b = [b.clone() for b in cached]
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assertTrue(torch.equal(x, y))


@unittest.skipIf(torch is None, "torch not installed")
class TestRunSetChunks(unittest.TestCase):
    def test_single_loader_marks_every_chunk_and_resumes(self):
        import tempfile
        from unittest.mock import patch

        from prc_ss import extract

        class FakeQ(torch.utils.data.Dataset):
            def __init__(self, q, jobs, root, m, rows):
                self.rows = rows

            def __len__(self):
                return len(self.rows)

            def __getitem__(self, i):
                r = int(self.rows[i])
                return torch.full((48,), float(r)), r

        with tempfile.TemporaryDirectory() as d:
            cfg = {"paths": {"features": d, "images": d}, "keys": {"registered": 1}}
            q = {"t": np.zeros(23)}
            out = extract.feature_path(d, "BANK")
            out.parent.mkdir(parents=True)
            np.save(out.with_suffix(".done.npy"), np.array([False, True, False]))
            with patch.object(extract, "QueryDS", FakeQ):
                p = extract.run_set("BANK", q, None, cfg, lambda x: x, batch=3, workers=0, chunk=10)
            f = np.load(p)
            done = np.load(out.with_suffix(".done.npy"))
        self.assertTrue(done.all())
        self.assertTrue(np.array_equal(f[:10, 0], np.arange(10)))
        self.assertTrue(np.all(f[10:20] == 0))
        self.assertTrue(np.array_equal(f[20:, 0], np.arange(20, 23)))

if __name__ == "__main__":
    unittest.main()
