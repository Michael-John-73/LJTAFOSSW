from __future__ import annotations

import copy
import time

import numpy as np
import torch
from scipy import stats as st

from prc_ss import cands, progress
from prc_ss.calibrate import decide, outcomes
from prc_ss.methods import cid

from . import acceptor, cells
from .common import Run, derived_seed, sha256_array, stage, write_json
from .diagnostics import full_match
from .legacy import GROUPS, Legacy

TAG_DEV = "development_diagnostic"


def _shared(model) -> list:
    return [p for p in model.tok.parameters() if p.requires_grad]


def _flat(gs) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in gs])


def c3_supervision(lg: Legacy, K, device, cfg: dict) -> dict:
    from prc_ss import train as trn
    fb, qb = np.asarray(lg.f("BANK")), lg.q("BANK")
    L, seeds = lg.L, lg.seeds
    data = trn.BankData(fb, qb, K, L, device)
    two = np.flatnonzero((qb["id1"] >= 0) & (qb["id2"] >= 0))

    inc = np.zeros(len(two), bool)
    bs = 8192
    with torch.no_grad():
        for s in range(0, len(two), bs):
            P, y = data.batch(two[s:s + bs])
            inc[s:s + bs] = ((P["idx"] == y["id1"][:, None]).any(1) & (P["idx"] == y["id2"][:, None]).any(1)).cpu().numpy()
    res = {"tag": "saved-weight diagnostic", "note": "computed on the saved final weights; does not reconstruct "
           "the training trajectory; the ratio head never enters the inference set score",
           "tr_two_source_rows": int(len(two)), "tr_both_in_candidates": int(inc.sum()),
           "tr_both_in_candidates_frac": float(inc.mean()) if len(two) else None}
    rows_inc = two[inc]
    LD = lg.loader(device)
    dv_f, dv_q = np.asarray(lg.f("DV_G2")), lg.q("DV_G2")
    ratio = {}
    for s in seeds:
        m = LD.get("J", s)
        errs = {}
        for name, f_, q_, rows in (("TR", fb, qb, rows_inc), ("DV_G2", dv_f, dv_q, None)):
            if rows is None:
                rows = np.flatnonzero((q_["id1"] >= 0) & (q_["id2"] >= 0))
            e, sym = [], []
            with torch.no_grad():
                for b0 in range(0, len(rows), bs):
                    r = rows[b0:b0 + bs]
                    x = torch.from_numpy(f_[r]).float().to(device)
                    P = cands.pack(x, K, L)
                    i1 = torch.from_numpy(q_["id1"][r].astype(np.int64)).to(device)
                    i2 = torch.from_numpy(q_["id2"][r].astype(np.int64)).to(device)
                    ok = (P["idx"] == i1[:, None]).any(1) & (P["idx"] == i2[:, None]).any(1)
                    if not ok.any():
                        continue
                    i = (P["idx"] == i1[:, None]).float().argmax(1)
                    j = (P["idx"] == i2[:, None]).float().argmax(1)
                    _, t = m.set_logits(P)
                    w = m.ratio_pred(t, P, i, j)
                    w_sw = m.ratio_pred(t, P, j, i)
                    w1 = torch.from_numpy(q_["w1"][r].astype(np.float32)).to(device)
                    e.append((w - w1)[ok].double().cpu().numpy())
                    sym.append((w + w_sw - 1)[ok].abs().double().cpu().numpy())
            e = np.concatenate(e) if e else np.zeros(0)
            sym = np.concatenate(sym) if sym else np.zeros(0)
            errs[name] = {"rows_both_in_candidates": int(len(e)),
                          "mae": float(np.abs(e).mean()) if len(e) else None,
                          "rmse": float(np.sqrt((e ** 2).mean())) if len(e) else None,
                          "max_swap_symmetry_error": float(sym.max()) if len(sym) else None}
        ratio[cid("J", s)] = errs
    res["J_ratio_error"] = ratio


    nb, bsz = cfg["dev"]["c3_batches"], cfg["dev"]["c3_batch_size"]
    seed = derived_seed(cfg["seeds"]["dev_half"], "c3_batches")
    rng = np.random.default_rng(seed)
    batches = [rng.choice(len(fb), bsz, replace=False) for _ in range(nb)]
    rw = lg.cfg["judges"]["ratio_loss_weight"]
    grads = {}
    for name in ("J", "J_0"):
        for s in seeds:
            m = LD.get(name, s)
            m.eval()
            sh = _shared(m)
            rec = {"ce_norm": [], "ratio_norm": [], "ratio_scaled_norm": [], "cosine": [], "pair_rows": []}
            for bi in progress.bar(range(nb), desc=f"C3 grads {name}_s{s}", unit="batch"):
                P, y = data.batch(batches[bi])
                logits, t = m.set_logits(P)
                ce = torch.nn.functional.cross_entropy(logits, y["target"]).mean()
                g_ce = _flat(torch.autograd.grad(ce, sh, retain_graph=m.ratio is not None))
                rec["ce_norm"].append(float(g_ce.norm()))
                if m.ratio is None:
                    continue
                is_pair = y["target"] > L
                rec["pair_rows"].append(int(is_pair.sum()))
                i = (P["idx"] == y["id1"][:, None]).float().argmax(1)
                j = (P["idx"] == y["id2"][:, None]).float().argmax(1)
                w = m.ratio_pred(t, P, i, j)
                rl = torch.where(is_pair, (w - y["w1"]) ** 2, torch.zeros_like(w)).mean()
                g_r = _flat([torch.zeros_like(p) if g is None else g
                             for p, g in zip(sh, torch.autograd.grad(rl, sh, allow_unused=True))])
                rec["ratio_norm"].append(float(g_r.norm()))
                rec["ratio_scaled_norm"].append(float(rw * g_r.norm()))
                den = float(g_ce.norm() * g_r.norm())
                rec["cosine"].append(float((g_ce @ g_r) / den) if den > 0 else None)
            summ = {k: ({"mean": float(np.mean([x for x in v if x is not None])),
                         "median": float(np.median([x for x in v if x is not None]))}
                        if any(x is not None for x in v) else None) for k, v in rec.items()}
            grads[cid(name, s)] = {"per_batch": rec, "summary": summ}
    res["shared_layer_gradients"] = {"layers": "tok (shared token encoder)", "batches": nb, "batch_size": bsz,
                                     "batch_seed": seed, "ratio_weight": rw,
                                     "loss_definitions": "CE = mean set cross-entropy; ratio = mean over batch of "
                                                         "pair-target rows' squared ratio error (as in J.loss)",
                                     "per_model": grads}
    return res


def _count_flops(fn) -> int:
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        fn()
    return int(fc.get_total_flops())


def c45_exposure(lg: Legacy, K, device, batch: int, cfg: dict) -> dict:
    from prc_ss import train as trn
    fc = lg.cfg["judges"]["fomaml"]
    T, ns, nq, inner = fc["tasks_per_step"], fc["support"], fc["query"], fc["inner_steps"]
    qb = lg.q("BANK")
    res = {"tag": TAG_DEV, "arms": {"J": "fomaml", "J_plain48": "plain48", "J_plain64": "plain64"},
           "schedules": {}, "training_records": {}}
    for s in lg.seeds:
        sch = lg.schedule(s)
        if sch is None:
            res["schedules"][str(s)] = {"status": "unobserved", "reason": "schedule file missing"}
            continue
        task = qb["grp"][sch[:, :, 0]]
        uniq = np.array([len(np.unique(sch[i])) for i in range(len(sch))])
        tasks, visits = np.unique(task, return_counts=True)
        res["schedules"][str(s)] = {"sha256": sha256_array(sch), "shape": list(sch.shape),
                                    "unique_samples_per_step": {"min": int(uniq.min()), "max": int(uniq.max())},
                                    "task_visits": {"min": int(visits.min()), "max": int(visits.max()),
                                                    "n_tasks": int(len(tasks)), "counts": visits.tolist()},
                                    "distinct_bank_rows_used": int(len(np.unique(sch)))}
        for m in ("J", "J_plain48", "J_plain64"):
            info, health = lg.model_info(m, s), lg.health(m, s)
            res["training_records"][cid(m, s)] = {
                "info": info if info is not None else "unobserved",
                "health_log": ({"records": len(health), "first": health[0], "last": health[-1]}
                               if health else "unobserved")}
    from prc_ss import live as lv
    dflt = lv.defaults(fc, lg.cfg["judges"]["ratio_loss_weight"])
    aw_d, w64 = dflt["fomaml_adapted_weight"], dflt["plain64_query_weight"]
    res["nominal_role_weights_per_step"] = {
        "fomaml": {"support_terms": T * ns, "adapted_query_terms": T * nq, "direct_query_terms": T * nq,
                   "adapted_weight": aw_d, "note": "support enters only through the inner update"},
        "plain48": {"terms": T * (ns + nq), "weights": "all 1"},
        "plain64": {"support_terms": T * ns, "query_terms": T * nq, "query_weight": w64,
                    "nominal_terms": T * ns + w64 * T * nq, "unique_samples": T * (ns + nq)}}
    res["backward_calls_per_step"] = {"fomaml": T * (inner + 1) + 1, "plain48": 1, "plain64": 1}


    s0 = lg.s0
    sch = lg.schedule(s0)
    fb = np.asarray(lg.f("BANK"))
    data = trn.BankData(fb, qb, K, lg.L, device)
    LD = lg.loader(device)
    rw = lg.cfg["judges"]["ratio_loss_weight"]
    cost = {}
    if sch is not None:
        for m, mode in res["arms"].items():
            base = LD.get(m, s0)
            mc = copy.deepcopy(base).train()
            fl = _count_flops(lambda: trn.train(mc, mode, data, sch[:1], fc, rw, log_every=10 ** 9))
            mc = copy.deepcopy(base).train()
            trn.train(mc, mode, data, sch[1:3], fc, rw, log_every=10 ** 9)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n = 20
            trn.train(mc, mode, data, sch[3:3 + n], fc, rw, log_every=10 ** 9)
            torch.cuda.synchronize()
            cost[m] = {"flops_per_step": fl, "wall_ms_per_step": 1000 * (time.perf_counter() - t0) / n}
            del mc, base
            torch.cuda.empty_cache()
        res["measured_cost_per_step"] = {"device": torch.cuda.get_device_name(0), "per_arm": cost,
                                         "note": "measured now on copies of saved weights; not the original "
                                                 "training-time measurement"}
    else:
        res["measured_cost_per_step"] = "unobserved"


    taus = lg.tau()
    f2, q2 = np.asarray(lg.f("DV_G2")), lg.q("DV_G2")
    per = {}
    for s in lg.seeds:
        r = {}
        for m in res["arms"]:
            c = cid(m, s)
            o = LD.predict(m, s, f2, K, batch, desc=f"DV_G2 {c}")
            out = decide(o["ids"], o["score"], taus[c]["tau"])
            r[m] = {"pre_correct": int(full_match(o["ids"], q2["id1"], q2["id2"]).sum()),
                    "final_correct": int(outcomes(out, q2["id1"], q2["id2"])["full"].sum()),
                    "held_any": int(((o["ids"] >= 0) & (out < 0)).any(1).sum())}
        per[str(s)] = {"counts": r, "n": int(len(q2["id1"])),
                       "J_minus_plain48": {k: r["J"][k] - r["J_plain48"][k] for k in r["J"]},
                       "J_minus_plain64": {k: r["J"][k] - r["J_plain64"][k] for k in r["J"]}}
    res["dv_g2_seedwise_old_tau"] = per
    res["rule"] = "no seed is selected or dropped based on these values"
    return res


def a4_dev(lg: Legacy, K, device, batch: int, cfg: dict) -> dict:
    lam, eps = cfg["a4"]["lambda"], cfg["a4"]["eps"]
    out = {"tag": TAG_DEV, "lambda": lam, "eps": eps, "groups": {}}
    for g in GROUPS:
        f, q = np.asarray(lg.f(f"DV_{g}")), lg.q(f"DV_{g}")
        ok, zero, corr = {}, {}, None
        for c in cells.CELLS:
            o = cells.predict(c, f, K, lg.L, device, batch, lam, eps, f"A4 {c} DV_{g}",
                              compare_rls=(c == "A4_soft_joint"))
            ok[c] = full_match(o["ids"], q["id1"], q["id2"])
            zero[c] = int(o["x_zero"].sum())
            if c == "A4_soft_joint":
                corr = o["_rls_correspondence"]
        out["groups"][g] = {"pre_threshold_full_set": cells.contrasts(ok), "x_zero_rows": zero,
                            "soft_joint_vs_R_LS": corr, "n": int(len(f))}
    return out


def mcnemar_power(n: int, q: float, delta: float, alpha: float) -> float:
    lo, hi = st.binom.ppf([1e-12, 1 - 1e-12], n, q).astype(int)
    m = np.arange(max(lo, 1), hi + 1)
    pm = st.binom.pmf(m, n, q)
    k = st.binom.ppf(alpha / 2, m, 0.5).astype(int)
    k = np.where(st.binom.cdf(k, m, 0.5) * 2 <= alpha, k, k - 1)
    pi = (q + delta) / (2 * q)
    pw = np.where(k >= 0, st.binom.cdf(k, m, pi) + st.binom.sf(m - k - 1, m, pi), 0.0)
    return float((pm * pw).sum())


def power(lg: Legacy, K, device, batch: int, cfg: dict) -> dict:
    pc = cfg["power"]
    n, alpha = cfg["splits"]["FI2"], pc["alpha"]
    f, q = np.asarray(lg.f(f"{pc['dev_split']}_{pc['dev_group']}")), lg.q(f"{pc['dev_split']}_{pc['dev_group']}")
    LD, taus = lg.loader(device), lg.tau()
    full = {}

    def ok(m, s):
        c = cid(m, s)
        if c not in full:
            o = LD.predict(m, s, f, K, batch, desc=f"power DV {c}")
            full[c] = outcomes(decide(o["ids"], o["score"], taus[c]["tau"]), q["id1"], q["id2"])["full"]
        return full[c]

    rows = []
    for h, (a, b) in cfg["contrasts"].items():
        for s in lg.seeds:
            x, y = ok(a, s), ok(b, None if b == "R_LS" else s)
            qd = float((x != y).mean())
            for dpp in pc["deltas_pp"]:
                d = dpp / 100
                rows.append({"contrast": h, "seed": s, "q_dev": qd, "delta": d,
                             "power": mcnemar_power(n, qd, d, alpha) if qd >= d and qd > 0 else None,
                             "skipped": not (qd >= d and qd > 0)})
    qs = [r["q_dev"] for r in rows]
    return {"tag": TAG_DEV, "n": n, "alpha": alpha, "dev_rows": int(len(f)),
            "q_source": f"{pc['dev_split']} {pc['dev_group']} with the OLD taus (the new CA2 taus may change q)",
            "q_range": [min(qs), max(qs)] if qs else None, "rows": rows,
            "note": "design sensitivity of the McNemar effect test only; not the probability of full support "
                    "(replication, misattribution and eligibility conditions are not included)"}


def main(a) -> None:
    run = Run(a.project_root, a.run_id, a.protocol)
    with stage(run, "dev-controls", "A5, C3 supervision, C4/C5 exposure, A4 dev, power", requires=("design",)):
        run.protocol()
        run.access("old_TR", "dev-controls", "A5 fit, C3 gradients, C4/C5 exposure")
        run.access("old_DV", "dev-controls", "A5 halves, A4 dev, power scenarios")
        lg = Legacy()
        dev = torch.device("cuda")
        K = lg.K_pm(dev)
        b = lg.judge_batch()
        dd = run.d("dev")
        outs = []
        parts = [("acceptance.json", lambda: acceptor.run(lg, K, dev, b, run.cfg)),
                 ("supervision.json", lambda: c3_supervision(lg, K, dev, run.cfg)),
                 ("exposure.json", lambda: c45_exposure(lg, K, dev, b, run.cfg)),
                 ("a4_dev.json", lambda: a4_dev(lg, K, dev, b, run.cfg)),
                 ("power_scenarios.json", lambda: power(lg, K, dev, b, run.cfg))]
        for name, fn in progress.bar(parts, desc="dev-controls parts", unit="part"):
            p = dd / name
            if p.exists() and getattr(a, "reuse", False):
                outs.append(p)
                continue
            outs.append(write_json(p, fn()))
            progress.checkpoint()
        run.set_status("dev-controls", "COMPLETE", outs)
        progress.log("dev-controls COMPLETE")
