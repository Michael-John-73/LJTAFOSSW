from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from prc_ss import cands, judges, progress
from prc_ss import live as lv
from prc_ss import train as trn
from prc_ss.calibrate import decide, outcomes, select_tau, wrong_scores

from .common import Blocked, Run, derived_seed, rate, sha256_array, stage, u01, write_json
from .diagnostics import decomposition, full_match, group_metrics
from .legacy import GROUPS, Legacy

TAG = "development_alternative"
FLOPS_EVERY, FLOPS_OFFSET = 500, 50


class RatioResidualJudge(nn.Module):
    kind = "J"

    def __init__(self, K: torch.Tensor, width: int = 128, out: int = 64, pair_hidden: int = 128,
                 g_hidden: int = 32, L: int = 32, eps: float = 1e-12):
        super().__init__()
        self.L, self.eps = L, eps
        self.tok = judges.mlp(judges.TOK_IN, width, out)
        self.q = nn.Linear(out, 1)
        self.empty = judges.mlp(2 * out + 1, pair_hidden, 1)
        self.pair = judges.mlp(2 * out + 5, pair_hidden, 1)
        self.g = nn.Sequential(nn.Linear(2 * out + 2, g_hidden), nn.GELU(), nn.Linear(g_hidden, 1))
        self.register_buffer("K", K.float(), persistent=False)

    def _anti(self, ti, tj, ci, cj) -> torch.Tensor:
        x = torch.cat([ti, tj, ci[..., None], cj[..., None]], -1)
        y = torch.cat([tj, ti, cj[..., None], ci[..., None]], -1)
        return torch.sigmoid((self.g(x) - self.g(y)).squeeze(-1))

    def pair_residual(self, a, ci, cj, P: dict) -> torch.Tensor:
        nb = cands.NBITS
        Kc = self.K[P["idx"]]
        pi = P["pi"]
        d = torch.einsum("bld,bmd->blm", Kc, Kc)[:, pi[0], pi[1]]
        fn2 = P["fn2"][:, None]
        b = 1 - a
        r = fn2 - 2 * nb * (a * ci + b * cj) + nb * (a * a + b * b) + 2 * a * b * d
        return torch.clamp(r, min=0) / fn2.clamp_min(self.eps)

    def set_logits(self, P: dict) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.tok(P["tok_in"])
        fnorm = (P["fn2"].sqrt() / math.sqrt(48))[:, None]
        z0 = self.empty(torch.cat([t.mean(1), t.amax(1), fnorm], -1))
        q = self.q(t).squeeze(-1)
        pi = P["pi"]
        ti, tj = t[:, pi[0]], t[:, pi[1]]
        ci, cj = P["c"][:, pi[0]], P["c"][:, pi[1]]
        a = self._anti(ti, tj, ci, cj)
        e = self.pair_residual(a, ci, cj, P)
        pa, pb = P["pair_a"], P["pair_b"]
        pin = torch.cat([ti + tj, ti * tj, torch.maximum(pa, pb)[..., None], torch.minimum(pa, pb)[..., None],
                         P["pair_r"][..., None], P["pair_kk"][..., None], e[..., None]], -1)
        u = self.pair(pin).squeeze(-1)
        return torch.cat([z0, q, u], 1), t

    def ratio_pred(self, t: torch.Tensor, P: dict, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        ar = torch.arange(t.shape[0], device=t.device)
        c = P["c"]
        return self._anti(t[ar, i], t[ar, j], c[ar, i], c[ar, j])

    def loss(self, P: dict, y: dict, ratio_w: float = 0.1, ratio_kind: str = "mse") -> torch.Tensor:
        logits, t = self.set_logits(P)
        ce = F.cross_entropy(logits, y["target"], reduction="none")
        is_pair = y["target"] > self.L
        if ratio_w == 0 or not bool(is_pair.any()):
            return ce
        idx = P["idx"]
        i = (idx == y["id1"][:, None]).float().argmax(1)
        j = (idx == y["id2"][:, None]).float().argmax(1)
        a = self.ratio_pred(t, P, i, j)
        err = (a - y["w1"]) ** 2 if ratio_kind == "mse" else (a - y["w1"]).abs()
        return ce + ratio_w * torch.where(is_pair, err, torch.zeros_like(err))

    @torch.no_grad()
    def propose(self, P: dict) -> dict:
        logits, _ = self.set_logits(P)
        return judges._set_decision(logits, P, self.L)


def build_c3r(K, jc: dict, g_hidden: int) -> RatioResidualJudge:
    return RatioResidualJudge(K, width=jc["token_hidden"], out=jc["token_out"], pair_hidden=jc["pair_hidden"],
                              g_hidden=g_hidden, L=jc["candidates_L"])


def state_sha(m: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _norm(gs) -> float:
    return float(torch.sqrt(sum((g.double() ** 2).sum() for g in gs)))


def _mean(x: list) -> float | None:
    return float(np.mean(x)) if x else None


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _estimate(lg: Legacy, items: list[tuple[str, int]]) -> float | None:
    tot = 0.0
    for m, s in items:
        info = lg.model_info(m, s)
        if not info or "train_seconds" not in info:
            return None
        tot += float(info["train_seconds"])
    return tot


def _plan(d, name: str, plan: dict, confirm: bool) -> bool:
    est = plan["estimate_seconds"]
    plan["estimate_hours"] = None if est is None else round(est / 3600, 2)
    plan["over_6h_needs_user_approval"] = None if est is None else est > 6 * 3600
    write_json(d / "plan.json", plan)
    msg = "NA" if est is None else f"{est / 3600:.2f} h"
    progress.log(f"{name}: {plan['models']} models, estimated training time {msg} (old E3 training seconds)")
    if not confirm:
        progress.log(f"{name}: plan only (no training). Re-run with --confirm after user approval.")
        return False
    return True


def _live_apply(live, cur, base, ratio_on, opt, step, changes, health_path):
    if live is None:
        return cur
    vals = live.poll()
    if vals is None:
        return cur
    tgt = {**base, **{k: v for k, v in vals.items() if ratio_on or k not in lv.RATIO_KEYS}}
    diff = {k: [cur[k], v] for k, v in tgt.items() if cur[k] != v}
    if not diff:
        return cur
    for g in opt.param_groups:
        g["lr"] = tgt["outer_lr"]
    rec = {"step": step, "live_change": diff}
    changes.append(rec)
    progress.log(f"live change at step {step}: {diff}")
    with open(health_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return tgt


def _step(model, mode, data, sched, fc, cur, kw, ns, nq, T, sup_w, log_now):
    theta = {n: p for n, p in model.named_parameters() if p.requires_grad}
    role = None
    if mode == "fomaml":
        g_fo = {n: torch.zeros_like(p) for n, p in theta.items()}
        ls_v, gs_n, lq_v = [], [], []
        for k in range(T):
            Ps, ys = data.batch(sched[k, :ns])
            adapted = theta
            for _ in range(fc["inner_steps"]):
                ls = trn._call_loss(model, adapted, Ps, ys, kw).mean()
                gs = trn._grad(ls, list(adapted.values()))
                if log_now:
                    ls_v.append(float(ls.detach()))
                    gs_n.append(_norm(gs))
                adapted = {n: (p - cur["inner_lr"] * g).detach().requires_grad_(True)
                           for (n, p), g in zip(adapted.items(), gs)}
            Pq, yq = data.batch(sched[k, ns:ns + nq])
            lq = trn._call_loss(model, adapted, Pq, yq, kw).mean()
            gq = trn._grad(lq, list(adapted.values()))
            for n, g in zip(adapted, gq):
                g_fo[n] += g / T
            if log_now:
                lq_v.append(float(lq.detach()))
        Pq, yq = data.batch(sched[:, ns:ns + nq])
        ld = trn._call_loss(model, theta, Pq, yq, kw).mean()
        gd = trn._grad(ld, list(theta.values()))
        aw = cur["fomaml_adapted_weight"]
        for (n, p), g in zip(theta.items(), gd):
            p.grad = aw * g_fo[n] + (1 - aw) * g
        loss_val = float(ld.detach())
        if log_now:
            role = {"support_loss": _mean(ls_v), "support_inner_grad_norm": _mean(gs_n),
                    "support_inner_update_norm": None if not gs_n else cur["inner_lr"] * _mean(gs_n),
                    "adapted_query_loss": _mean(lq_v), "direct_query_loss": loss_val,
                    "adapted_query_component_norm": aw * _norm(list(g_fo.values())),
                    "direct_query_component_norm": (1 - aw) * _norm(gd),
                    "total_grad_norm": _norm([p.grad for p in theta.values()])}
    else:
        P, y = data.batch(sched.reshape(-1))
        per = trn._call_loss(model, theta, P, y, kw)
        if mode == "plain48":
            w = torch.ones_like(per)
            loss = per.mean()
        else:
            w = torch.ones(T, ns + nq, device=per.device)
            w[:, ns:] = cur["plain64_query_weight"]
            w = w.reshape(-1)
            loss = (per * w).sum() / w.sum()
        ps = list(theta.values())
        g_s = None
        if log_now:
            gs = torch.autograd.grad((per * w * sup_w).sum() / w.sum(), ps, retain_graph=True, allow_unused=True)
            g_s = [torch.zeros_like(p) if g is None else g for p, g in zip(ps, gs)]
        loss.backward()
        for p in ps:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        loss_val = float(loss.detach())
        if log_now:
            sup = sup_w.bool()
            role = {"support_loss": float(per[sup].mean().detach()), "query_loss": float(per[~sup].mean().detach()),
                    "support_component_norm": _norm(g_s),
                    "query_component_norm": _norm([p.grad - g for p, g in zip(ps, g_s)]),
                    "total_grad_norm": _norm([p.grad for p in ps])}
    return loss_val, role


def train_logged(model, mode: str, data, schedule: np.ndarray, fc: dict, ratio_w: float, live, health_path,
                 desc: str, log_every: int = 100) -> dict:
    from torch.utils.flop_counter import FlopCounterMode
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=fc["outer_lr"])
    ns, nq = fc["support"], fc["query"]
    T = schedule.shape[1]
    base = lv.defaults(fc, ratio_w)
    cur = dict(base)
    ratio_on = ratio_w > 0
    sup_w = torch.tensor(([1.0] * ns + [0.0] * nq) * T, device=data.dev)
    changes, hist, roles, flops, step_ms = [], [], [], {}, []
    busy = 0.0
    n = int(schedule.shape[0])
    health_path.unlink(missing_ok=True)
    model.train()
    for step in progress.bar(range(n), desc=desc, unit="step"):
        cur = _live_apply(live, cur, base, ratio_on, opt, step, changes, health_path)
        kw = trn._kw(model, cur)
        log_now = step % log_every == 0 or step == n - 1
        measure = step % FLOPS_EVERY == FLOPS_OFFSET and not log_now
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with (FlopCounterMode(display=False) if measure else contextlib.nullcontext()) as fcm:
            loss_val, role = _step(model, mode, data, schedule[step], fc, cur, kw, ns, nq, T, sup_w, log_now)
        if not np.isfinite(loss_val):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.step()
        dt = time.perf_counter() - t0
        busy += dt
        if measure:
            flops[str(step)] = int(fcm.get_total_flops())
        elif not log_now:
            step_ms.append(1000 * dt)
        if log_now:
            rec = {"step": step, "loss": loss_val, "busy_sec": round(busy, 1), "role": role}
            hist.append({"step": step, "loss": loss_val})
            roles.append(rec)
            with open(health_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
    model.eval()
    fl = list(flops.values())
    return {"mode": mode, "steps": n, "unique_samples_per_step": int(T * (ns + nq)),
            "grad_sample_evals_per_step": {"fomaml": T * ns + 2 * T * nq, "plain48": T * (ns + nq),
                                           "plain64": T * (ns + nq)}[mode],
            "backward_calls_per_step": {"fomaml": T * (fc["inner_steps"] + 1) + 1, "plain48": 1, "plain64": 1}[mode],
            "train_seconds": busy, "wall_ms_per_step_median": float(np.median(step_ms)) if step_ms else None,
            "wall_steps_timed": len(step_ms), "flops_measured": flops,
            "flops_per_step_mean": float(np.mean(fl)) if fl else None,
            "flops_total_estimate": float(np.mean(fl)) * n if fl else None,
            "final_loss": hist[-1]["loss"], "role_log": roles,
            "settings_default": base, "settings_final": cur, "live_changes": changes}


def load_dv(run: Run, lg: Legacy, stage_name: str) -> tuple[dict, dict]:
    run.access("old_DV", stage_name, "development evaluation (DV halves)")
    seed_half = run.cfg["seeds"]["dev_half"]
    dv, halves = {}, {}
    for g in GROUPS:
        f, q = np.asarray(lg.f(f"DV_{g}")), lg.q(f"DV_{g}")
        dv[g] = (f, q)
        halves[g] = np.array([u01(seed_half, "dv_half", int(p)) < 0.5 for p in q["pair"]])
    return dv, halves


def dev_eval(model, dv: dict, halves: dict, K, L: int, device, batch: int, max_err: int, tag: str) -> tuple[dict, dict]:
    pred = {g: trn.predict(model, f, K, L, device, batch, desc=f"{tag} DV_{g}") for g, (f, q) in dv.items()}
    cal = {}
    for g, (f, q) in dv.items():
        h = halves[g]
        cal[g] = wrong_scores(pred[g]["ids"][h], pred[g]["score"][h], q["id1"][h], q["id2"][h])
    sel = select_tau(cal, max_err=max_err)
    res = {"tau": sel["tau"], "per_group_tau": sel["per_group_tau"], "calib_errors": sel["calib_errors"],
           "groups": {}}
    rows = {}
    for g, (f, q) in dv.items():
        r = ~halves[g]
        ids, sc, cand = pred[g]["ids"][r], pred[g]["score"][r], pred[g]["cand"][r]
        i1, i2 = q["id1"][r], q["id2"][r]
        out = decide(ids, sc, sel["tau"])
        full = outcomes(out, i1, i2)["full"]
        pre = full_match(ids, i1, i2)
        inc = ((i1 < 0) | (cand == i1[:, None]).any(1)) & ((i2 < 0) | (cand == i2[:, None]).any(1))
        n = int(len(i1))
        res["groups"][g] = {**group_metrics(ids, out, i1, i2),
                            "candidate_inclusion": rate(int(inc.sum()), n),
                            "pre_correct": int(pre.sum()), "pre_correct_rate": rate(int(pre.sum()), n),
                            "pre_correct_given_inclusion": rate(int((pre & inc).sum()), int(inc.sum())),
                            "final_correct": int(full.sum()), "full_recovery_rate": rate(int(full.sum()), n)}
        rows[g] = {"pre": pre, "full": full}
    return res, rows


def paired(rows_x: dict, rows_y: dict) -> dict:
    out = {}
    for g in rows_x:
        x, y = rows_x[g], rows_y[g]
        dec = decomposition(int(x["pre"].sum()), int(x["full"].sum()), int(y["pre"].sum()), int(y["full"].sum()))
        dec["final_x_only"] = int((x["full"] & ~y["full"]).sum())
        dec["final_y_only"] = int((~x["full"] & y["full"]).sum())
        out[g] = dec
    return out


@torch.no_grad()
def ratio_symmetry(model, f, q, K, L: int, device, batch: int) -> dict:
    rows = np.flatnonzero((q["id1"] >= 0) & (q["id2"] >= 0))
    e, sym = [], []
    for b0 in range(0, len(rows), batch):
        r = rows[b0:b0 + batch]
        P = cands.pack(torch.from_numpy(np.asarray(f[r])).float().to(device), K, L)
        i1 = torch.from_numpy(q["id1"][r].astype(np.int64)).to(device)
        i2 = torch.from_numpy(q["id2"][r].astype(np.int64)).to(device)
        ok = (P["idx"] == i1[:, None]).any(1) & (P["idx"] == i2[:, None]).any(1)
        if not ok.any():
            continue
        i = (P["idx"] == i1[:, None]).float().argmax(1)
        j = (P["idx"] == i2[:, None]).float().argmax(1)
        _, t = model.set_logits(P)
        a, a_sw = model.ratio_pred(t, P, i, j), model.ratio_pred(t, P, j, i)
        w1 = torch.from_numpy(q["w1"][r].astype(np.float32)).to(device)
        e.append((a - w1)[ok].double().cpu().numpy())
        sym.append((a + a_sw - 1)[ok].abs().double().cpu().numpy())
        progress.checkpoint()
    e = np.concatenate(e) if e else np.zeros(0)
    sym = np.concatenate(sym) if sym else np.zeros(0)
    return {"rows_both_in_candidates": int(len(e)), "ratio_mae": float(np.abs(e).mean()) if len(e) else None,
            "ratio_rmse": float(np.sqrt((e ** 2).mean())) if len(e) else None,
            "swap_symmetry_error_max": float(sym.max()) if len(sym) else None,
            "swap_symmetry_error_mean": float(sym.mean()) if len(sym) else None}


def _c3r_label(dec: dict) -> str:
    p, f = dec["proposal_diff"], dec["final_diff"]
    if p > 0 and f > 0:
        return "proposal_and_final_improved"
    if p > 0:
        return "proposal_improved_without_final_improvement"
    if f > 0:
        return "final_improved_without_proposal_improvement"
    return "no_improvement"


def _common(run: Run, lg: Legacy):
    dev = torch.device("cuda")
    K = lg.K_pm(dev)
    jc = lg.cfg["judges"]
    return dev, K, jc, jc["fomaml"], lg.judge_batch(), run.cfg["a5"]["allowed_errors_dev"]


def _bank(run: Run, lg: Legacy, stage_name: str, K, device):
    run.access("old_TR", stage_name, "development training (BANK)")
    qb = lg.q("BANK")
    return qb, trn.BankData(np.asarray(lg.f("BANK")), qb, K, lg.L, device)


def c3r_main(a) -> None:
    run = Run(a.project_root, a.run_id, a.protocol)
    acfg = run.cfg["alt"]["C3R"]
    with stage(run, "alt-c3r", "C3-R ratio-residual judge (development)", requires=("design",)):
        run.protocol()
        lg = Legacy()
        d = run.d("alt/C3R")
        arms = {"aux": float(acfg["ratio_loss_weight"]), "control": 0.0}
        seeds = list(run.cfg["seeds"]["model_seeds"])
        runs = [(s, arm) for s in seeds for arm in arms]
        plan = {"study_id": acfg["study_id"], "tag": TAG, "arms": arms, "g_hidden": acfg["g_hidden"], "seeds": seeds,
                "models": len(runs), "schedule": "old per-seed schedule (models_judges/schedule_s{seed}.npy)",
                "mode": "fomaml", "estimate_seconds": _estimate(lg, [("J", s) for s, _ in runs]),
                "estimate_basis": "old J training seconds per seed; g/residual overhead not included"}
        if not _plan(d, "alt-c3r", plan, a.confirm):
            return
        dev, K, jc, fc, batch, max_err = _common(run, lg)
        pbatch = max(256, batch // 4)
        qb, data = _bank(run, lg, "alt-c3r", K, dev)
        dv, halves = load_dv(run, lg, "alt-c3r")
        live = lv.Live(run.d("state"))
        info, evals, rows, sym, outs = {}, {}, {}, {}, []
        for seed, arm in progress.bar(runs, desc="C3-R 2 arms x 3 seeds", unit="model"):
            sch = lg.schedule(seed)
            if sch is None:
                raise Blocked(f"old schedule_s{seed}.npy missing")
            mid = f"C3R_{arm}_s{seed}"
            mp, ip = d / f"{mid}.pt", d / f"{mid}.json"
            _seed_all(seed)
            model = build_c3r(K, jc, acfg["g_hidden"]).to(dev)
            init = state_sha(model)
            if mp.exists() and ip.exists():
                model.load_state_dict(torch.load(mp, map_location=dev))
                rec = json.loads(ip.read_text(encoding="utf-8"))
            else:
                rec = train_logged(model, "fomaml", data, sch, fc, arms[arm], live, d / f"{mid}.health.jsonl",
                                   desc=f"train {mid}")
                rec.update(study_id=acfg["study_id"], arm=arm, seed=seed, ratio_loss_weight=arms[arm],
                           params=judges.n_params(model), init_sha=init, schedule_sha=sha256_array(sch))
                torch.save(model.state_dict(), mp)
                write_json(ip, rec)
            if rec["init_sha"] != init:
                raise Blocked(f"{mid}: saved init_sha differs from the rebuilt initial parameters")
            info[mid] = {k: v for k, v in rec.items() if k != "role_log"}
            model.eval()
            evals[mid], rows[mid] = dev_eval(model, dv, halves, K, lg.L, dev, pbatch, max_err, mid)
            sym[mid] = ratio_symmetry(model, *dv["G2"], K, lg.L, dev, pbatch)
            outs += [mp, ip]
            del model
            torch.cuda.empty_cache()
        same_init = {s: info[f"C3R_aux_s{s}"]["init_sha"] == info[f"C3R_control_s{s}"]["init_sha"] for s in seeds}
        if not all(same_init.values()):
            raise Blocked(f"C3-R arms do not share initial parameters: {same_init}")
        per_seed = {}
        for s in seeds:
            dec = paired(rows[f"C3R_aux_s{s}"], rows[f"C3R_control_s{s}"])
            per_seed[str(s)] = {"aux_minus_control": dec, "G2_label": _c3r_label(dec["G2"])}
        summ = {"study_id": acfg["study_id"], "tag": TAG, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "design": {"a_ij": "sigmoid(g(i,j) - g(j,i)), g = Linear(2*out+2 -> g_hidden) GELU Linear(-> 1) on "
                                   "[t_i, t_j, c_i, c_j]",
                           "e_ij": "||f - a k_i - (1-a) k_j||^2 / max(||f||^2, 1e-12), extra pair-MLP input",
                           "aux_loss": f"{arms['aux']} x ratio MSE on TR rows with both true ids in the candidates; "
                                       "alpha assigned in true-id order; control weight 0, identical construction",
                           "inference": "no alpha or true ids are supplied"},
                "dev_split": {"rule": "u01(dev_half, 'dv_half', pair) < 0.5 -> tau half, else report half",
                              "allowed_errors": max_err},
                "same_initial_parameters": same_init, "training": info, "evaluation": evals,
                "ratio_and_swap_symmetry_DV_G2": sym, "per_seed": per_seed,
                "rules": ["no seed is selected or dropped", "proposal gain without final gain is a separate outcome",
                          "results do not change the old C3 result or the follow-up confirmation family"]}
        sp = write_json(d / "summary.json", summ)
        run.set_status("alt-c3r", "COMPLETE", [sp, d / "plan.json"] + outs, study_id=acfg["study_id"],
                       labels={s: v["G2_label"] for s, v in per_seed.items()})
        progress.log("alt-c3r COMPLETE: " + ", ".join(f"s{s} {v['G2_label']}" for s, v in per_seed.items()))


def _draw(pool, rng, need: int, qb: dict) -> list:
    chosen, lats, pairs = [], set(), set()
    for i in rng.permutation(pool):
        la = {int(qb["lat_a"][i])} | ({int(qb["lat_b"][i])} if qb["lat_b"][i] >= 0 else set())
        pr = (min(qb["id1"][i], qb["id2"][i]), max(qb["id1"][i], qb["id2"][i])) if qb["id2"][i] >= 0 else None
        if la & lats or (pr is not None and pr in pairs):
            continue
        chosen.append(int(i))
        lats |= la
        if pr is not None:
            pairs.add(pr)
        if len(chosen) == need:
            return chosen
    raise Blocked(f"cannot draw {need} disjoint samples from a task pool of {len(pool)}")


def balanced_schedule(qb: dict, steps: int, T: int, need: int, per_block: int, alt_seed: int, seed: int):
    tasks = [int(t) for t in np.unique(qb["grp"])]
    if len(tasks) != T * per_block:
        raise Blocked(f"{len(tasks)} tasks != tasks_per_step {T} x steps_per_block {per_block}")
    pools = {t: np.flatnonzero(qb["grp"] == t) for t in tasks}
    rng = np.random.default_rng(derived_seed(alt_seed, "C45R", "balanced_rows", seed))
    out = np.empty((steps, T, need), dtype=np.int64)
    n_blocks = -(-steps // per_block)
    for b in progress.bar(range(n_blocks), desc=f"balanced schedule s{seed}", unit="block"):
        perm = sorted(tasks, key=lambda t: (u01(alt_seed, seed, "perm", b, t), t))
        for si in range(per_block):
            step = b * per_block + si
            if step >= steps:
                break
            for k in range(T):
                out[step, k] = _draw(pools[perm[si * T + k]], rng, need, qb)
    return out


def schedule_record(sch: np.ndarray, qb: dict, per_block: int) -> dict:
    task = qb["grp"][sch[:, :, 0]]
    tasks, visits = np.unique(task, return_counts=True)
    full = (sch.shape[0] // per_block) * per_block
    blk = task[:full].reshape(-1, per_block * sch.shape[1])
    once = bool(all(len(np.unique(r)) == r.size for r in blk)) if full else None
    uniq = np.array([len(np.unique(s)) for s in sch])
    return {"sha256": sha256_array(sch), "shape": list(sch.shape),
            "task_visits": {"n_tasks": int(len(tasks)), "min": int(visits.min()), "max": int(visits.max())},
            "full_blocks_visit_each_task_once": once, "full_blocks": full // per_block if full else 0,
            "partial_block_steps": int(sch.shape[0] - full),
            "unique_samples_per_step": {"min": int(uniq.min()), "max": int(uniq.max())},
            "distinct_bank_rows_used": int(len(np.unique(sch)))}


def c45r_main(a) -> None:
    run = Run(a.project_root, a.run_id, a.protocol)
    acfg = run.cfg["alt"]["C45R"]
    with stage(run, "alt-c45r", "C4/5-R schedule x update-rule 2x3 (development)", requires=("design",)):
        run.protocol()
        lg = Legacy()
        d = run.d("alt/C45R")
        arms, schedules = acfg["arms"], list(acfg["schedules"])
        seeds = list(run.cfg["seeds"]["model_seeds"])
        runs = [(s, sc, m) for s in seeds for sc in schedules for m in arms]
        plan = {"study_id": acfg["study_id"], "tag": TAG, "arms": arms, "schedules": schedules, "seeds": seeds,
                "models": len(runs), "steps_per_block": acfg["steps_per_block"],
                "partial_block_rule": acfg["partial_block_rule"],
                "estimate_seconds": _estimate(lg, [(m, s) for s, _, m in runs]),
                "estimate_basis": "old E3 training seconds of the same arm and seed"}
        if not _plan(d, "alt-c45r", plan, a.confirm):
            return
        dev, K, jc, fc, batch, max_err = _common(run, lg)
        qb, data = _bank(run, lg, "alt-c45r", K, dev)
        dv, halves = load_dv(run, lg, "alt-c45r")
        rw = float(jc["ratio_loss_weight"])
        T, need = fc["tasks_per_step"], fc["support"] + fc["query"]
        sched, srec, outs = {}, {}, []
        for s in seeds:
            for sc in schedules:
                p = d / f"schedule_{sc}_s{s}.npy"
                if not p.exists():
                    if sc == "legacy":
                        x = lg.schedule(s)
                        if x is None:
                            raise Blocked(f"old schedule_s{s}.npy missing")
                    else:
                        x = balanced_schedule(qb, fc["steps"], T, need, acfg["steps_per_block"],
                                              run.cfg["seeds"]["alt"], s)
                    np.save(p, x)
                sched[(sc, s)] = np.load(p)
                srec[f"{sc}_s{s}"] = schedule_record(sched[(sc, s)], qb, acfg["steps_per_block"])
                outs.append(p)
        for s in seeds:
            lg_sch = lg.schedule(s)
            if lg_sch is None or not np.array_equal(sched[("legacy", s)], lg_sch):
                raise Blocked(f"legacy schedule copy s{s} differs from the old schedule")
            if sched[("legacy", s)].shape != sched[("balanced", s)].shape:
                raise Blocked(f"schedule shapes differ for seed {s}")
        write_json(d / "schedules.json", srec)
        live = lv.Live(run.d("state"))
        info, evals, rows = {}, {}, {}
        for seed, sc, m in progress.bar(runs, desc="C4/5-R 2 schedules x 3 arms x 3 seeds", unit="model"):
            mid = f"C45R_{sc}_{m}_s{seed}"
            mp, ip = d / f"{mid}.pt", d / f"{mid}.json"
            _seed_all(seed)
            model = judges.build(m, jc).to(dev)
            init = state_sha(model)
            if mp.exists() and ip.exists():
                model.load_state_dict(torch.load(mp, map_location=dev))
                rec = json.loads(ip.read_text(encoding="utf-8"))
            else:
                rec = train_logged(model, arms[m], data, sched[(sc, seed)], fc, rw, live, d / f"{mid}.health.jsonl",
                                   desc=f"train {mid}")
                rec.update(study_id=acfg["study_id"], schedule=sc, arm=m, seed=seed, params=judges.n_params(model),
                           init_sha=init, schedule_sha=sha256_array(sched[(sc, seed)]))
                torch.save(model.state_dict(), mp)
                write_json(ip, rec)
            if rec["init_sha"] != init:
                raise Blocked(f"{mid}: saved init_sha differs from the rebuilt initial parameters")
            info[mid] = {k: v for k, v in rec.items() if k != "role_log"}
            model.eval()
            evals[mid], rows[mid] = dev_eval(model, dv, halves, K, lg.L, dev, batch, max_err, mid)
            outs += [mp, ip]
            del model
            torch.cuda.empty_cache()
        inits = {s: sorted({info[f"C45R_{sc}_{m}_s{s}"]["init_sha"] for sc in schedules for m in arms}) for s in seeds}
        if any(len(v) != 1 for v in inits.values()):
            raise Blocked(f"arms/schedules of a seed do not share initial parameters: {inits}")

        def g2(mid: str, key: str) -> int:
            return evals[mid]["groups"]["G2"][key]

        per_seed = {}
        for s in seeds:
            r = {"arm_counts_G2": {}, "J_minus_plain": {}, "schedule_change": {}}
            for sc in schedules:
                r["arm_counts_G2"][sc] = {m: {k: g2(f"C45R_{sc}_{m}_s{s}", k) for k in ("pre_correct", "final_correct")}
                                          for m in arms}
                r["J_minus_plain"][sc] = {p: paired(rows[f"C45R_{sc}_J_s{s}"], rows[f"C45R_{sc}_{p}_s{s}"])["G2"]
                                          for p in arms if p != "J"}
            if "legacy" in schedules and "balanced" in schedules:
                r["schedule_change"] = {
                    "arm_balanced_minus_legacy": {m: g2(f"C45R_balanced_{m}_s{s}", "final_correct")
                                                  - g2(f"C45R_legacy_{m}_s{s}", "final_correct") for m in arms},
                    "J_minus_plain_change": {p: r["J_minus_plain"]["balanced"][p]["final_diff"]
                                             - r["J_minus_plain"]["legacy"][p]["final_diff"] for p in arms if p != "J"}}
            per_seed[str(s)] = r
        signs = {}
        if "balanced" in schedules:
            for p in arms:
                if p == "J":
                    continue
                signs[p] = {"J_minus_plain_balanced": {s: int(np.sign(per_seed[str(s)]["J_minus_plain"]["balanced"][p]
                                                                      ["final_diff"])) for s in seeds},
                            "change_vs_legacy": {s: int(np.sign(per_seed[str(s)]["schedule_change"]["J_minus_plain_change"]
                                                                [p])) for s in seeds}}
            signs["all_arms_improved_balanced_vs_legacy"] = {
                s: all(v > 0 for v in per_seed[str(s)]["schedule_change"]["arm_balanced_minus_legacy"].values())
                for s in seeds}
        summ = {"study_id": acfg["study_id"], "tag": TAG, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "design": {"arms": arms, "schedules": schedules, "steps": fc["steps"], "tasks_per_step": T,
                           "support": fc["support"], "query": fc["query"], "outer_lr": fc["outer_lr"],
                           "inner_lr": fc["inner_lr"], "ratio_loss_weight": rw,
                           "steps_per_block": acfg["steps_per_block"], "partial_block_rule": acfg["partial_block_rule"],
                           "initial_parameters": "torch seed = model seed; identical across arms and schedules",
                           "nominal_role_weights": {
                               "fomaml": "support only through the inner step; adapted query x w, direct query x (1-w)",
                               "plain48": "support and query terms weight 1",
                               "plain64": "support 1, query plain64_query_weight (default 2)"}},
                "dev_split": {"rule": "u01(dev_half, 'dv_half', pair) < 0.5 -> tau half, else report half",
                              "allowed_errors": max_err},
                "schedules": srec, "same_initial_parameters": inits, "training": info, "evaluation": evals,
                "per_seed": per_seed, "signs": signs,
                "rules": ["no seed is selected or dropped", "primary development metric: J - plain per schedule, its "
                          "change between schedules and per-seed signs (DV G2 report half)",
                          "results do not change the old C4/C5 results or the follow-up confirmation family"]}
        sp = write_json(d / "summary.json", summ)
        run.set_status("alt-c45r", "COMPLETE", [sp, d / "plan.json", d / "schedules.json"] + outs,
                       study_id=acfg["study_id"])
        progress.log(f"alt-c45r COMPLETE: signs {signs}")
