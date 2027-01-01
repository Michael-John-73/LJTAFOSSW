"""FOMAML and plain training of judges on the 48-task bank (§6, 기여도 §5).

One outer step: 4 TASKs x (support 8, query 4) = 48 unique samples.
FOMAML gradient = 0.5 * mean_task grad L_query(theta') + 0.5 * grad L_query(theta),
theta' = theta - inner_lr * grad L_support(theta) (first-order, `inner_steps` SGD steps; plan: 1).
Gradient-sample evaluations: 32 (support) + 16 (adapted query) + 16 (direct query) = 64.
J_plain48: one batch of the same 48 samples. J_plain64: the same 64 loss terms
(query samples weighted twice). All share the per-seed schedule.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call

from . import cands, progress


def make_schedule(task_of: np.ndarray, lat_a: np.ndarray, lat_b: np.ndarray, id1: np.ndarray,
                  id2: np.ndarray, steps: int, tasks_per_step: int, n_sup: int, n_qry: int,
                  seed: int) -> np.ndarray:
    """(steps, tasks, n_sup+n_qry) bank indices. Within a task draw, no latent or id
    pair is shared between any two chosen samples (so support/query never overlap)."""
    rng = np.random.default_rng([seed, 7])
    tasks = np.unique(task_of)
    pools = {t: np.flatnonzero(task_of == t) for t in tasks}
    out = np.empty((steps, tasks_per_step, n_sup + n_qry), dtype=np.int64)
    need = n_sup + n_qry
    for s in range(steps):
        ts = rng.choice(tasks, tasks_per_step, replace=False)
        for k, t in enumerate(ts):
            pool = pools[t]
            chosen, lats, pairs = [], set(), set()
            for i in rng.permutation(pool):
                la = {int(lat_a[i])} | ({int(lat_b[i])} if lat_b[i] >= 0 else set())
                pr = (min(id1[i], id2[i]), max(id1[i], id2[i])) if id2[i] >= 0 else None
                if la & lats or (pr is not None and pr in pairs):
                    continue
                chosen.append(i); lats |= la
                if pr is not None:
                    pairs.add(pr)
                if len(chosen) == need:
                    break
            if len(chosen) < need:
                raise RuntimeError(f"task {t}: cannot draw {need} disjoint samples")
            out[s, k] = chosen
    return out


class BankData:
    def __init__(self, f: np.ndarray, q: dict, K: torch.Tensor, L: int, device):
        self.dev = torch.device(device)
        if self.dev.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("judge training data requires CUDA; CPU fallback is disabled")
        self.f = torch.from_numpy(f).to(self.dev, dtype=torch.float32)
        self.id1 = torch.from_numpy(q["id1"].astype(np.int64)).to(self.dev)
        self.id2 = torch.from_numpy(q["id2"].astype(np.int64)).to(self.dev)
        self.w1 = torch.from_numpy(q["w1"].astype(np.float32)).to(self.dev)
        self.K, self.L = K.to(self.dev), L

    def batch(self, idx: np.ndarray) -> tuple[dict, dict]:
        ii = torch.as_tensor(np.asarray(idx).reshape(-1), device=self.dev)
        f = self.f[ii]
        P = cands.pack(f, self.K, self.L)
        id1, id2 = self.id1[ii], self.id2[ii]
        y = {"id1": id1, "id2": id2, "w1": self.w1[ii],
             "target": cands.target_sets(P["idx"], id1, id2, self.L)}
        return P, y


class _LossWrap(torch.nn.Module):
    """Exposes model.loss as forward so torch.func.functional_call can swap parameters."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.m = model

    def forward(self, P, y, **kw):
        return self.m.loss(P, y, **kw)


_WRAPS: dict[int, _LossWrap] = {}


def _call_loss(model, params, P, y, kw):
    w = _WRAPS.setdefault(id(model), _LossWrap(model))
    return functional_call(w, {f"m.{n}": p for n, p in params.items()}, (P, y), kw)


def _grad(loss, params):
    """Gradients with zeros for parameters a batch does not touch (e.g. the ratio head
    when a support/query draw contains no two-source sample)."""
    gs = torch.autograd.grad(loss, params, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for p, g in zip(params, gs)]


def train(model: torch.nn.Module, mode: str, data: BankData, schedule: np.ndarray, fcfg: dict,
          ratio_w: float, log_every: int = 100, health_path: Path | None = None,
          live=None) -> dict:
    """mode in {'fomaml', 'plain48', 'plain64'}. `live` (prc_ss.live.Live) is polled every
    step; changed settings apply from that step on and are logged. Ratio-loss keys apply
    only to judges trained with ratio_w > 0."""
    from . import live as lv
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=fcfg["outer_lr"])
    ns, nq = fcfg["support"], fcfg["query"]
    T = schedule.shape[1]
    base = lv.defaults(fcfg, ratio_w)
    cur = dict(base)
    ratio_on = ratio_w > 0
    changes = []
    hist = []
    t0 = time.time()
    model.train()
    for step in progress.bar(range(schedule.shape[0]), desc=f"train {mode}", unit="step"):
        if live is not None:
            vals = live.poll()
            if vals is not None:
                tgt = {**base, **{k: v for k, v in vals.items() if ratio_on or k not in lv.RATIO_KEYS}}
                diff = {k: [cur[k], v] for k, v in tgt.items() if cur[k] != v}
                if diff:
                    cur = tgt
                    for g in opt.param_groups:
                        g["lr"] = cur["outer_lr"]
                    rec = {"step": step, "live_change": diff}
                    changes.append(rec)
                    progress.log(f"live change at step {step}: {diff}")
                    if health_path is not None:
                        with open(health_path, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec) + "\n")
        kw = _kw(model, cur)
        sched = schedule[step]
        theta = {n: p for n, p in model.named_parameters() if p.requires_grad}
        opt.zero_grad(set_to_none=True)
        if mode == "fomaml":
            g_fo = {n: torch.zeros_like(p) for n, p in theta.items()}
            for k in range(T):
                Ps, ys = data.batch(sched[k, :ns])
                adapted = theta
                for _ in range(fcfg["inner_steps"]):
                    ls = _call_loss(model, adapted, Ps, ys, kw).mean()
                    gs = _grad(ls, list(adapted.values()))
                    adapted = {n: (p - cur["inner_lr"] * g).detach().requires_grad_(True)
                               for (n, p), g in zip(adapted.items(), gs)}
                Pq, yq = data.batch(sched[k, ns:ns + nq])
                lq = _call_loss(model, adapted, Pq, yq, kw).mean()
                gq = _grad(lq, list(adapted.values()))
                for n, g in zip(adapted, gq):
                    g_fo[n] += g / T
            Pq, yq = data.batch(sched[:, ns:ns + nq])
            ld = _call_loss(model, theta, Pq, yq, kw).mean()
            gd = _grad(ld, list(theta.values()))
            aw = cur["fomaml_adapted_weight"]
            for (n, p), g in zip(theta.items(), gd):
                p.grad = aw * g_fo[n] + (1 - aw) * g
            loss_val = float(ld.detach())
        else:
            P, y = data.batch(sched.reshape(-1))
            per = _call_loss(model, theta, P, y, kw)
            if mode == "plain48":
                loss = per.mean()
            else:
                w = torch.ones(T, ns + nq, device=per.device)
                w[:, ns:] = cur["plain64_query_weight"]
                w = w.reshape(-1)
                loss = (per * w).sum() / w.sum()
            loss.backward()
            for p in theta.values():
                if p.grad is None:  # same AdamW treatment as FOMAML (zero, not skipped)
                    p.grad = torch.zeros_like(p)
            loss_val = float(loss.detach())
        if not np.isfinite(loss_val):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.step()
        if step % log_every == 0 or step == schedule.shape[0] - 1:
            rec = {"step": step, "loss": loss_val, "sec": round(time.time() - t0, 1)}
            hist.append(rec)
            if health_path is not None:
                with open(health_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
    model.eval()
    evals = {"fomaml": 64, "plain48": 48, "plain64": 64}[mode]
    return {"steps": int(schedule.shape[0]), "unique_samples_per_step": int(T * (ns + nq)),
            "grad_sample_evals_per_step": evals, "train_seconds": time.time() - t0,
            "final_loss": hist[-1]["loss"], "param_names": len(names),
            "settings_default": base, "settings_final": cur, "live_changes": changes}


def _kw(model, cur: dict) -> dict:
    if model.kind == "I":
        return {}
    if model.kind == "J":
        return {"ratio_w": cur["ratio_loss_weight"], "ratio_kind": cur["ratio_loss"]}
    return {"ratio_w": cur["ratio_loss_weight"]}


@torch.no_grad()
def predict(model_or_rule, f: np.ndarray, K: torch.Tensor, L: int, device, batch: int,
            lam: float | None = None, desc: str = "predict") -> dict:
    """Run a judge/rule over features in chunks; returns numpy arrays."""
    from .judges import rule_corr, rule_ls
    outs: dict[str, list] = {}
    n = len(f)
    cnt = progress.Counter(n, desc, unit="q")
    for s in range(0, n, batch):
        x = torch.from_numpy(f[s:s + batch]).float().to(device)
        if model_or_rule == "R_corr":
            o = rule_corr(x, K)
            P = cands.pack(x, K, L)
            o["cand"] = P["idx"]
        else:
            P = cands.pack(x, K, L)
            o = rule_ls(P, lam) if model_or_rule == "R_LS" else model_or_rule.propose(P)
            o["cand"] = P["idx"]
        for k, v in o.items():
            outs.setdefault(k, []).append(v.detach().cpu().numpy())
        cnt.update(len(x))
    cnt.close()
    return {k: np.concatenate(v) for k, v in outs.items()}
