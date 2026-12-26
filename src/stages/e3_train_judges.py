from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from _common import Stage, args, keys_pm, load_q, models_dir

from prc_ss import live as lv
from prc_ss import progress
from prc_ss.extract import load_features

MODE = {"I": "fomaml", "J": "fomaml", "I_cap": "fomaml", "J_0": "fomaml", "J_sep": "fomaml",
        "J_plain48": "plain48", "J_plain64": "plain64"}
RATIO_ON = {"J", "J_plain48", "J_plain64"}


def count_flops(fn) -> int:
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        fn()
    n = int(fc.get_total_flops())
    if n == 0:
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts, with_flops=True) as pr:
            fn()
        n = int(sum(e.flops for e in pr.key_averages() if e.flops))
    return n


def latency_ms(fn, reps: int = 50) -> float:
    import torch
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def predict_batch(cfg, dev, K, prof) -> int:
    import torch

    from prc_ss import gpu, judges
    from prc_ss import train as trn
    jm = judges.build("J", cfg["judges"]).to(dev).eval()
    x = np.random.randn(16384, 48).astype(np.float32)
    b = gpu.cached_batch("judge_predict", prof) or gpu.pick_batch(
        "judge_predict", lambda k: trn.predict(jm, x[:k], K, cfg["judges"]["candidates_L"], dev, k,
                                               desc="probe"),
        [256, 512, 1024, 2048, 4096, 8192, 16384], cfg["gpu"]["vram_fraction"], prof)
    del jm
    torch.cuda.empty_cache()
    return b


def main() -> None:
    args()
    import torch

    from prc_ss import calibrate, cands, judges, ss_official
    from prc_ss import train as trn
    with Stage("E3", None, "판정기 학습") as S:
        cfg, P = S.cfg, S.cfg["paths"]
        jc = cfg["judges"]
        L = jc["candidates_L"]
        dev = torch.device("cuda")
        K = keys_pm(cfg, dev)
        md = models_dir(cfg)

        prof = Path(P["state"]) / "batch_profile_judges.json"
        bpred = predict_batch(cfg, dev, K, prof)
        rep: dict = {"predict_batch": bpred}


        dv = {g: (load_features(cfg, f"DV_G{g}", S.state, "E3", "R_LS lambda / candidate miss"),
                  load_q(cfg, f"DV_G{g}")) for g in range(4)}
        acc = {}
        for lam in progress.bar(jc["rls_lambdas"], desc="R_LS lambda on DV", unit="lambda"):
            ok = []
            for g, (f, q) in dv.items():
                o = trn.predict("R_LS", f, K, L, dev, bpred, lam=lam, desc=f"R_LS l={lam} DV_G{g}")
                ok.append(calibrate.outcomes(o["ids"], q["id1"], q["id2"])["full"])
            acc[lam] = float(np.concatenate(ok).mean())
        best = max(acc.values())
        lam_star = min(l for l, a in acc.items() if a == best)
        rls = {"lambda": lam_star, "dv_preaccuracy": {str(k): v for k, v in acc.items()},
               "rule": "max pre-threshold full-set accuracy on DV G0-G3, ties -> smaller lambda"}
        rls_p = md / "rls_lambda.json"
        rls_p.write_text(json.dumps(rls, indent=2), encoding="utf-8")
        progress.log(f"R_LS lambda = {lam_star} (DV acc {best:.4f})")
        miss = {}
        for g, (f, q) in dv.items():
            o = trn.predict("R_LS", f, K, L, dev, bpred, lam=lam_star, desc=f"cand DV_G{g}")
            have1 = (q["id1"] < 0) | (o["cand"] == q["id1"][:, None]).any(1)
            have2 = (q["id2"] < 0) | (o["cand"] == q["id2"][:, None]).any(1)
            miss[f"G{g}"] = float((~(have1 & have2)).mean())
        rep["dv_candidate_miss_rate"] = miss


        cap = judges.capacity_widths(jc)
        cap_p = md / "capacity.json"
        cap_p.write_text(json.dumps(cap, indent=2), encoding="utf-8")
        widths = {"I_cap": cap["I_cap"]["width"], "J_sep": cap["J_sep"]["width"]}
        progress.log(f"capacity: {cap}")
        if None in widths.values():
            raise RuntimeError(f"capacity width not found: {cap}")


        bank_f = load_features(cfg, "BANK", S.state, "E3", "judge training")
        bq = load_q(cfg, "BANK")
        data = trn.BankData(np.asarray(bank_f), bq, K, L, dev)
        fc = jc["fomaml"]
        live = lv.Live(P["state"])
        outs = [rls_p, cap_p]
        train_info = {}
        runs = [(s, m) for s in cfg["seeds"]["judges"] for m in judges.LEARNED]
        for seed, name in progress.bar(runs, desc="train 7 judges x 3 seeds", unit="model"):
            sp = md / f"schedule_s{seed}.npy"
            if not sp.exists():
                sch = trn.make_schedule(bq["grp"], bq["lat_a"], bq["lat_b"], bq["id1"], bq["id2"],
                                        fc["steps"], fc["tasks_per_step"], fc["support"], fc["query"], seed)
                np.save(sp, sch)
            sch = np.load(sp)
            mp = md / f"{name}_s{seed}.pt"
            ip = md / f"{name}_s{seed}.json"
            if mp.exists() and ip.exists():
                train_info[f"{name}_s{seed}"] = json.loads(ip.read_text(encoding="utf-8"))
                outs += [mp, ip]
                continue
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = judges.build(name, jc, widths).to(dev)
            hp = md / f"{name}_s{seed}.health.jsonl"
            hp.unlink(missing_ok=True)
            info = trn.train(model, MODE[name], data, sch, fc,
                             jc["ratio_loss_weight"] if name in RATIO_ON else 0.0,
                             log_every=100, health_path=hp, live=live)
            info.update(method=name, seed=seed, mode=MODE[name], params=judges.n_params(model),
                        schedule_sha=hashlib.sha256(sch.tobytes()).hexdigest())
            torch.save(model.state_dict(), mp)
            ip.write_text(json.dumps(info, indent=2), encoding="utf-8")
            train_info[f"{name}_s{seed}"] = info
            outs += [mp, ip, sp]
            progress.log(f"{name} seed {seed}: final loss {info['final_loss']:.4f} "
                         f"({info['train_seconds']:.0f}s)")
        outs = list(dict.fromkeys(outs + [md / f"schedule_s{s}.npy" for s in cfg["seeds"]["judges"]]))
        rep["training"] = train_info
        changed = sorted(k for k, v in train_info.items()
                         if v.get("live_changes") or v.get("settings_final") != v.get("settings_default"))
        rep["live_changed_models"] = changed
        if changed:
            S.issue(f"user live changes (state/live_overrides.json) affected {len(changed)} models: "
                    f"{changed}; see each model json 'live_changes'. Retrain others by deleting their .pt/.json "
                    "if every model must share the changed settings.")


        ext = ss_official.Extractor(cfg, dev)
        x1 = torch.zeros(1, 512, 512, 3, dtype=torch.uint8)
        f1 = ext(x1)
        F_ext = count_flops(lambda: ext(x1))
        F_pack = count_flops(lambda: cands.pack(f1, K, L))
        Pk = cands.pack(f1, K, L)
        cost = {"extractor_flops": F_ext, "pack_flops": F_pack}
        seed0 = cfg["seeds"]["primary_judge_seed"]
        for name in judges.LEARNED:
            m = judges.build(name, jc, widths).to(dev).eval()
            m.load_state_dict(torch.load(md / f"{name}_s{seed0}.pt", map_location=dev))
            Fj = count_flops(lambda: m.propose(Pk))
            lat = latency_ms(lambda: m.propose(cands.pack(ext(x1), K, L)))
            cost[name] = {"judge_flops": Fj, "total_flops": F_ext + F_pack + Fj,
                          "params": judges.n_params(m), "latency_ms_b1": lat,
                          "train_seconds": train_info[f"{name}_s{seed0}"]["train_seconds"]}
        cost["R_corr"] = {"judge_flops": count_flops(lambda: judges.rule_corr(f1, K)), "params": 0,
                          "latency_ms_b1": latency_ms(lambda: judges.rule_corr(ext(x1), K))}
        cost["R_corr"]["total_flops"] = F_ext + cost["R_corr"]["judge_flops"]
        cost["R_LS"] = {"judge_flops": count_flops(lambda: judges.rule_ls(Pk, lam_star)), "params": 0,
                        "latency_ms_b1": latency_ms(lambda: judges.rule_ls(cands.pack(ext(x1), K, L), lam_star))}
        cost["R_LS"]["total_flops"] = F_ext + F_pack + cost["R_LS"]["judge_flops"]
        rel = (cost["J"]["total_flops"] - cost["I"]["total_flops"]) / cost["I"]["total_flops"]
        cost["J_minus_I_rel"] = rel
        cost["flops_eligible"] = bool(rel <= jc["flops_tolerance"])
        if F_ext == 0:
            cost["flops_eligible"] = False
            S.issue("extractor FLOPs could not be counted; H1 FLOPs eligibility marked False")
        cost_p = md / "cost.json"
        cost_p.write_text(json.dumps(cost, indent=2), encoding="utf-8")
        rep["cost"] = cost
        progress.log(f"FLOPs J-I relative {rel:.4%} -> eligible {cost['flops_eligible']}")


        f2, q2 = dv[2]
        devrep = {}
        for name in judges.LEARNED:
            m = judges.build(name, jc, widths).to(dev).eval()
            m.load_state_dict(torch.load(md / f"{name}_s{seed0}.pt", map_location=dev))
            o = trn.predict(m, f2, K, L, dev, bpred, desc=f"DV-G2 {name}")
            devrep[name] = float(calibrate.outcomes(o["ids"], q2["id1"], q2["id2"])["full"].mean())
        rep["dv_g2_preaccuracy_seed11"] = devrep
        out = S.write("e3_report.json", rep)
        S.state.finish("E3", "TECH_PASS", outs + [cost_p, out],
                       note="21 judges trained; DV used for lambda and reporting only")
        progress.log("E3 TECH_PASS")


if __name__ == "__main__":
    main()
