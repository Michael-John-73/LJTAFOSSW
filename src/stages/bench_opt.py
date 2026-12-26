from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
from _common import SRC

from prc_ss import config, progress

N_Q = 240000 + 8000 + 80000 + 40000 + 760000 + 152000


class MixDS:

    def __init__(self, paths, n):
        self.paths, self.n = paths, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        import torch

        from prc_ss import transforms
        a, b = self.paths[i % len(self.paths)], self.paths[(i * 7 + 3) % len(self.paths)]
        y = transforms.apply(transforms.mix(transforms.load_rgb(a), transforms.load_rgb(b), 0.5), i % 6)
        return torch.from_numpy(y), i


def _sync():
    import torch
    torch.cuda.synchronize()


def _timed(fn, reps=1):
    _sync()
    t = time.time()
    out = None
    for _ in range(reps):
        out = fn()
    _sync()
    return (time.time() - t) / reps, out


def bench_generate(cfg, dev, prof, e0, R):
    import torch

    from prc_ss import gpu, sd_gen
    b = gpu.cached_batch("generate", prof) or 16
    prompts, seeds = [r["caption"] for r in e0[:b]], [r["seed"] for r in e0[:b]]
    pipe = sd_gen.load_pipeline(cfg, dev)
    gen = lambda: sd_gen.generate(pipe, prompts, seeds, cfg)
    sd_gen.generate(pipe, prompts[:2], seeds[:2], cfg)
    rows, ref = [], None

    def run(name):
        nonlocal ref
        gen()
        s, z = _timed(gen)
        if ref is None:
            ref = z
        rows.append({"variant": name, "s_per_batch": s, "img_per_s": b / s,
                     "proj_h": 92000 / (b / s) / 3600, "max_abs_diff": float(np.abs(z - ref).max())})
        progress.log(f"generate {name}: {b / s:.3f} img/s, max|diff| {rows[-1]['max_abs_diff']:.2e}")

    run("baseline")
    pipe.unet.to(memory_format=torch.channels_last)
    run("+unet channels_last")
    pipe.fuse_qkv_projections()
    run("+fuse_qkv")
    torch.backends.cudnn.benchmark = True
    run("+cudnn.benchmark")
    torch.backends.cudnn.benchmark = False
    del pipe
    torch.cuda.empty_cache()
    R["generate"] = {"batch": b, "rows": rows}
    return torch.from_numpy(ref)


def bench_finetune(cfg, dev, keys, lat, work, R):
    import torch

    from prc_ss import ss_official
    cache = ss_official._cached_loader
    ss_official._cached_loader = lambda loader: loader
    try:
        O = ss_official.Official(cfg, dev, work)
    finally:
        ss_official._cached_loader = cache
    seed = ss_official.key_seed(cfg, 0)
    rows, decs = [], {}

    def run(name):
        s_ft, (dec, _) = _timed(lambda: O.finetune(keys[0], seed=seed))
        s_lv, _ = _timed(lambda: O.light_val_stats(dec, keys[0]))
        s_val, v = _timed(lambda: O.official_val(dec, keys[0]))
        decs[name] = dec
        w = O.decode(dec, lat[:4])
        w0 = O.decode(decs["baseline"], lat[:4])
        rows.append({"variant": name, "finetune_s": s_ft, "light_val_s": s_lv, "official_val_s": s_val,
                     "bit_acc_none": float(v["bit_acc_none"]),
                     "decode_max_abs_diff_u8": int((w.int() - w0.int()).abs().max()),
                     "proj_h": (1152 * (s_ft + s_lv) + 16 * s_val) / 3600})
        progress.log(f"finetune {name}: ft {s_ft:.1f}s val {s_val:.1f}s, decode diff "
                     f"{rows[-1]['decode_max_abs_diff_u8']}")

    run("baseline")
    t = time.time()
    O.train_loader, O.val_loader, O.light_val = (cache(O.train_loader), cache(O.val_loader),
                                                 cache(O.light_val))
    cache_s = time.time() - t
    run("+RAM cache (적용됨)")
    torch.backends.cudnn.benchmark = True
    run("+cudnn.benchmark")
    torch.backends.cudnn.benchmark = False
    R["finetune"] = {"cache_build_s_once": cache_s, "rows": rows}
    dec = decs["+RAM cache (적용됨)"]
    del decs
    torch.cuda.empty_cache()
    return O, dec


def bench_decode(cfg, O, dec, lat, prof, R):
    import torch

    from prc_ss import gpu
    b = gpu.cached_batch("decode", prof) or 4
    n = len(lat)
    rows, ref = [], None

    def run(name, d):
        nonlocal ref
        f = lambda: torch.cat([O.decode(d, lat[s:s + b]) for s in range(0, n, b)])
        f()
        s, w = _timed(f, 3)
        if ref is None:
            ref = w
        diff = (w.int() - ref.int()).abs()
        rows.append({"variant": name, "s_per_img": s / n, "proj_h": 216000 * s / n / 3600,
                     "max_abs_diff_u8": int(diff.max()), "frac_px_diff": float((diff > 0).float().mean())})
        progress.log(f"decode {name}: {s / n * 1000:.1f} ms/img, max diff {rows[-1]['max_abs_diff_u8']}")

    run("baseline", dec)
    dcl = deepcopy(dec).to(memory_format=torch.channels_last)
    run("+channels_last", dcl)
    torch.backends.cudnn.benchmark = True
    run("+cudnn.benchmark", dcl)
    torch.backends.cudnn.benchmark = False
    R["decode"] = {"batch": b, "rows": rows}
    imgs = ref.cpu()
    del dcl, ref
    torch.cuda.empty_cache()
    return imgs


def bench_extract(cfg, dev, imgs16, prof, R):
    import torch

    from prc_ss import gpu, ss_official
    ext = ss_official.Extractor(cfg, dev)
    b = gpu.cached_batch("extract", prof) or 32
    x = imgs16.repeat((b + len(imgs16) - 1) // len(imgs16), 1, 1, 1)[:b].pin_memory()

    def cl(u8):
        y = u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
        y = ((y - ext.mean) / ext.std).contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            return ext.msg(y).float()

    def fp16(u8):
        with torch.autocast("cuda", dtype=torch.float16):
            return cl(u8).float()

    rows, ref = [], None

    def run(name, fn):
        nonlocal ref
        fn(x)
        s, f = _timed(lambda: fn(x), 30)
        if ref is None:
            ref = f
        rows.append({"variant": name, "q_per_s": b / s, "proj_h_gpu_only": N_Q / (b / s) / 3600,
                     "max_abs_diff": float((f - ref).abs().max()),
                     "sign_agree": float(((f > 0) == (ref > 0)).float().mean())})
        progress.log(f"extract {name}: {b / s:.1f} q/s, max|diff| {rows[-1]['max_abs_diff']:.2e}")

    run("baseline", ext)
    run("+channels_last", cl)
    torch.backends.cudnn.benchmark = True
    run("+cudnn.benchmark", cl)
    run("+fp16 autocast", fp16)
    torch.backends.cudnn.benchmark = False
    R["extract"] = {"batch": b, "rows": rows}
    return ext, b


def bench_mix(cfg, ext, b, imgs16, R):
    import torch
    from torch.utils.data import DataLoader

    from prc_ss import transforms
    tmp = Path(tempfile.mkdtemp(prefix="prc_bench_png_"))
    try:
        paths = []
        for i, im in enumerate(imgs16.numpy()):
            p = str(tmp / f"{i:02d}.png")
            transforms.Image.fromarray(im).save(p, format="PNG")
            paths.append(p)
        xa, xb = imgs16[0].numpy(), imgs16[1].numpy()
        s_load, _ = _timed(lambda: [transforms.load_rgb(p) for p in paths[:8]])
        s_mix, y = _timed(lambda: transforms.mix(xa, xb, 0.5), 20)
        t_cost = {}
        for t in range(6):
            t_cost[transforms.TRANSFORMS[t]] = _timed(lambda: transforms.apply(y, t), 5)[0]
        per_q = 2 * s_load / 8 + s_mix + float(np.mean(list(t_cost.values())))
        workers = max(2, (os.cpu_count() or 8) - 2)
        rows = []
        for name, use_gpu in (("CPU workers only", False), ("CPU workers + GPU extract", True)):
            n = 4000
            t0 = time.time()
            dl = DataLoader(MixDS(paths, n), batch_size=b, num_workers=workers, pin_memory=True,
                            prefetch_factor=4)
            first = None
            for imgs, _ in progress.bar(dl, desc=f"E2 {name}", unit="batch"):
                if first is None:
                    first = time.time() - t0
                if use_gpu:
                    ext(imgs).cpu()
            s = time.time() - t0
            del dl
            rows.append({"variant": name, "q_per_s": n / s, "worker_start_s": first,
                         "proj_h": N_Q / (n / s) / 3600})
            progress.log(f"E2 {name}: {n / s:.1f} q/s, worker start {first:.1f}s")
        n_chunks = int(np.ceil(N_Q / 8192))
        R["mix"] = {"single_thread_s_per_q": per_q, "png_load_s": s_load / 8, "mix_s": s_mix,
                    "transform_s": t_cost, "workers": workers, "rows": rows,
                    "old_worker_restart_h": n_chunks * rows[0]["worker_start_s"] / 3600,
                    "opencv_installed": False}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def bench_judges(cfg, dev, keys, R):
    import torch

    from prc_ss import judges, train as trn
    jcfg = cfg["judges"]
    K = torch.tensor(keys[: cfg["keys"]["registered"]], device=dev).float() * 2 - 1
    rng = np.random.default_rng(0)
    fake = {"id1": rng.integers(0, 1024, 4800), "id2": rng.integers(-1, 1024, 4800),
            "w1": rng.random(4800).astype(np.float32)}
    data = trn.BankData(rng.standard_normal((4800, 48)).astype(np.float32), fake, K, jcfg["candidates_L"], dev)
    sched = rng.integers(0, 4800, (20, 4, 12))
    rows, ref = [], None
    for name, tf32 in (("baseline", False), ("+TF32 matmul", True)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.manual_seed(0)
        jm = judges.build("J", jcfg).to(dev)
        s, _ = _timed(lambda: trn.train(jm, "fomaml", data, sched, jcfg["fomaml"], jcfg["ratio_loss_weight"],
                                        log_every=10))
        p = torch.cat([q.detach().flatten() for q in jm.parameters()])
        if ref is None:
            ref = p
        rows.append({"variant": name, "step_s": s / 20, "proj_h": 21 * jcfg["fomaml"]["steps"] * s / 20 / 3600,
                     "param_max_abs_diff": float((p - ref).abs().max())})
        progress.log(f"E3 {name}: {s / 20:.3f} s/step")
    torch.backends.cuda.matmul.allow_tf32 = False
    R["judges"] = {"rows": rows}


def main() -> None:
    import torch
    cfg = config.load()
    P = cfg["paths"]
    run_dir = Path(P["runs"]) / f"BENCH_opt_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    progress.init("BENCH", P["logs"], control=Path(P["state"]) / "control.json")
    progress.tee_console(Path(P["logs"]) / f"{run_dir.name}.console.log")
    progress.log(f"==== {run_dir.name}: 최적화 효과 측정")
    dev = torch.device("cuda")
    prof = Path(P["state"]) / "batch_profile.json"
    keys = np.load(Path(P["manifests"]) / "keys.npy")
    e0 = json.loads((Path(P["manifests"]) / "e0_prompts.json").read_text(encoding="utf-8"))
    R: dict = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "gpu": torch.cuda.get_device_name(0)}
    st: dict = {}
    steps = ["E1 생성", "E1 미세조정", "E1 디코드", "E2 추출", "E2 혼합", "E3 학습"]
    for step in progress.bar(steps, desc="최적화 측정", unit="작업"):
        if step == "E1 생성":
            st["lat"] = bench_generate(cfg, dev, prof, e0, R)
        elif step == "E1 미세조정":
            st["O"], st["dec"] = bench_finetune(cfg, dev, keys, st["lat"], run_dir / "ss_work", R)
        elif step == "E1 디코드":
            st["imgs"] = bench_decode(cfg, st["O"], st["dec"], st["lat"], prof, R)
            del st["O"], st["dec"]
            torch.cuda.empty_cache()
        elif step == "E2 추출":
            st["ext"], st["b"] = bench_extract(cfg, dev, st["imgs"], prof, R)
        elif step == "E2 혼합":
            bench_mix(cfg, st["ext"], st["b"], st["imgs"], R)
        else:
            bench_judges(cfg, dev, keys, R)
        (run_dir / "bench_report.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(run_dir / "ss_work", ignore_errors=True)
    progress.log(f"report -> {run_dir / 'bench_report.json'}")


if __name__ == "__main__":
    main()
