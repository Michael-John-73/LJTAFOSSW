from __future__ import annotations

import hashlib
import io
import json
import shutil
import time
from pathlib import Path

import numpy as np
from _common import Stage, args

from prc_ss import manifests, progress


def _u(seed, i):
    return int.from_bytes(hashlib.sha256(f"{seed}:coco_val:{i}".encode()).digest()[:8], "big")


def prepare(S: Stage) -> list[Path]:
    cfg, P = S.cfg, S.cfg["paths"]
    need = {
        "official script": Path(P["ss_repo"]) / "finetune_ldm_decoder.py",
        "watson weights": Path(P["ss_repo"]) / "src/loss/losses/rgb_watson_vgg_trial0.pth",
        "sd2.1 ckpt": Path(P["sd_ckpt"]),
        "sd2.1 diffusers": Path(P["sd_diffusers"]) / "model_index.json",
        "extractor": Path(P["extractor"]),
        "captions": Path(P["coco_captions"]),
        "coco val images": Path(P["coco_val_images"]),
        "coco val instances": Path(P["coco_val_instances"]),
    }
    miss = [f"{k}: {v}" for k, v in need.items() if not v.exists()]
    if miss:
        raise FileNotFoundError("assets missing (run env/setup_local.ps1):\n  " + "\n  ".join(miss))
    progress.log("assets present")
    inst = json.loads(Path(P["coco_val_instances"]).read_text(encoding="utf-8"))
    person = {a["image_id"] for a in inst["annotations"] if a["category_id"] == 1}
    imgs = sorted((im["id"], im["file_name"]) for im in inst["images"] if im["id"] not in person)
    imgs.sort(key=lambda x: _u(cfg["seeds"]["master"], x[0]))
    so = cfg["ss_official"]
    val, tr = imgs[: so["val_images"]], imgs[so["val_images"]: so["val_images"] + so["train_images"]]
    for d, lst in ((P["ss_val_dir"], val), (P["ss_train_dir"], tr)):
        dd = Path(d) / "0"
        if dd.exists():
            shutil.rmtree(dd)
        dd.mkdir(parents=True)
        for _, fn in progress.bar(lst, desc=f"copy {Path(d).name}", unit="img"):
            shutil.copy2(Path(P["coco_val_images"]) / fn, dd / fn)
    split = {"person_free": len(imgs), "val_dir": [i for i, _ in val], "train_dir": [i for i, _ in tr]}
    sp = S.write("coco_split.json", split)
    caps = manifests.first_captions(P["coco_captions"])
    progress.log(f"{len(caps)} captioned images")
    files = manifests.build(cfg, caps, P["manifests"])
    return files + [sp]


def _image_quality(w, d0, lp, batch_size: int):
    import torch

    from prc_ss import metrics

    psnr = torch.cat([metrics.psnr(w[s:s + batch_size], d0[s:s + batch_size])
                      for s in range(0, len(w), batch_size)])
    ssim = torch.cat([metrics.ssim(w[s:s + batch_size], d0[s:s + batch_size])
                      for s in range(0, len(w), batch_size)])
    with torch.inference_mode():
        lpv = torch.cat([
            lp(w[s:s + 16].permute(0, 3, 1, 2).float() / 127.5 - 1,
               d0[s:s + 16].permute(0, 3, 1, 2).float() / 127.5 - 1).flatten()
            for s in range(0, len(w), 16)
        ])
    return psnr, ssim, lpv


def repro(S: Stage) -> tuple[bool, dict, list[Path]]:
    import lpips
    import torch

    from prc_ss import gpu, judges, metrics, sd_gen, ss_official, train as trn, transforms
    cfg, P = S.cfg, S.cfg["paths"]
    gate = cfg["e0_gate"]
    dev = torch.device("cuda")
    prof = Path(P["state"]) / "batch_profile.json"
    res: dict = {}
    keys = np.load(Path(P["manifests"]) / "keys.npy")
    e0 = json.loads((Path(P["manifests"]) / "e0_prompts.json").read_text(encoding="utf-8"))


    pipe = sd_gen.load_pipeline(cfg, dev)
    prompts, seeds = [r["caption"] for r in e0], [r["seed"] for r in e0]
    bgen = gpu.pick_batch("generate", lambda b: sd_gen.generate(pipe, prompts[:b], seeds[:b], cfg),
                          [1, 2, 4, 8, 16], cfg["gpu"]["vram_fraction"], prof)
    lat, t0 = [], time.time()
    for s in progress.bar(range(0, len(prompts), bgen), desc="generate E0 latents", unit="batch"):
        lat.append(sd_gen.generate(pipe, prompts[s:s + bgen], seeds[s:s + bgen], cfg))
    lat = torch.from_numpy(np.concatenate(lat))
    res["gen_img_per_s"] = len(prompts) / (time.time() - t0)


    del pipe
    torch.cuda.empty_cache()
    O = ss_official.Official(cfg, dev, S.run_dir / "ss_work")
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(P["sd_diffusers"], subfolder="vae",
                                        torch_dtype=torch.float32).to(dev).eval()
    if next(vae.parameters()).dtype != torch.float32:
        raise RuntimeError("diffusers VAE was not loaded with float32 weights")
    sf = cfg["generation"]["latent_scaling_factor"]
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.inference_mode():
            a = O.ae.decode(lat[:8].to(dev) / sf)
            b = sd_gen.diffusers_decode(vae, lat[:8].to(dev), sf)
    finally:
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
    res["vae_max_abs_diff"] = float((a - b).abs().max())
    progress.log(f"VAE max|diff| = {res['vae_max_abs_diff']:.2e}")
    del vae, a, b
    torch.cuda.empty_cache()
    if res["vae_max_abs_diff"] >= gate["vae_max_abs_diff"]:
        res["gate"] = {"vae_equal": False}
        out = S.write("e0_report.json", res)
        progress.log("GATE vae_equal: FAIL; stopping before fine-tuning")
        return False, res, [out, prof]


    bdec = gpu.pick_batch("decode", lambda b: O.decode(O.ae, lat[:b]), [1, 2, 4, 8, 16, 32],
                          cfg["gpu"]["vram_fraction"], prof, max_batch=len(lat))
    d0 = torch.cat([O.decode(O.ae, lat[s:s + bdec]) for s in range(0, len(lat), bdec)])
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    ext = ss_official.Extractor(cfg, dev)
    res["extractor_max_abs_diff"] = float((ext(d0[:8]) - O.extract(d0[:8])).abs().max())
    progress.log(f"standalone vs official extractor max|diff| = {res['extractor_max_abs_diff']:.2e}")
    wl = S.write("weight_load_report.json", {
        "sd_diffusers": P["sd_diffusers"], "sd_ckpt": P["sd_ckpt"], "extractor": P["extractor"],
        "first_stage_load": "strict except loss.* (ss_official.load_sd2_autoencoder raises on any mismatch)",
        "vae_official_vs_diffusers_max_abs_diff": res["vae_max_abs_diff"],
        "extractor_standalone_vs_official_max_abs_diff": res["extractor_max_abs_diff"],
        "trainable_params_official_frozen": sum(p.numel() for p in [*O.msg.parameters(), *O.ae.parameters()]
                                                if p.requires_grad)})


    rows = []
    png_bytes = []
    nkeys = cfg["ss_official"]["official_val_keys"]
    for k in progress.bar(range(nkeys), desc="official fine-tune keys 0-15", unit="key"):
        t1 = time.time()
        dec, tstats = O.finetune(keys[k], seed=ss_official.key_seed(cfg, k))
        t_ft = time.time() - t1
        vstats = O.official_val(dec, keys[k])
        t2 = time.time()
        w = torch.cat([O.decode(dec, lat[s:s + bdec]) for s in range(0, len(lat), bdec)])
        t_dec = (time.time() - t2) / len(lat)
        f = torch.cat([O.extract(w[s:s + 16]) for s in range(0, len(w), 16)])
        key = torch.as_tensor(keys[k], device=dev, dtype=torch.bool)
        bits = metrics.bit_accuracy(f, key)
        psnr, ssim, lpv = _image_quality(w, d0, lp, bdec)
        for i in range(4):
            buf = io.BytesIO()
            transforms.Image.fromarray(w[i].cpu().numpy()).save(buf, format="PNG")
            png_bytes.append(len(buf.getvalue()))
        rows.append({"key": k, "finetune_s": t_ft, "decode_s_per_img": t_dec, "train": tstats,
                     "official_val": vstats, "gen_bit_acc": float(bits.mean()),
                     "gen_word_acc": float((bits == 1).float().mean()), "gen_psnr": float(psnr.mean()),
                     "gen_ssim": float(ssim.mean()), "gen_lpips": float(lpv.mean())})
        progress.log(f"key {k}: bit {bits.mean():.4f} psnr {psnr.mean():.2f} ssim {ssim.mean():.3f} "
                     f"ft {t_ft:.1f}s")
        del dec, w, f, key, bits, psnr, ssim, lpv
        torch.cuda.empty_cache()
    res["keys"] = rows
    m = {x: float(np.mean([r[x] for r in rows])) for x in ("gen_bit_acc", "gen_psnr", "gen_ssim", "gen_lpips",
                                                         "finetune_s", "decode_s_per_img")}
    res["means"] = m


    dummy = torch.randint(0, 255, (64, 512, 512, 3), dtype=torch.uint8, device=dev)
    bext = gpu.pick_batch("extract", lambda b: O.extract(dummy[:min(b, 64)].repeat((b + 63) // 64, 1, 1, 1)[:b]),
                          cfg["gpu"]["batch_candidates"][:8], cfg["gpu"]["vram_fraction"], prof)
    t3 = time.time()
    for _ in range(5):
        O.extract(dummy[:min(bext, 64)].repeat((bext + 63) // 64, 1, 1, 1)[:bext])
    torch.cuda.synchronize()
    res["extract_q_per_s"] = 5 * bext / (time.time() - t3)
    xa, xb = d0[0].cpu().numpy(), d0[1].cpu().numpy()
    t4 = time.time()
    for t in range(4):
        for _ in range(10):
            transforms.apply(transforms.mix(xa, xb, 0.5), t)
    res["cpu_mix_s_per_q"] = (time.time() - t4) / 40

    jcfg = cfg["judges"]
    K = torch.tensor(keys[: cfg["keys"]["registered"]], device=dev).float() * 2 - 1
    fake = {"id1": np.random.randint(0, 1024, 4800), "id2": np.random.randint(-1, 1024, 4800),
            "w1": np.random.rand(4800).astype(np.float32)}
    data = trn.BankData(np.random.randn(4800, 48).astype(np.float32), fake, K, jcfg["candidates_L"], dev)
    sched = np.random.randint(0, 4800, (20, 4, 12))
    torch.manual_seed(0)
    jm = judges.build("J", jcfg).to(dev)
    t5 = time.time()
    trn.train(jm, "fomaml", data, sched, jcfg["fomaml"], jcfg["ratio_loss_weight"], log_every=10)
    res["judge_step_s"] = (time.time() - t5) / 20


    n_q = 240000 + 8000 + 80000 + 40000 + 760000 + 152000
    proj_h = {
        "E1_generate": 92000 / res["gen_img_per_s"] / 3600,
        "E1_finetune": 1152 * m["finetune_s"] / 3600,
        "E1_decode": 216000 * m["decode_s_per_img"] / 3600,
        "E2_extract_gpu": n_q / res["extract_q_per_s"] / 3600,
        "E2_cpu_mix_per_worker": n_q * res["cpu_mix_s_per_q"] / 3600,
        "E3_train": 21 * jcfg["fomaml"]["steps"] * res["judge_step_s"] / 3600,
    }
    res["projected_gpu_hours"] = proj_h
    png = float(np.mean(png_bytes))
    need_gb = (216000 * png + 92000 * 4 * 64 * 64 * 4 + n_q * 48 * 4) / 2**30
    du = shutil.disk_usage(P["root"])
    free_gb = du.free / 2**30
    res["storage"] = {"png_mean_bytes": png, "projected_gb": need_gb, "disk": str(Path(P["root"]).anchor),
                      "disk_total_gb": du.total / 2**30, "free_gb": free_gb,
                      "margin_gb": gate["storage_margin_gb"]}
    checks = {
        "vae_equal": res["vae_max_abs_diff"] < gate["vae_max_abs_diff"],
        "extractor_equal": res["extractor_max_abs_diff"] < gate["extractor_max_abs_diff"],
        "bit_acc": m["gen_bit_acc"] >= gate["bit_acc_min"],
        "psnr": gate["psnr_range"][0] <= m["gen_psnr"] <= gate["psnr_range"][1],
        "ssim": m["gen_ssim"] >= gate["ssim_min"],
        "storage": bool(np.isfinite(free_gb) and need_gb < free_gb - gate["storage_margin_gb"]),
    }
    res["gate"] = checks
    out = S.write("e0_report.json", res)
    for k, v in checks.items():
        progress.log(f"GATE {k}: {'PASS' if v else 'FAIL'}")
    progress.log("projected GPU hours: " + ", ".join(f"{k}={v:.1f}" for k, v in proj_h.items()))
    return all(checks.values()), res, [out, prof, wl]


def main() -> None:
    a = args(["prepare", "repro"])
    with Stage("E0", a.part, "환경·재현") as S:
        if a.part == "prepare":
            files = prepare(S)
            S.state.finish_part("E0", "prepare", files)
            progress.log("E0 prepare TECH_PASS")
            return
        if S.state.s["stage_results"]["E0"].get("parts", {}).get("prepare") != "TECH_PASS":
            raise RuntimeError("run E0 --part prepare first")
        ok, res, files = repro(S)
        if ok:
            S.state.finish_part("E0", "repro", files)
        else:
            S.state.s["stage_results"]["E0"].setdefault("parts", {})["repro"] = "FAIL"
            S.state.save()
        S.state.finish("E0", "TECH_PASS" if ok else "FAIL", files,
                       note="gate passed; awaiting user approval E0_to_E1" if ok else
                       "gate failed: stop and inspect setup, no hyper-parameter change",
                       required_parts=["prepare", "repro"] if ok else None)
        progress.log(f"E0 {'TECH_PASS — 사용자 승인 대기' if ok else 'FAIL — 중단'}")


if __name__ == "__main__":
    main()
