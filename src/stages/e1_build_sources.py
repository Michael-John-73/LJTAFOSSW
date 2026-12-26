from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from _common import Stage, args

from prc_ss import progress
from prc_ss.extract import image_path


def _lat_paths(cfg):
    d = Path(cfg["paths"]["latents"])
    d.mkdir(parents=True, exist_ok=True)
    return d / "latents.npy", d / "latents.done.npy"


def latents(S: Stage) -> list[Path]:
    import torch

    from prc_ss import gpu, sd_gen
    cfg, P = S.cfg, S.cfg["paths"]
    meta = json.loads((Path(P["manifests"]) / "latents.json").read_text(encoding="utf-8"))
    n = len(meta)
    lp, dp = _lat_paths(cfg)
    arr = np.lib.format.open_memmap(lp, mode="r+" if lp.exists() else "w+", dtype=np.float32,
                                    shape=(n, 4, 64, 64))
    done = np.load(dp) if dp.exists() else np.zeros(n, bool)
    dev = torch.device("cuda")
    pipe = sd_gen.load_pipeline(cfg, dev)
    prof = Path(P["state"]) / "batch_profile.json"
    b = gpu.cached_batch("generate", prof) or gpu.pick_batch(
        "generate", lambda k: sd_gen.generate(pipe, [meta[0]["caption"]] * k, [0] * k, cfg),
        [1, 2, 4, 8, 16], cfg["gpu"]["vram_fraction"], prof)
    todo = np.flatnonzero(~done)
    progress.log(f"latents: {n - len(todo)}/{n} already done, batch {b}")
    cnt = progress.Counter(n, "generate latents", unit="img")
    cnt.update(n - len(todo))
    for i, s in enumerate(range(0, len(todo), b)):
        u = todo[s:s + b]
        z = sd_gen.generate(pipe, [meta[j]["caption"] for j in u], [meta[j]["seed"] for j in u], cfg)
        if not np.isfinite(z).all():
            raise FloatingPointError(f"non-finite latents for uids {u.tolist()}")
        arr[u] = z
        done[u] = True
        cnt.update(len(u))
        if i % 25 == 0 or s + b >= len(todo):
            arr.flush()
            np.save(dp, done)
    cnt.close()
    arr.flush()
    np.save(dp, done)
    if not done.all():
        raise RuntimeError("latents incomplete")
    del arr
    return [lp]


def _save_png(path: str, img: np.ndarray, tries: int = 8) -> None:
    from PIL import Image
    tmp = path + ".tmp.png"

    for t in range(tries):
        try:
            Image.fromarray(img).save(tmp, format="PNG")
            os.replace(tmp, path)
            return
        except OSError:
            if t == tries - 1:
                raise
            time.sleep(0.5 * (t + 1))


def embed(S: Stage) -> tuple[list[Path], dict]:
    import lpips
    import torch

    from prc_ss import gpu, metrics, ss_official
    cfg, P = S.cfg, S.cfg["paths"]
    dev = torch.device("cuda")
    m = cfg["keys"]["registered"]
    n_keys = m + cfg["keys"]["unregistered"]
    keys = np.load(Path(P["manifests"]) / "keys.npy")
    jobs = np.load(Path(P["manifests"]) / "decode_jobs.npy")
    lp, _ = _lat_paths(cfg)
    lat = np.load(lp, mmap_mode="r")
    O = ss_official.Official(cfg, dev, S.run_dir / "ss_work")
    ext = ss_official.Extractor(cfg, dev)
    lpn = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    prof = Path(P["state"]) / "batch_profile.json"
    bdec = gpu.cached_batch("decode", prof) or gpu.pick_batch(
        "decode", lambda k: O.decode(O.ae, torch.from_numpy(np.array(lat[:k]))),
        [1, 2, 4, 8, 16, 32], cfg["gpu"]["vram_fraction"], prof)
    done_p = Path(P["state"]) / "e1_keys_done.npy"
    stats_p = Path(P["state"]) / "e1_key_stats.jsonl"
    done = np.load(done_p) if done_p.exists() else np.zeros(n_keys + 1, bool)
    order = [-1] + list(range(n_keys))
    pool = ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 8) // 2))
    total_jobs = len(jobs)
    cnt = progress.Counter(total_jobs, "decode jobs (all keys)", unit="img")
    already = sum(int((jobs[:, 1] == k).sum()) for k in order if done[k if k >= 0 else n_keys])
    cnt.update(already)
    kb = progress.bar(order, desc="keys (D0 + 1,152 fine-tunes)", unit="key")
    for k in kb:
        slot = k if k >= 0 else n_keys
        if done[slot]:
            continue
        rows = np.flatnonzero(jobs[:, 1] == k)
        rec: dict = {"key": int(k), "n_decodes": int(len(rows)),
                     "registered": bool(0 <= k < m), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        t0 = time.time()
        if k < 0:
            dec = O.ae
        else:
            dec, tstats = O.finetune(keys[k], seed=ss_official.key_seed(cfg, k))
            rec["finetune_s"] = time.time() - t0
            rec["train_last"] = {kk: float(v) for kk, v in tstats.items()} if isinstance(tstats, dict) else None
            rec.update(O.light_val_stats(dec, keys[k]))
            if k < cfg["ss_official"]["official_val_keys"]:
                rec["official_val"] = {kk: float(v) for kk, v in O.official_val(dec, keys[k]).items()}
        futs, bits = [], []
        qual = {"psnr": [], "ssim": [], "lpips": []}
        for s in range(0, len(rows), bdec):
            r = rows[s:s + bdec]
            uids = jobs[r, 0]
            z = torch.from_numpy(np.array(lat[uids]))
            imgs = O.decode(dec, z)
            if k >= 0:
                f = ext(imgs)
                key = torch.as_tensor(keys[k], device=dev, dtype=torch.bool)
                bits.append(metrics.bit_accuracy(f, key).cpu().numpy())
                if len(qual["psnr"]) < 16:
                    d0 = O.decode(O.ae, z)
                    n_quality = min(16 - len(qual["psnr"]), len(imgs))
                    qual["psnr"] += metrics.psnr(imgs[:n_quality], d0[:n_quality]).cpu().tolist()
                    qual["ssim"] += metrics.ssim(imgs[:n_quality], d0[:n_quality]).cpu().tolist()
                    with torch.inference_mode():
                        a = imgs[:n_quality].permute(0, 3, 1, 2).float() / 127.5 - 1
                        b = d0[:n_quality].permute(0, 3, 1, 2).float() / 127.5 - 1
                        qual["lpips"] += lpn(a, b).flatten().cpu().tolist()
            arr = imgs.cpu().numpy()
            for i, j in enumerate(r):
                p = image_path(P["images"], jobs, int(j), m)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                futs.append(pool.submit(_save_png, p, arr[i]))
            cnt.update(len(r))
        for fu in futs:
            fu.result()
        if bits:
            b_all = np.concatenate(bits)
            rec.update(gen_bit_acc=float(b_all.mean()), gen_word_acc=float((b_all == 1).mean()),
                       gen_bit_acc_min=float(b_all.min()))
            rec.update({f"gen_{q}_first16": float(np.mean(v)) for q, v in qual.items() if v})
        rec["total_s"] = time.time() - t0
        with stats_p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if k >= 0:
            del dec
            torch.cuda.empty_cache()
        done[slot] = True
        np.save(done_p, done)
    cnt.close()
    pool.shutdown()

    missing = [int(j) for j in progress.bar(range(total_jobs), desc="verify PNGs", unit="img")
               if not os.path.exists(image_path(P["images"], jobs, j, m))]
    recs = {}
    for line in stats_p.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        recs[r["key"]] = r
    reg = [r for r in recs.values() if r["registered"]]
    unreg = [r for r in recs.values() if not r["registered"] and r["key"] >= 0]
    summ = {
        "decode_jobs": total_jobs, "missing_png": len(missing), "missing_examples": missing[:20],
        "keys_recorded": len(recs),
        "registered_bit_acc_mean": float(np.mean([r["gen_bit_acc"] for r in reg])) if reg else None,
        "registered_bit_acc_min_key": float(np.min([r["gen_bit_acc"] for r in reg])) if reg else None,
        "unregistered_bit_acc_mean": float(np.mean([r["gen_bit_acc"] for r in unreg])) if unreg else None,
        "psnr_first16_mean": float(np.mean([r["gen_psnr_first16"] for r in reg])) if reg else None,
        "ssim_first16_mean": float(np.mean([r["gen_ssim_first16"] for r in reg])) if reg else None,
        "lpips_first16_mean": float(np.mean([r["gen_lpips_first16"] for r in reg])) if reg else None,
        "val64_bit_acc_mean": float(np.mean([r["val64_bit_acc"] for r in reg])) if reg else None,
        "keys_below_0.95_bit": int(sum(r["gen_bit_acc"] < 0.95 for r in reg)),
        "note": "no key is excluded for low bit accuracy (§4)",
    }
    out = S.write("e1_report.json", summ)
    return [out, stats_p], summ


def main() -> None:
    a = args(["latents", "embed"])
    with Stage("E1", a.part, "등록 출처 구축") as S:
        if a.part == "latents":
            files = latents(S)
            S.state.finish_part("E1", "latents", files)
            progress.log("E1 latents TECH_PASS")
            return
        if S.state.s["stage_results"]["E1"].get("parts", {}).get("latents") != "TECH_PASS":
            raise RuntimeError("run E1 --part latents first")
        files, summ = embed(S)
        ok = summ["missing_png"] == 0
        if ok:
            S.state.finish_part("E1", "embed", files)
        S.state.finish("E1", "TECH_PASS" if ok else "FAIL", files,
                       note="all decode jobs present" if ok else f"{summ['missing_png']} PNG missing",
                       required_parts=["latents", "embed"] if ok else None)
        progress.log(f"E1 {'TECH_PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
