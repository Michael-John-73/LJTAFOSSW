from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from _common import Stage, args, load_q

from prc_ss import progress
from prc_ss.extract import feature_path, run_set

GROUP_SETS = [f"{s}_G{g}" for s in ("DV", "CA", "FI") for g in range(4)]


def main() -> None:
    args()
    import torch

    from prc_ss import gpu, ss_official
    with Stage("E2", None, "특징 캐시") as S:
        cfg, P = S.cfg, S.cfg["paths"]
        dev = torch.device("cuda")
        jobs = np.load(Path(P["manifests"]) / "decode_jobs.npy")
        summ = json.loads((Path(P["manifests"]) / "summary.json").read_text(encoding="utf-8"))
        ext = ss_official.Extractor(cfg, dev)
        prof = Path(P["state"]) / "batch_profile.json"
        dummy = torch.zeros(512, 512, 512, 3, dtype=torch.uint8)
        b = gpu.cached_batch("extract", prof) or gpu.pick_batch(
            "extract", lambda k: ext(dummy[:k]), cfg["gpu"]["batch_candidates"],
            cfg["gpu"]["vram_fraction"], prof, max_batch=512)
        del dummy


        import psutil
        avail_gb = psutil.virtual_memory().available / 2**30
        workers = max(2, min(8, (os.cpu_count() or 8) - 2, int(avail_gb * 0.5 / 1.5)))
        progress.log(f"RAM available {avail_gb:.1f} GB -> CPU workers {workers}")
        progress.log(f"extract batch {b}, CPU workers {workers}")
        nmap = len(cfg["conditions"]["map_alpha"]) * len(cfg["conditions"]["main_T"])
        nh2 = len(cfg["conditions"]["map_alpha"]) * len(cfg["conditions"]["h2_T"])
        plan = [("BANK", None)] + [(g, None) for g in GROUP_SETS] + [
            ("MAP", (cfg["splits"]["FI"] // 2, nmap)),
            ("H2d", (cfg["splits"]["H2d"] // 2, nh2)),
            ("H2f", (cfg["splits"]["H2f"] // 2, nh2))]
        outs, counts = [], {}
        for name, grid in progress.bar(plan, desc="feature sets", unit="set"):
            q = load_q(cfg, name)
            p = run_set(name, q, jobs, cfg, ext, b, workers, grid=grid)
            f = np.load(p, mmap_mode="r")
            n_exp = summ["queries"][name]
            if len(f) != n_exp or len(f) != len(q["t"]):
                raise RuntimeError(f"{name}: {len(f)} rows, manifest {n_exp}")
            bad = int((~np.isfinite(np.asarray(f))).any(1).sum())
            if bad:
                raise FloatingPointError(f"{name}: {bad} non-finite rows")
            counts[name] = int(len(f))
            outs.append(p)
        rep = S.write("e2_report.json", {"counts": counts, "extract_batch": b, "workers": workers,
                                         "sealed": [str(feature_path(P["features"], n)) for n in
                                                    ("FI_G0", "FI_G1", "FI_G2", "FI_G3", "MAP", "H2f")]})
        S.state.finish("E2", "TECH_PASS", outs + [rep], note="query counts match manifests")
        progress.log("E2 TECH_PASS")


if __name__ == "__main__":
    main()
