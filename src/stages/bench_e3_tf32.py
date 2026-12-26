from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from _common import SRC

from prc_ss import config, judges, progress, train as trn


def main() -> None:
    import torch
    cfg = config.load()
    P = cfg["paths"]
    progress.init("BENCH", P["logs"], control=Path(P["state"]) / "control.json")
    dev = torch.device("cuda")
    jcfg = cfg["judges"]
    keys = np.load(Path(P["manifests"]) / "keys.npy")
    K = torch.tensor(keys[: cfg["keys"]["registered"]], device=dev).float() * 2 - 1
    rng = np.random.default_rng(0)
    fake = {"id1": rng.integers(0, 1024, 4800), "id2": rng.integers(-1, 1024, 4800),
            "w1": rng.random(4800).astype(np.float32)}
    data = trn.BankData(rng.standard_normal((4800, 48)).astype(np.float32), fake, K, jcfg["candidates_L"], dev)
    sched = rng.integers(0, 4800, (20, 4, 12))
    params, secs = {}, {}
    for name in progress.bar(["fp32_1", "fp32_2", "tf32"], desc="E3 TF32 판정", unit="run"):
        torch.backends.cuda.matmul.allow_tf32 = name == "tf32"
        torch.manual_seed(0)
        jm = judges.build("J", jcfg).to(dev)
        torch.cuda.synchronize()
        t = time.time()
        trn.train(jm, "fomaml", data, sched, jcfg["fomaml"], jcfg["ratio_loss_weight"], log_every=10)
        torch.cuda.synchronize()
        secs[name] = (time.time() - t) / 20
        params[name] = torch.cat([q.detach().flatten() for q in jm.parameters()])
    torch.backends.cuda.matmul.allow_tf32 = False
    rep = {"fp32_repeat_max_abs_diff": float((params["fp32_1"] - params["fp32_2"]).abs().max()),
           "tf32_vs_fp32_max_abs_diff": float((params["tf32"] - params["fp32_1"]).abs().max()),
           "step_s": secs}
    rep["tf32_within_fp32_repeat"] = rep["tf32_vs_fp32_max_abs_diff"] <= rep["fp32_repeat_max_abs_diff"]
    out = Path(P["runs"]) / f"BENCH_e3_tf32_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    progress.log(json.dumps(rep))


if __name__ == "__main__":
    main()
