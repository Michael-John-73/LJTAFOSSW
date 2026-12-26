"""We refit the joint model from the training bank and the seed-11 schedule without CA2 or FI2 labels."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "replay_outputs" / "refits"
sys.path.insert(0, str(ROOT / "src"))
from prc_ss import cands, judges, train as trn

MASKS = {"sum": (0, 64), "product": (64, 128), "coeff": (128, 130),
         "resid": (130, 131), "sim": (131, 132)}
if sys.argv[1:] == ["--full-only"]:
    MASKS = {"full": (0, 0)}
elif sys.argv[1:] == ["--zero-only"]:
    MASKS = {"zero_inner": (0, 0)}
elif sys.argv[1:]:
    raise ValueError("Use no argument for the five group removals, or --full-only for the reference")
SEED = 11
DEV = torch.device("cuda", 0)


def log(msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with (OUT / ("progress_full.log" if "full" in MASKS else "progress.log")).open("a", encoding="utf8") as f:
        print(line, file=f)


def status():
    data = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"], text=True, timeout=8).strip().split(", ")
    return f"GPU {data[0]}%  VRAM {data[1]}/{data[2]} MiB  PyTorch peak reserved {torch.cuda.max_memory_reserved()/2**20:.0f} MiB"


def batch(bank, row):

    ii = row.reshape(-1)
    p = cands.pack(bank.f[ii], bank.K, bank.L)
    a, b = bank.id1[ii], bank.id2[ii]
    return p, {"id1": a, "id2": b, "w1": bank.w1[ii],
               "target": cands.target_sets(p["idx"], a, b, bank.L)}


def graph_loss(self, p, y, ratio_w, ratio_kind):


    logits, t = self.set_logits(p)
    ce = F.cross_entropy(logits, y["target"], reduction="none")
    pair = y["target"] > self.L
    i = (p["idx"] == y["id1"][:, None]).float().argmax(1)
    j = (p["idx"] == y["id2"][:, None]).float().argmax(1)
    err = (self.ratio_pred(t, p, i, j) - y["w1"]) ** 2
    return ce + ratio_w * torch.where(pair, err, torch.zeros_like(err))


def gradients(model, bank, row, cfg, settings):
    ns, nq, tasks = cfg["support"], cfg["query"], cfg["tasks_per_step"]
    theta = dict(model.named_parameters())
    kw = trn._kw(model, settings)
    accum = {n: torch.zeros_like(p) for n, p in theta.items()}
    for k in range(tasks):
        ps, ys = batch(bank, row[k, :ns])
        ls = trn._call_loss(model, theta, ps, ys, kw).mean()
        gs = trn._grad(ls, list(theta.values()))
        adapted = {n: (p - settings["inner_lr"] * g).detach().requires_grad_(True)
                   for (n, p), g in zip(theta.items(), gs)}
        pq, yq = batch(bank, row[k, ns:ns+nq])
        lq = trn._call_loss(model, adapted, pq, yq, kw).mean()
        for n, g in zip(adapted, trn._grad(lq, list(adapted.values()))):
            accum[n] += g / tasks
    pq, yq = batch(bank, row[:, ns:ns+nq])
    ld = trn._call_loss(model, theta, pq, yq, kw).mean()
    aw = settings["fomaml_adapted_weight"]
    for (n, p), g in zip(theta.items(), trn._grad(ld, list(theta.values()))):
        p.grad = aw * accum[n] + (1 - aw) * g
    return ld.detach()


def refit(name, jc, bank, schedule, original, stream, inputs):
    start = time.perf_counter()
    settings = dict(original["settings_final"])
    if name == "zero_inner":
        settings["inner_lr"] = 0.0
    fc = dict(jc["fomaml"], inner_lr=settings["inner_lr"])
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = judges.build("J", jc).to(DEV).train()
    lo, hi = MASKS[name]
    weight = model.pair[0].weight
    mask = torch.ones(weight.size(1), device=DEV)
    mask[lo:hi] = 0.
    with torch.no_grad():
        weight[:, lo:hi].zero_()
    hook = model.pair[0].register_forward_pre_hook(lambda m, args: (args[0] * mask,))
    model.loss = MethodType(graph_loss, model)
    opt = torch.optim.AdamW(model.parameters(), lr=settings["outer_lr"])
    row = torch.empty_like(schedule[0])
    graph = torch.cuda.CUDAGraph()
    log(f"{name}  pair.0.weight[:, {lo}:{hi}] masked  0/4000  {status()}")
    losses = torch.empty(len(schedule), device=DEV)
    for s in range(len(schedule)):
        row.copy_(schedule[s])
        if s < 3:
            opt.zero_grad(set_to_none=True)
            loss = gradients(model, bank, row, fc, settings)
        else:
            if s == 3:
                opt.zero_grad(set_to_none=True)


                with torch.cuda.graph(graph, stream=stream):
                    loss = gradients(model, bank, row, fc, settings)
            graph.replay()
        losses[s].copy_(loss)
        opt.step()
        n = s + 1
        if n in (3, 50) or n % 250 == 0:
            if not torch.isfinite(losses[:n]).all().item():
                raise ValueError(f"{name}: nonfinite loss by step {n}")
            done = n * 24 // len(schedule)
            bar = "#" * done + "-" * (24 - done)
            log(f"{name:7} [{bar}] {n:4}/4000 {n/40:5.1f}% loss {losses[s].item():.5f}  "
                f"{time.perf_counter()-start:.1f}s  {status()}")
    if weight[:, lo:hi].count_nonzero().item() or not torch.isfinite(torch.cat(
            [p.detach().flatten() for p in model.parameters()])).all().item():
        raise ValueError(f"{name}: invalid weights")
    if any(int(st["step"].item()) != 4000 for st in opt.state.values()):
        raise ValueError(f"{name}: unexpected AdamW step count")
    hook.remove()
    model.eval()
    tmp = OUT / (name + ".pt.tmp")
    torch.save(model.state_dict(), tmp)
    path = OUT / (name + ".pt")
    tmp.replace(path)
    info = dict(method="J", seed=SEED, mode="fomaml", removed_pair_input=(name if hi > lo else None),
                zeroed_columns_half_open=[lo, hi], schedule_sha=original["schedule_sha"],
                settings=settings, fomaml=fc, steps=len(schedule), final_loss=losses[-1].item(),
                train_seconds=time.perf_counter()-start, cuda_graph_gradients=True,
                original_schedule_warmup_steps_included=3,
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32, inputs=inputs,
                device=torch.cuda.get_device_name(0), torch_version=torch.__version__,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (OUT / (name + ".json")).write_text(json.dumps(info, indent=2), encoding="utf8")
    np.save(OUT / (name + "_loss.npy"), losses.cpu().numpy())
    log(f"Saved {path}  {info['train_seconds']:.1f}s")
    trn._WRAPS.pop(id(model), None)


def main():
    from release_io import verify_inputs
    verify_inputs("SHA256SUMS", "FEATURE_SHA256SUMS", "REVIEW_SHA256SUMS", only={
        "src/configs/study.json", "work/models_judges/J_s11.json", "work/models_judges/schedule_s11.npy",
        "work/data/features/open/BANK.npy", "work/data/manifests/queries_BANK.npz",
        "work/data/manifests/keys.npy"
    })
    OUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or "RTX 5080" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Requires RTX 5080 on CUDA device 0")
    torch.cuda.set_device(DEV)
    torch.cuda.set_per_process_memory_fraction(0.14, DEV)
    torch.backends.cuda.matmul.allow_tf32 = False
    log(f"BEGIN {torch.cuda.get_device_name(0)}  {status()}")
    cfg = json.loads((ROOT / "src/configs/study.json").read_text(encoding="utf8"))
    jc = cfg["judges"]
    model_dir = ROOT / "work/models_judges"
    original = json.loads((model_dir / "J_s11.json").read_text(encoding="utf8"))
    sched = np.load(model_dir / "schedule_s11.npy")
    if (original["live_changes"] or original["settings_final"]["ratio_loss"] != "mse"
            or original["seed"] != SEED or jc["fomaml"]["inner_steps"] != 1
            or jc["token_out"] != 64 or sched.shape != (4000, 4, 12)
            or hashlib.sha256(sched.tobytes()).hexdigest() != original["schedule_sha"]):
        raise ValueError("Original J training protocol or schedule mismatch")
    data = ROOT / "work/data"
    files = [data / "features/open/BANK.npy", data / "manifests/queries_BANK.npz",
             data / "manifests/keys.npy"]
    inputs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    with np.load(files[1]) as f:
        q = {key: f[key] for key in ("id1", "id2", "w1")}
    stream = torch.cuda.Stream(device=DEV)
    with torch.cuda.stream(stream):
        keys = cands.keys_pm(torch.as_tensor(np.load(files[2])[:cfg["keys"]["registered"]], device=DEV))
        bank = trn.BankData(np.load(files[0]), q, keys, jc["candidates_L"], DEV)
        schedule = torch.as_tensor(sched, device=DEV)
        for count, name in enumerate(MASKS, start=1):
            log(f"Model {count}/{len(MASKS)}")
            refit(name, jc, bank, schedule, original, stream, inputs)
            stream.synchronize()
            torch.cuda.empty_cache()
    log(f"COMPLETE {len(MASKS)}/{len(MASKS)}  {status()}")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        log("FAILED\n" + traceback.format_exc())
        raise
