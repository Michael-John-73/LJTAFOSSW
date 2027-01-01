"""FI3 entry point. Every data-producing operation requires an explicit stage."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
from pathlib import Path
import argparse
import os
import sys
import time

sys.dont_write_bytecode = True
from study import (OUT, LOCK, progress, checked, need, now, write_json, read_json,
                   validate_archive, historical_index, DESIGN)
from generation import (PLAN, SEAL, MANIFEST, get_plan, generate, plan, Run, legacy,
                        engine)
from decisions import lock, locked_settings, predict, PRED_INDEX
from analysis_fi3 import score, RESULT, REPORT, FINAL
import torch

STEPS = ("plan","lock","latents","decode","features","seal","predict","score")


@contextmanager
def single_writer():
    import msvcrt
    with (OUT/"writer.lock").open("a+b") as fh:
        fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as err:
            raise RuntimeError("Another FI3 operation is active") from err
        try:
            yield
        finally:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def keep_awake():
    # Keep the system awake only while this run is active. Allow display sleep.
    if os.name != "nt":
        yield
        return
    request = ctypes.windll.kernel32.SetThreadExecutionState
    request.argtypes = [ctypes.c_uint32]
    request.restype = ctypes.c_uint32
    active = request(0x80000001)
    if not active:
        print("Warning: Windows did not accept the temporary wake request.", flush=True)
    try:
        yield
    finally:
        if active:
            request(0x80000000)


def set_cache(shared):
    os.environ["HF_HOME"] = str(shared/"hf_cache")
    os.environ["TORCH_HOME"] = str(shared/"torch_cache")
    # Restrict cached weights to local files. The official perceptual loss may
    # request an uncached torchvision model via torch.hub on its first import.
    def offline(*args, **kwargs):
        raise RuntimeError("Missing local torch cache. FI3 downloads are disabled.")
    torch.hub.download_url_to_file = offline


def ready(run, stage):
    if stage == "plan":
        return MANIFEST.exists()
    if stage == "lock":
        return (OUT/"lock_receipt.json").exists()
    if stage == "seal":
        return SEAL.exists()
    if stage == "predict":
        return PRED_INDEX.exists()
    if stage == "score":
        return FINAL.exists()
    return engine._parts(run).get(stage, {}).get("status") == "COMPLETE"


def dispatch(run, args, stage):
    if stage == "plan":
        need(args.captions, "Supply one or more approved English WIT v1 manifests to plan")
        validate_archive(historical_index())
        set_cache(args.data_root.resolve())
        plan(run, legacy(args.data_root), args)
        return
    p = get_plan(run)
    lg = legacy(p["data_root"])
    set_cache(Path(p["data_root"]))
    need(torch.cuda.is_available(), "CUDA required, no CPU fallback")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    if stage == "lock":
        lock(run, lg, p)
        return
    rules = locked_settings(lg, p)
    if stage == "predict":
        predict(run, lg, rules)
    elif stage == "score":
        score(run, rules)
    else:
        generate(run, lg, p, stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=(*STEPS, "all"))
    parser.add_argument("--captions", nargs="+", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("FI3_DATA_ROOT", "assets")))
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.step != "plan" and not args.confirm:
        parser.error("The requested operation requires --confirm")
    if args.captions and args.step not in ("plan","all"):
        parser.error("Only plan accepts fresh inputs")
    if args.captions and MANIFEST.exists():
        parser.error("The source set is frozen. Omit --captions to resume.")
    OUT.mkdir(parents=True, exist_ok=True)
    need(OUT.resolve() == OUT, "Unexpected result directory link")
    with single_writer(), keep_awake():
        if FINAL.exists():
            completed = read_json(FINAL)
            checked(RESULT, completed["results"])
            checked(REPORT, completed["report"])
            print("Already complete", completed["expanded"], REPORT)
            return
        run = Run()
        start = time.monotonic()
        print("Start", now(), "| results", OUT, flush=True)
        stage = args.step
        try:
            for stage in (STEPS if args.step == "all" else (args.step,)):
                if args.step == "all" and ready(run, stage):
                    print("Already recorded", stage, flush=True)
                    continue
                num = STEPS.index(stage)+1
                print(f"[{num}/{len(STEPS)}] {stage} start {now()}", flush=True)
                progress.init("fi3_"+stage, OUT/"logs", boundary=lambda: None)
                write_json(OUT/"status.json", dict(state="RUNNING", stage=stage, updated=now()))
                dispatch(run, args, stage)
                progress.init("fi3_idle", None)
                need(ready(run, stage), f"Missing completion receipt for {stage}")
                write_json(OUT/"status.json", dict(state="COMPLETE" if FINAL.exists() else "STAGE_COMPLETE",
                           stage=stage, updated=now(), elapsed_s=round(time.monotonic()-start,1)))
                print(f"[{num}/{len(STEPS)}] {stage} complete {now()}", flush=True)
        except BaseException as err:
            write_json(OUT/"status.json", dict(state="INTERRUPTED" if isinstance(err, KeyboardInterrupt)
                       else "BLOCKED", stage=stage, updated=now(), error=f"{type(err).__name__}: {err}"))
            raise
        finally:
            print(f"End {now()} | elapsed {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
