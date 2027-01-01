"""VRAM-aware micro-batch selection for the local RTX 5080 (16 GB).

The largest candidate whose measured peak stays within the budget is used.
Budget = vram_fraction * total - memory held by other processes, so a GPU shared
with another job is respected. Results are written to batch_profile.json.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Callable

from . import progress


def _torch():
    import torch
    return torch


def budget_bytes(fraction: float) -> tuple[int, dict]:
    torch = _torch()
    free, total = torch.cuda.mem_get_info()
    own = torch.cuda.memory_reserved()
    others = max(0, total - free - own)
    b = int(fraction * total) - others
    return b, {"total_gb": total / 2**30, "free_gb": free / 2**30,
               "others_gb": others / 2**30, "budget_gb": b / 2**30}


def pick_batch(name: str, step: Callable[[int], None], candidates: list[int], fraction: float,
               profile_path: Path | str, max_batch: int | None = None) -> int:
    """Run `step(b)` for increasing b; keep the largest b within the VRAM budget."""
    torch = _torch()
    if not torch.cuda.is_available():
        raise RuntimeError(f"{name}: CUDA is required; CPU fallback is disabled")
    budget, info = budget_bytes(fraction)
    progress.log(f"[batch] {name}: budget {info['budget_gb']:.2f} GB "
                 f"(total {info['total_gb']:.1f}, other processes {info['others_gb']:.1f})")
    rows, best = [], None
    for b in candidates:
        if max_batch is not None and b > max_batch:
            break
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            step(b)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            rows.append({"batch": b, "oom": True})
            progress.log(f"[batch] {name}: b={b} OOM")
            break
        dt = time.time() - t0
        peak_a = torch.cuda.max_memory_allocated()
        peak_r = torch.cuda.max_memory_reserved()
        ok = peak_r <= budget
        rows.append({"batch": b, "peak_alloc_gb": peak_a / 2**30, "peak_reserved_gb": peak_r / 2**30,
                     "sec": dt, "items_per_s": b / dt if dt > 0 else None, "within_budget": ok})
        progress.log(f"[batch] {name}: b={b} peak {peak_r / 2**30:.2f} GB "
                     f"{b / dt if dt > 0 else 0:.1f}/s {'OK' if ok else 'OVER'}")
        if not ok:
            break
        best = b
    gc.collect()
    torch.cuda.empty_cache()
    if best is None:
        raise RuntimeError(f"{name}: even batch {candidates[0]} exceeds the VRAM budget")
    p = Path(profile_path)
    prof = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    prof[name] = {"chosen": best, "budget": info, "trials": rows,
                  "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(prof, indent=2), encoding="utf-8")
    progress.log(f"[batch] {name}: chosen micro-batch {best}")
    return best


def cached_batch(name: str, profile_path: Path | str) -> int | None:
    p = Path(profile_path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get(name, {}).get("chosen")
