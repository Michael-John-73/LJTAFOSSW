"""Terminal-visible progress: every stage prints to stdout (the VS Code terminal, mirrored
to logs/<run_id>.console.log) and mirrors a machine-readable progress.json.

Bars show elapsed, remaining, the current clock time and the expected finish time.
Every bar step polls state/control.json; {"pause": true} blocks the loop until
{"pause": false} (stages/control.py pause|resume). Paused time is excluded from rates/ETA.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator, TypeVar

from tqdm import tqdm

T = TypeVar("T")
_PROGRESS_FILE: Path | None = None
_LOG_FILE: Path | None = None
_CONTROL_FILE: Path | None = None
_STAGE = "-"
_BOUNDARY: Callable[[], None] | None = None
_GPU_DISPLAY: dict[str, str] | None = None
_ACTIVE: list = []  # open bars/counters, shifted together after a pause
_ctl = {"checked": 0.0, "mtime": None, "pause": False}

BAR_FORMAT = ("{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
              "[경과 {elapsed} | 남음 {remaining} | {rate_fmt}] 현재 {now} → 완료 {end}{gpu}")


def _sample_gpu(display: dict[str, str], executable: str) -> None:
    args = [executable, "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]
    while _GPU_DISPLAY is display:
        try:
            result = subprocess.run(args, capture_output=True, text=True, timeout=5, check=True,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            used, vram, total = (int(x.strip()) for x in result.stdout.splitlines()[0].split(","))
            display["label"] = f" | GPU {used}% | VRAM {vram}/{total} MiB ({vram / total:.0%})"
        except (OSError, subprocess.SubprocessError, IndexError, ValueError, ZeroDivisionError):
            display["label"] = " | GPU/VRAM --"
        time.sleep(10)


def init(stage: str, log_dir: Path | str | None, control: Path | str | None = None,
         *, boundary: Callable[[], None] | None = None) -> None:
    global _PROGRESS_FILE, _LOG_FILE, _CONTROL_FILE, _STAGE, _BOUNDARY, _GPU_DISPLAY
    _STAGE = stage
    _BOUNDARY = boundary
    _GPU_DISPLAY = None
    if boundary is not None:
        _GPU_DISPLAY = {"label": " | GPU/VRAM --"}
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            threading.Thread(target=_sample_gpu, args=(_GPU_DISPLAY, nvidia_smi), daemon=True).start()
    _PROGRESS_FILE = _LOG_FILE = None
    _CONTROL_FILE = Path(control) if control is not None else None
    _ctl.update(checked=0.0, mtime=None, pause=False)
    if log_dir is not None:
        d = Path(log_dir)
        d.mkdir(parents=True, exist_ok=True)
        _PROGRESS_FILE = d / f"{stage}.progress.json"
        _LOG_FILE = d / f"{stage}.events.log"


class _Tee:
    def __init__(self, stream, fh):
        self._s, self._f = stream, fh

    def write(self, s):
        n = self._s.write(s)
        self._f.write(s)
        return n

    def flush(self):
        self._s.flush()
        self._f.flush()

    def __getattr__(self, a):
        return getattr(self._s, a)


def tee_console(path: Path | str) -> None:
    """Mirror stdout/stderr (bars, logs, tracebacks) into a run log file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, fh)
    sys.stderr = _Tee(sys.stderr, fh)


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{_STAGE}] {msg}"
    print(line, flush=True)
    if _LOG_FILE is not None:
        with _LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


# ------------------------------------------------------------------ pause control
def _pause_requested() -> bool:
    if _CONTROL_FILE is None:
        return False
    now = time.time()
    if now - _ctl["checked"] < 1.0:
        return _ctl["pause"]
    _ctl["checked"] = now
    try:
        m = _CONTROL_FILE.stat().st_mtime_ns
    except FileNotFoundError:
        _ctl.update(mtime=None, pause=False)
        return False
    if m != _ctl["mtime"]:
        try:
            _ctl["pause"] = bool(json.loads(_CONTROL_FILE.read_text(encoding="utf-8")).get("pause", False))
            _ctl["mtime"] = m
        except (ValueError, OSError):
            pass  # file being written; read again on the next poll
    return _ctl["pause"]


def checkpoint() -> None:
    """Block here while state/control.json says pause; resumes when it says otherwise."""
    if not _pause_requested():
        return
    t = time.time()
    for o in _ACTIVE:
        o.write_progress(paused=True)
    log("일시정지 — 현재 단계의 다음 반복 전에 멈춤 (재개: 'PRC 재개' 작업)")
    while _pause_requested():
        if _BOUNDARY is not None:
            _BOUNDARY()
        time.sleep(1.0)
    d = time.time() - t
    for o in _ACTIVE:
        o.shift(d)
    log(f"재개 — {d / 60:.1f}분 정지 (경과·남은 시간에서 제외)")


# ------------------------------------------------------------------ bars
class _Bar(tqdm):
    @property
    def format_dict(self):
        d = super().format_dict
        now = time.time()
        rate = d.get("rate")
        if rate is None and d.get("elapsed"):
            rate = (d["n"] - d.get("initial", 0)) / d["elapsed"]
        total = d.get("total")
        d["gpu"] = _GPU_DISPLAY["label"] if _GPU_DISPLAY is not None else ""
        d["now"] = time.strftime("%H:%M:%S", time.localtime(now))
        d["end"] = (time.strftime("%m-%d %H:%M", time.localtime(now + (total - d["n"]) / rate))
                    if total and rate else "--")
        return d


class _Tracker:
    def __init__(self, desc: str, total: int | None, unit: str, every_s: float, it=None):
        self.desc, self.total, self.every = desc, total, every_s
        self.n, self.t0, self.last = 0, time.time(), 0.0
        self.pb = _Bar(it, total=total, desc=f"[{_STAGE}] {desc}", unit=unit, file=sys.stdout,
                       mininterval=1.0, ascii=True, dynamic_ncols=True, bar_format=BAR_FORMAT)
        _ACTIVE.append(self)

    def shift(self, d: float) -> None:
        self.t0 += d
        self.pb.start_t += d
        self.pb.last_print_t += d
        self.write_progress()

    def tick(self) -> None:
        if time.time() - self.last >= self.every:
            self.last = time.time()
            self.write_progress()

    def write_progress(self, paused: bool = False) -> None:
        if _PROGRESS_FILE is None:
            return
        now = time.time()
        el = now - self.t0
        rate = self.n / el if el > 0 else 0.0
        eta = (self.total - self.n) / rate if (self.total and rate > 0) else None
        tmp = _PROGRESS_FILE.with_suffix(".tmp")
        text = json.dumps({
            "stage": _STAGE, "task": self.desc, "done": self.n, "total": self.total,
            "elapsed_s": round(el, 1), "rate_per_s": round(rate, 3),
            "eta_s": None if eta is None else round(eta, 1),
            "finish_at": None if eta is None else time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now + eta)),
            "paused": paused, "pid": os.getpid(), "updated": time.strftime("%Y-%m-%d %H:%M:%S")},
            ensure_ascii=False)
        # Monitoring output only: on Windows a reader (status task, antivirus) can hold the file
        # briefly, so retry and then skip this update rather than abort the stage.
        for i in range(10):
            try:
                tmp.write_text(text, encoding="utf-8")
                os.replace(tmp, _PROGRESS_FILE)
                return
            except PermissionError:
                time.sleep(0.05 * (i + 1))

    def finish(self, log_done: bool = True) -> None:
        self.write_progress()
        self.pb.close()
        if self in _ACTIVE:
            _ACTIVE.remove(self)
        if log_done:
            log(f"{self.desc}: {self.n}/{self.total} done in {time.time() - self.t0:.1f}s")


def bar(it: Iterable[T], total: int | None = None, desc: str = "", unit: str = "it",
        every_s: float = 10.0) -> Iterator[T]:
    """tqdm progress bar on stdout plus periodic progress.json and log lines."""
    if total is None and hasattr(it, "__len__"):
        total = len(it)  # type: ignore[arg-type]
    tr = _Tracker(desc, total, unit, every_s, it)
    ok = False
    try:
        for x in tr.pb:
            checkpoint()
            yield x
            tr.n += 1
            tr.tick()
        ok = True
    finally:
        tr.finish(log_done=ok)


class Counter:
    """Manual progress for loops advanced by variable amounts (e.g. batches)."""

    def __init__(self, total: int, desc: str, unit: str = "img", every_s: float = 10.0):
        self._tr = _Tracker(desc, total, unit, every_s)
        self.total, self.desc = total, desc

    @property
    def n(self) -> int:
        return self._tr.n

    def update(self, k: int) -> None:
        self._tr.n += k
        self._tr.pb.update(k)
        self._tr.tick()
        checkpoint()

    def close(self) -> None:
        self._tr.finish()
