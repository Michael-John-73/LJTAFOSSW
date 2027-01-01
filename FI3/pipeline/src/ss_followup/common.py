"""Run layout, stage status, hashing, derived seeds, tagged-infinity JSON and split access.

Stage status: PLANNED / BLOCKED / COMPLETE (spec §6). A stage that fails or stops early stays
PLANNED; only a finished stage writes COMPLETE with the sha256 of every output. Duplicate keys,
label leakage, lock mismatch and missing splits raise `Blocked` -> status BLOCKED.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prc_ss import progress  # noqa: E402
from prc_ss import state as old_state  # noqa: E402  (run_lock / sha256_file only; old state untouched)

DEFAULT_ROOT = str(SRC.parent)
CONFIG_PATH = SRC / "configs" / "followup.json"
SUBDIRS = ("protocol", "historical", "dev", "data", "calibration", "lock", "evaluation", "h2", "report",
           "alt", "logs", "state")
STAGE_STATUS = ("PLANNED", "BLOCKED", "COMPLETE")
HYP_STATUS = ("SUPPORTED", "OPPOSITE", "INCONCLUSIVE", "NOT_ESTIMATED")
STAGES = ("design", "historical", "dev-controls", "plan-data", "make-data", "calibrate", "lock", "score",
          "fit-explainer", "lock-explainer", "score-h2", "report", "alt-c3r", "alt-c45r")


class Blocked(RuntimeError):
    """The stage cannot proceed (missing input/split, duplicate key, leakage, lock mismatch)."""


def load_cfg() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ JSON (tagged infinities)
def _enc(o):
    if isinstance(o, dict):
        return {str(k): _enc(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_enc(v) for v in o]
    if isinstance(o, np.ndarray):
        return _enc(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        x = float(o)
        if math.isnan(x):
            return None  # NA
        if math.isinf(x):
            return {"__float__": "+inf" if x > 0 else "-inf"}
        return x
    if isinstance(o, Path):
        return str(o)
    return o


def _dec(d: dict):
    if set(d) == {"__float__"}:
        return float("inf") if d["__float__"] == "+inf" else float("-inf")
    return d


def dumps(o) -> str:
    return json.dumps(_enc(o), indent=2, ensure_ascii=False, allow_nan=False)


def loads(text: str):
    return json.loads(text, object_hook=_dec)


def read_json(p: Path | str):
    return loads(Path(p).read_text(encoding="utf-8"))


def _replace(tmp: Path, p: Path, tries: int = 10) -> None:
    for i in range(tries):
        try:
            os.replace(tmp, p)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.1 * (i + 1))


def write_json(p: Path | str, o) -> Path:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(dumps(o), encoding="utf-8")
    _replace(tmp, p)
    return p


def save_npz(p: Path | str, **arrays) -> Path:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp.npz")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **{k: np.asarray(v) for k, v in arrays.items()})
    _replace(tmp, p)
    return p


def load_npz(p: Path | str) -> dict:
    with np.load(p, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def write_text(p: Path | str, text: str) -> Path:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    _replace(tmp, p)
    return p


# ------------------------------------------------------------------ hashing / seeds
def sha256_file(p: Path | str) -> str:
    return old_state.sha256_file(p)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_json(o) -> str:
    return sha256_bytes(json.dumps(_enc(o), sort_keys=True, ensure_ascii=False).encode())


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return sha256_bytes(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())


def _h(parts) -> bytes:
    return hashlib.sha256("|".join(str(x) for x in parts).encode()).digest()


def derived_seed(*parts) -> int:
    """Per-pair / per-block seed from SHA-256 of a string; independent of batch size."""
    return int.from_bytes(_h(parts)[:8], "big") & (2 ** 63 - 1)


def u01(*parts) -> float:
    return int.from_bytes(_h(parts)[:8], "big") / 2 ** 64


def hash_mod(m: int, *parts) -> int:
    return int.from_bytes(_h(parts)[:8], "big") % int(m)


def code_hashes() -> dict:
    out = {}
    for pkg in ("ss_followup", "prc_ss"):
        for p in sorted((SRC / pkg).glob("*.py")):
            out[f"{pkg}/{p.name}"] = sha256_file(p)
    out["configs/followup.json"] = sha256_file(CONFIG_PATH)
    return out


# ------------------------------------------------------------------ run
class Run:
    def __init__(self, project_root: str, run_id: str | None, protocol: str | None = None):
        self.cfg = load_cfg()
        self.root = Path(project_root)
        self.run_id = run_id or self.cfg["default_run_id"]
        self.dir = self.root / "work_followup" / self.run_id
        self.protocol_path = Path(protocol) if protocol else self.dir / "protocol" / "protocol.json"
        self.status_path = self.dir / "status.json"
        self.control_path = self.dir / "state" / "control.json"
        self._protocol: dict | None = None

    def d(self, sub: str) -> Path:
        p = self.dir / sub
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ---- status
    def statuses(self) -> dict:
        if not self.status_path.exists():
            return {"run_id": self.run_id, "stages": {s: {"status": "PLANNED"} for s in STAGES}}
        return read_json(self.status_path)

    def status(self, stage: str) -> str:
        return self.statuses()["stages"].get(stage, {}).get("status", "PLANNED")

    def set_status(self, stage: str, status: str, outputs: list | tuple = (), note: str = "",
                   **extra) -> None:
        assert status in STAGE_STATUS, status
        s = self.statuses()
        rec = {"status": status, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note,
               "outputs": {str(p): sha256_file(p) for p in outputs if Path(p).is_file()}}
        rec.update(extra)
        s["stages"][stage] = rec
        write_json(self.status_path, s)

    def require(self, *stages: str) -> None:
        for st in stages:
            if self.status(st) != "COMPLETE":
                raise Blocked(f"prerequisite stage '{st}' is {self.status(st)}")
            self.verify_outputs(st)

    def verify_outputs(self, stage: str) -> None:
        rec = self.statuses()["stages"].get(stage, {})
        for p, h in rec.get("outputs", {}).items():
            if not Path(p).exists() or sha256_file(p) != h:
                raise Blocked(f"output of '{stage}' changed or missing after COMPLETE: {p}")

    # ---- protocol
    def protocol(self) -> dict:
        if self._protocol is None:
            if not self.protocol_path.exists():
                raise Blocked(f"protocol missing: {self.protocol_path} (run 'design' first)")
            rec = self.statuses()["stages"].get("design", {})
            want = rec.get("protocol_sha")
            if want and sha256_file(self.protocol_path) != want:
                raise Blocked("protocol.json changed after design; a new run_id is required")
            self._protocol = read_json(self.protocol_path)
        return self._protocol

    # ---- split access control (spec §6: split access table lives in the new run)
    def access(self, split: str, stage: str, purpose: str) -> None:
        table = self.protocol()["split_access"]
        if split not in table:
            raise Blocked(f"split {split} not in the protocol access table")
        rule = table[split]["stages"]
        if stage not in rule:
            raise Blocked(f"stage '{stage}' may not read split {split} (allowed: {list(rule)})")
        need = rule[stage]
        if need and not (self.dir / "lock" / need).exists():
            raise Blocked(f"{split} is sealed for '{stage}' until lock/{need} exists")
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "split": split, "stage": stage, "purpose": purpose,
               "pid": os.getpid()}
        with open(self.d("state") / "access_log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


@contextlib.contextmanager
def stage(run: Run, name: str, description: str, requires: tuple = (), *, boundary=None) -> Iterator[Run]:
    """Progress/log/pause setup, single-writer lock, prerequisite gate, BLOCKED handling."""
    run.d("logs")
    progress.init(f"FU.{name}", run.d("logs"), control=run.control_path, boundary=boundary)
    progress.tee_console(run.dir / "logs" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.console.log")
    progress.log(f"==== follow-up {run.run_id} · {name}: {description}")
    with old_state.run_lock(run.d("state"), name):
        try:
            run.require(*requires)
            yield run
        except Blocked as e:
            run.set_status(name, "BLOCKED", note=str(e))
            progress.log(f"BLOCKED: {e}")
            raise SystemExit(2)
        except BaseException as e:  # noqa: BLE001
            if run.status(name) != "COMPLETE":
                prev = run.statuses()["stages"].get(name, {})
                if prev.get("status") != "BLOCKED":
                    run.set_status(name, "PLANNED", note=f"stopped: {e!r}")
            raise


def rate(k: int, n: int) -> float | None:
    return None if n == 0 else k / n
