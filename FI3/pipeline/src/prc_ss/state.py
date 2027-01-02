"""experiment_state.json, stage gating, run lock, data-access and change logs.

There is no force/override path: a stage starts only when every predecessor is
TECH_PASS, its recorded output hashes still match, and required approvals exist.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import socket
import time
from pathlib import Path
from typing import Iterator

STAGES = ["E0", "E1", "E2", "E3", "E4", "LOCK", "E5", "E6"]
STAGE_STATUS = {"PENDING", "RUNNING", "TECH_PASS", "FAIL", "BLOCKED", "NOT_APPLICABLE"}
# 5%p is a reported target (decision D5), not a status: SUPPORTED carries target_met separately.
HYP_STATUS = {"NOT_EVALUATED", "SUPPORTED", "INCONCLUSIVE", "OPPOSITE", "WITHHELD"}
APPROVALS = {"E1": "E0_to_E1"}
# Split -> earliest stage whose code may read labels+features of that split for evaluation.
SPLIT_EVAL_STAGE = {"TR": "E3", "DV": "E3", "CA": "E4", "FI": "E5", "MAP": "E5",
                    "H2d": "E6", "H2f": "E6"}


class GateError(RuntimeError):
    pass


def sha256_file(p: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class State:
    def __init__(self, state_dir: Path | str, study_id: str = "", protocol: str = ""):
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "experiment_state.json"
        if self.path.exists():
            self.s = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.s = {
                "study_id": study_id, "protocol_version": protocol,
                "stage_results": {k: {"status": "PENDING"} for k in STAGES},
                "approvals": {}, "test_accessed": False, "config_hash": None,
                "lock": None,
                "hypotheses": {"H1": "NOT_EVALUATED", "H2": "NOT_EVALUATED"},
                "development_status": "NOT_ASSESSED", "fidelity_status": "HOLD",
                "test_readiness": "NOT_READY",
            }
            self.save()

    # persistence -------------------------------------------------------------
    def save(self) -> None:
        self.s["allowed_next"] = self.allowed_next()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def _append(self, name: str, rec: dict) -> None:
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}
        with (self.dir / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def change(self, what: str, why: str, by: str = "unspecified") -> None:
        self._append("changes.jsonl", {"what": what, "why": why, "by": by})

    # gating ------------------------------------------------------------------
    def status(self, stage: str) -> str:
        return self.s["stage_results"][stage]["status"]

    def allowed_next(self) -> list[str]:
        out = []
        for i, st in enumerate(STAGES):
            if self.s["stage_results"][st]["status"] == "TECH_PASS":
                continue
            if all(self.s["stage_results"][p]["status"] == "TECH_PASS" for p in STAGES[:i]):
                out.append(st)
            break
        return out

    def verify_outputs(self, stage: str) -> None:
        for p, h in self.s["stage_results"][stage].get("outputs", {}).items():
            if not Path(p).exists():
                raise GateError(f"{stage} output missing: {p}")
            if sha256_file(p) != h:
                raise GateError(f"{stage} output changed after pass: {p}")

    def require(self, stage: str, config_hash: str) -> None:
        i = STAGES.index(stage)
        for p in STAGES[:i]:
            if self.status(p) != "TECH_PASS":
                raise GateError(f"{stage} needs {p}=TECH_PASS (now {self.status(p)})")
            self.verify_outputs(p)
        if stage in APPROVALS and APPROVALS[stage] not in self.s["approvals"]:
            raise GateError(f"{stage} needs user approval '{APPROVALS[stage]}' "
                            f"(stages/approve.py, run only on the user's instruction)")
        if self.s["config_hash"] is None:
            self.s["config_hash"] = config_hash
        elif self.s["config_hash"] != config_hash:
            raise GateError("study.json changed after E0 started; record a protocol change "
                            "and restart from E0 instead of continuing")
        if self.s["lock"] is not None and stage in ("E5", "E6"):
            for p, h in self.s["lock"]["hashes"].items():
                if not Path(p).exists() or sha256_file(p) != h:
                    raise GateError(f"locked file changed: {p}")

    def start(self, stage: str, part: str | None = None) -> None:
        r = self.s["stage_results"][stage]
        r["status"] = "RUNNING"
        r.setdefault("parts", {})
        if part:
            r["parts"][part] = "RUNNING"
        r["started"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        r["host"] = socket.gethostname()
        self.save()

    def finish_part(self, stage: str, part: str, outputs: list[Path | str]) -> None:
        r = self.s["stage_results"][stage]
        r.setdefault("parts", {})[part] = "TECH_PASS"
        r.setdefault("outputs", {}).update({str(p): sha256_file(p) for p in outputs})
        r["status"] = "RUNNING"
        self.save()

    def finish(self, stage: str, status: str, outputs: list[Path | str], note: str = "",
               required_parts: list[str] | None = None) -> None:
        assert status in STAGE_STATUS
        r = self.s["stage_results"][stage]
        if status == "TECH_PASS" and required_parts:
            missing = [p for p in required_parts if r.get("parts", {}).get(p) != "TECH_PASS"]
            if missing:
                raise GateError(f"{stage} parts not passed: {missing}")
        r["status"] = status
        r.setdefault("outputs", {}).update({str(p): sha256_file(p) for p in outputs})
        r["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        r["note"] = note
        self.save()

    def approve(self, gate: str, by: str, note: str) -> None:
        self.s["approvals"][gate] = {"by": by, "note": note,
                                     "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self.change(f"approval {gate}", note, by=by)
        self.save()

    def set_lock(self, hashes: dict[str, str]) -> None:
        self.s["lock"] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "hashes": hashes}
        self.save()

    # data access -------------------------------------------------------------
    def access(self, split: str, purpose: str, stage: str) -> None:
        need = SPLIT_EVAL_STAGE[split]
        if STAGES.index(stage) < STAGES.index(need):
            raise GateError(f"{split} evaluation data may not be read in {stage} (from {need})")
        if split in ("FI", "MAP", "H2f") and self.s["lock"] is None:
            raise GateError(f"{split} is sealed until LOCK")
        if split in ("FI", "MAP", "H2f"):
            self.s["test_accessed"] = True
            self.save()
        self._append("data_access.jsonl", {"split": split, "purpose": purpose, "stage": stage})


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":  # os.kill(pid, 0) would terminate the process on Windows
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    return Path(f"/proc/{pid}").exists()


@contextlib.contextmanager
def run_lock(state_dir: Path | str, stage: str) -> Iterator[None]:
    """Single-writer lock so two stage processes never run concurrently."""
    p = Path(state_dir) / "stage.lock"
    if p.exists():
        info = p.read_text(encoding="utf-8")
        pid = int(info.split()[1]) if len(info.split()) > 1 else -1
        if _pid_alive(pid):
            raise GateError(f"another stage is running: {info}")
    p.write_text(f"{stage} {os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S')}", encoding="utf-8")
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            p.unlink()
