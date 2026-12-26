from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prc_ss import config, progress, state as st


def env_info() -> dict:
    info = {"python": sys.version, "platform": platform.platform(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32)
    except Exception as e:
        info["torch_error"] = repr(e)
    with contextlib.suppress(Exception):
        info["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                            text=True, timeout=120).stdout.splitlines()
    return info


class Stage:

    def __init__(self, stage: str, part: str | None = None, description: str = ""):
        self.stage, self.part = stage, part
        self.cfg = config.load()
        self.chash = config.config_hash(self.cfg)
        P = self.cfg["paths"]
        self.state = st.State(P["state"], self.cfg["study_id"], self.cfg["protocol_version"])
        self.run_id = f"{stage}{'_' + part if part else ''}_{time.strftime('%Y%m%d_%H%M%S')}"
        self.run_dir = Path(P["runs"]) / self.run_id
        self.description = description
        self._lock = None

    def __enter__(self) -> "Stage":
        P = self.cfg["paths"]
        progress.init(self.stage if not self.part else f"{self.stage}.{self.part}", P["logs"],
                      control=Path(P["state"]) / "control.json")
        progress.tee_console(Path(P["logs"]) / f"{self.run_id}.console.log")
        progress.log(f"==== {self.run_id}: {self.description}")
        self.state.require(self.stage, self.chash)
        self._lock = st.run_lock(P["state"], self.stage)
        self._lock.__enter__()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.write("resolved_config.json", self.cfg)
        self.write("environment.json", env_info())
        self.write("run_manifest.json", {"run_id": self.run_id, "stage": self.stage, "part": self.part,
                                         "config_hash": self.chash, "pid": os.getpid(),
                                         "argv": sys.argv})
        self.write("status.json", {"status": "RUNNING"})
        self.state.start(self.stage, self.part)
        return self

    def write(self, name: str, obj) -> Path:
        p = self.run_dir / name
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")
        return p

    def issue(self, text: str) -> None:
        with (self.run_dir / "issues_and_changes.md").open("a", encoding="utf-8") as f:
            f.write(f"- {time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        progress.log(f"ISSUE: {text}")

    def __exit__(self, et, ev, tb):
        if et is not None:
            self.write("status.json", {"status": "FAIL", "error": repr(ev)})
            r = self.state.s["stage_results"][self.stage]
            if r["status"] == "RUNNING":
                r["status"] = "FAIL"
                r["note"] = repr(ev)
                self.state.save()
            progress.log(f"FAILED: {ev!r}")
        else:
            self.write("status.json", {"status": self.state.status(self.stage)})
        if self._lock is not None:
            self._lock.__exit__(et, ev, tb)
        return False


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return repr(o)


def args(parts: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    if parts:
        ap.add_argument("--part", choices=parts, required=True)
    return ap.parse_args()


def load_q(cfg: dict, name: str) -> dict:
    with np.load(Path(cfg["paths"]["manifests"]) / f"queries_{name}.npz") as d:
        return {k: d[k] for k in d.files}


def keys_pm(cfg: dict, device):
    import torch
    k = np.load(Path(cfg["paths"]["manifests"]) / "keys.npy")[: cfg["keys"]["registered"]]
    return torch.from_numpy(k.astype(np.float32) * 2 - 1).to(device)


def models_dir(cfg: dict) -> Path:
    d = Path(cfg["paths"]["root"]) / "models_judges"
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_dir(cfg: dict) -> Path:
    d = Path(cfg["paths"]["root"]) / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d
