"""E3 judge-training settings the user may change while training runs.

Values live in state/live_overrides.json ({"values": {...}}), outside study.json so the
configuration hash is unchanged. stages/control.py writes the file, refuses changes after
LOCK and appends every change to state/changes.jsonl. train.train() polls the file each
step; applied changes are written to the model's health.jsonl and info json.
Defaults (no override) reproduce the protocol exactly.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

FILE = "live_overrides.json"

# key -> (type, check, description)
KEYS = {
    "ratio_loss_weight": (float, lambda v: v >= 0, "J ratio-loss weight (J, J_plain48, J_plain64)"),
    "ratio_loss": (str, lambda v: v in ("mse", "l1"), "J ratio-loss form: mse | l1"),
    "outer_lr": (float, lambda v: v > 0, "AdamW learning rate (all learned judges)"),
    "inner_lr": (float, lambda v: v > 0, "FOMAML inner SGD step size"),
    "fomaml_adapted_weight": (float, lambda v: 0 <= v <= 1,
                              "FOMAML gradient mix: w*adapted-query + (1-w)*direct-query"),
    "plain64_query_weight": (float, lambda v: v > 0, "J_plain64 weight of query samples"),
}
RATIO_KEYS = ("ratio_loss_weight", "ratio_loss")


def defaults(fcfg: dict, ratio_w: float) -> dict:
    return {"ratio_loss_weight": float(ratio_w), "ratio_loss": "mse",
            "outer_lr": float(fcfg["outer_lr"]), "inner_lr": float(fcfg["inner_lr"]),
            "fomaml_adapted_weight": 0.5, "plain64_query_weight": 2.0}


def parse(key: str, raw) -> float | str:
    if key not in KEYS:
        raise ValueError(f"unknown key {key}; allowed: {', '.join(KEYS)}")
    typ, ok, _ = KEYS[key]
    v = typ(raw)
    if not ok(v):
        raise ValueError(f"{key}={v!r} out of range ({KEYS[key][2]})")
    return v


def validate(values: dict) -> dict:
    return {k: parse(k, v) for k, v in values.items()}


def read(state_dir: Path | str) -> dict:
    p = Path(state_dir) / FILE
    if not p.exists():
        return {}
    return validate(json.loads(p.read_text(encoding="utf-8")).get("values", {}))


class Live:
    """Polls the overrides file (at most once per `every_s`); returns the validated values
    when the file changed, else None. An invalid file is reported once and ignored."""

    def __init__(self, state_dir: Path | str, every_s: float = 1.0):
        self.path = Path(state_dir) / FILE
        self.every = every_s
        self._t = 0.0
        self._m: int | None = -1

    def poll(self) -> dict | None:
        now = time.time()
        if now - self._t < self.every:
            return None
        self._t = now
        try:
            m = self.path.stat().st_mtime_ns
        except FileNotFoundError:
            m = None
        if m == self._m:
            return None
        self._m = m
        if m is None:
            return {}
        try:
            return validate(json.loads(self.path.read_text(encoding="utf-8")).get("values", {}))
        except (ValueError, OSError) as e:
            from . import progress
            progress.log(f"live overrides ignored (invalid file): {e}")
            return None
