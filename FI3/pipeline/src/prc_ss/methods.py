"""The nine methods and their 23 configurations (기여도 §4, §11): learned judges x seeds
plus the two seedless rules. Loading and prediction are shared by E4, E5 and E6."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import judges
from . import train as trn

RULES = ["R_corr", "R_LS"]


def configs(cfg: dict) -> list[tuple[str, int | None]]:
    return [(m, s) for m in judges.LEARNED for s in cfg["seeds"]["judges"]] + [(r, None) for r in RULES]


def cid(method: str, seed: int | None) -> str:
    return method if seed is None else f"{method}_s{seed}"


class Loader:
    def __init__(self, cfg: dict, models_dir: Path, device):
        self.cfg, self.md, self.dev = cfg, Path(models_dir), device
        cap = json.loads((self.md / "capacity.json").read_text(encoding="utf-8"))
        self.widths = {"I_cap": cap["I_cap"]["width"], "J_sep": cap["J_sep"]["width"]}
        self.capacity = cap
        self.lam = json.loads((self.md / "rls_lambda.json").read_text(encoding="utf-8"))["lambda"]

    def get(self, method: str, seed: int | None):
        if method in RULES:
            return method
        m = judges.build(method, self.cfg["judges"], self.widths).to(self.dev).eval()
        m.load_state_dict(torch.load(self.md / f"{method}_s{seed}.pt", map_location=self.dev))
        return m

    def predict(self, method: str, seed: int | None, f: np.ndarray, K: torch.Tensor, batch: int,
                desc: str) -> dict:
        obj = self.get(method, seed)
        out = trn.predict(obj, np.asarray(f), K, self.cfg["judges"]["candidates_L"], self.dev, batch,
                          lam=self.lam if method == "R_LS" else None, desc=desc)
        if method == "R_corr":
            out["cand"] = None  # R_corr ranks all 1,024 keys: no candidate miss (기여도 §8)
        del obj
        return out
