"""Read-only adapter over the finished E0–E6 run (work/).

Never calls prc_ss.extract.load_features or prc_ss.state.State methods that write: those
record access in the old run's state. Files are opened with np.load / read_text only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .common import Blocked, sha256_file

GROUPS = ("G0", "G1", "G2", "G3")


class Legacy:
    def __init__(self):
        from prc_ss import config
        self.cfg = config.load()
        P = self.cfg["paths"]
        self.root = Path(P["root"])
        self.man = Path(P["manifests"])
        self.feat = Path(P["features"])
        self.md = self.root / "models_judges"
        self.res = self.root / "results"
        self.pred = self.res / "predictions"
        self.M = self.cfg["keys"]["registered"]
        self.L = self.cfg["judges"]["candidates_L"]
        self.seeds = list(self.cfg["seeds"]["judges"])
        self.s0 = self.cfg["seeds"]["primary_judge_seed"]

    # ---- paths
    def q_path(self, name: str) -> Path:
        return self.man / f"queries_{name}.npz"

    def f_path(self, name: str) -> Path:
        from prc_ss.extract import feature_path
        return feature_path(str(self.feat), name)

    def need(self, *paths: Path) -> None:
        miss = [str(p) for p in paths if not Path(p).exists()]
        if miss:
            raise Blocked(f"old-run input missing: {miss}")

    # ---- arrays
    def keys01(self) -> np.ndarray:
        self.need(self.man / "keys.npy")
        return np.load(self.man / "keys.npy")

    def K_pm(self, device):
        import torch
        k = self.keys01()[: self.M]
        return torch.as_tensor(k, dtype=torch.float32, device=device).mul_(2).sub_(1)

    def q(self, name: str) -> dict:
        self.need(self.q_path(name))
        with np.load(self.q_path(name)) as d:
            return {k: d[k] for k in d.files}

    def f(self, name: str, mmap: bool = True) -> np.ndarray:
        p = self.f_path(name)
        self.need(p)
        done = p.with_suffix(".done.npy")
        if done.exists() and not np.load(done).all():
            raise Blocked(f"old feature file incomplete: {p}")
        return np.load(p, mmap_mode="r" if mmap else None)

    def assignment(self) -> dict:
        self.need(self.man / "assignment.npz")
        with np.load(self.man / "assignment.npz") as d:
            return {k: d[k] for k in d.files}

    def latents_meta(self) -> list[dict]:
        return json.loads((self.man / "latents.json").read_text(encoding="utf-8"))

    def e0_prompts(self) -> list[dict]:
        p = self.man / "e0_prompts.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []

    # ---- models / calibration records
    def json(self, name: str) -> dict:
        p = self.md / name
        self.need(p)
        return json.loads(p.read_text(encoding="utf-8"))

    def tau(self) -> dict:
        return self.json("tau.json")

    def capacity(self) -> dict:
        return self.json("capacity.json")

    def cost(self) -> dict:
        return self.json("cost.json")

    def rls_lambda(self) -> float:
        return float(self.json("rls_lambda.json")["lambda"])

    def schedule(self, seed: int) -> np.ndarray | None:
        p = self.md / f"schedule_s{seed}.npy"
        return np.load(p) if p.exists() else None

    def model_info(self, method: str, seed: int) -> dict | None:
        p = self.md / f"{method}_s{seed}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def health(self, method: str, seed: int) -> list[dict] | None:
        p = self.md / f"{method}_s{seed}.health.jsonl"
        if not p.exists():
            return None
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    def loader(self, device):
        from prc_ss import methods
        return methods.Loader(self.cfg, self.md, device)

    def judge_batch(self, default: int = 2048) -> int:
        """Batch measured by the old E3 probe (read only); falls back to `default`."""
        from prc_ss import gpu
        p = Path(self.cfg["paths"]["state"]) / "batch_profile_judges.json"
        return (gpu.cached_batch("judge_predict", p) if p.exists() else None) or default

    def fi_pred(self, cid: str) -> dict:
        p = self.pred / f"FI_{cid}.npz"
        self.need(p)
        with np.load(p) as d:
            return {k: d[k] for k in d.files}

    # ---- hashes for the protocol / input index
    def input_hashes(self) -> dict:
        from prc_ss import config, methods
        files = [self.man / "keys.npy", self.man / "assignment.npz", self.man / "decode_jobs.npy",
                 self.man / "latents.json", self.man / "e0_prompts.json",
                 self.md / "tau.json", self.md / "capacity.json", self.md / "cost.json", self.md / "rls_lambda.json"]
        for g in GROUPS:
            for s in ("DV", "CA", "FI"):
                files += [self.q_path(f"{s}_{g}"), self.f_path(f"{s}_{g}")]
        files += [self.q_path("BANK"), self.f_path("BANK")]
        for m, s in methods.configs(self.cfg):
            if s is not None:
                files.append(self.md / f"{m}_s{s}.pt")
            files.append(self.pred / f"FI_{methods.cid(m, s)}.npz")
        for s in self.seeds:
            files.append(self.md / f"schedule_s{s}.npy")
        out = {"study_config_hash": config.config_hash(self.cfg), "files": {}}
        for p in files:
            out["files"][str(p)] = sha256_file(p) if Path(p).exists() else None
        return out
