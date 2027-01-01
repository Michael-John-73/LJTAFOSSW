"""E2 feature cache: build Y = T(alpha X_a + (1-alpha) X_b) on CPU workers, run the
frozen extractor once per query on GPU, store f(Y) (N,48) float32.

Grid sets (MAP, H2d, H2f) are loaded per pair and expanded to every condition so each
image is read once. Sealed sets (FI_*, MAP, H2f) are written under features/sealed.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import progress, transforms
from .manifests import SPLIT_ORDER

SEALED_PREFIX = ("FI_", "MAP", "H2f")


def image_path(images_root: str, jobs: np.ndarray, job: int, m_registered: int) -> str:
    uid, dec, sp = (int(x) for x in jobs[job])
    d = "D0" if dec < 0 else f"k{dec:04d}"
    return os.path.join(images_root, SPLIT_ORDER[sp], d, f"{uid:06d}.png")


def feature_path(features_root: str, name: str) -> Path:
    sub = "sealed" if name.startswith(SEALED_PREFIX) else "open"
    return Path(features_root) / sub / f"{name}.npy"


class QueryDS(Dataset):
    def __init__(self, q: dict, jobs: np.ndarray, images_root: str, m: int, rows: np.ndarray):
        self.q, self.jobs, self.root, self.m, self.rows = q, jobs, images_root, m, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = int(self.rows[i])
        xa = transforms.load_rgb(image_path(self.root, self.jobs, int(self.q["job_a"][r]), self.m))
        jb = int(self.q["job_b"][r])
        xb = None if jb < 0 else transforms.load_rgb(image_path(self.root, self.jobs, jb, self.m))
        y = transforms.apply(transforms.mix(xa, xb, float(self.q["alpha"][r])), int(self.q["t"][r]))
        return torch.from_numpy(y), r


class GridDS(Dataset):
    """Item = one pair; returns every condition's image for that pair."""

    def __init__(self, q: dict, jobs: np.ndarray, images_root: str, m: int, n_pairs: int,
                 n_cond: int, pairs: np.ndarray):
        self.q, self.jobs, self.root, self.m = q, jobs, images_root, m
        self.np_, self.nc, self.pairs = n_pairs, n_cond, pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        p = int(self.pairs[i])
        rows = np.arange(self.nc) * self.np_ + p
        xa = transforms.load_rgb(image_path(self.root, self.jobs, int(self.q["job_a"][rows[0]]), self.m))
        xb = transforms.load_rgb(image_path(self.root, self.jobs, int(self.q["job_b"][rows[0]]), self.m))
        ys = [transforms.apply(transforms.mix(xa, xb, float(self.q["alpha"][r])), int(self.q["t"][r]))
              for r in rows]
        return torch.from_numpy(np.stack(ys)), torch.from_numpy(rows)


def _collate_grid(batch):
    return torch.cat([b[0] for b in batch]), torch.cat([b[1] for b in batch])


def run_set(name: str, q: dict, jobs: np.ndarray, cfg: dict, extract_fn, batch: int,
            workers: int, grid: tuple[int, int] | None = None, chunk: int = 8192) -> Path:
    """Resumable: chunks already marked done are skipped."""
    P = cfg["paths"]
    m = cfg["keys"]["registered"]
    out = feature_path(P["features"], name)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(q["t"])
    feats = np.lib.format.open_memmap(out, mode="r+" if out.exists() else "w+", dtype=np.float32, shape=(n, 48))
    done_p = out.with_suffix(".done.npy")
    if grid is None:
        n_units = n
    else:
        n_pairs, n_cond = grid
        assert n_pairs * n_cond == n
        n_units = n_pairs
        chunk = max(1, chunk // n_cond)
    n_chunks = (n_units + chunk - 1) // chunk
    done = np.load(done_p) if done_p.exists() else np.zeros(n_chunks, bool)
    cnt = progress.Counter(n, f"features {name}", unit="q")
    cnt.update(int(sum(min(chunk, n_units - c * chunk) for c in np.flatnonzero(done)) * (1 if grid is None else grid[1])))
    # One DataLoader over every pending chunk: CPU workers start once per set and keep
    # mixing ahead while the GPU extracts; a chunk is marked done once all its rows are written.
    pending = np.flatnonzero(~done)
    per_unit = 1 if grid is None else grid[1]
    left = np.zeros(n_chunks, np.int64)
    for c in pending:
        left[c] = (min(n_units, (c + 1) * chunk) - c * chunk) * per_unit
    if len(pending):
        units = np.concatenate([np.arange(c * chunk, min(n_units, (c + 1) * chunk)) for c in pending])
        kw = dict(num_workers=workers, pin_memory=True)
        if workers > 0:
            kw.update(prefetch_factor=2)  # 4 exhausted 31 GB RAM on the 760k-query MAP set
        if grid is None:
            dl = DataLoader(QueryDS(q, jobs, P["images"], m, units), batch_size=batch, **kw)
        else:
            per = max(1, batch // grid[1])
            dl = DataLoader(GridDS(q, jobs, P["images"], m, grid[0], grid[1], units), batch_size=per,
                            collate_fn=_collate_grid, **kw)
        for imgs, rows in dl:
            for s in range(0, len(imgs), batch):
                f = extract_fn(imgs[s:s + batch])
                feats[rows[s:s + batch].numpy()] = f.cpu().numpy()
            r = rows.numpy()
            left -= np.bincount((r if grid is None else r % grid[0]) // chunk, minlength=n_chunks)
            fin = np.flatnonzero((left == 0) & ~done)
            if len(fin):
                feats.flush()
                done[fin] = True
                np.save(done_p, done)
            cnt.update(len(imgs))
        del dl
    cnt.close()
    if not done.all():
        raise RuntimeError(f"{name}: incomplete")
    del feats
    return out


def load_features(cfg: dict, name: str, state, stage: str, purpose: str) -> np.ndarray:
    split = name.split("_")[0] if not name.startswith(("MAP", "BANK")) else ("MAP" if name == "MAP" else "TR")
    state.access(split, purpose, stage)
    return np.load(feature_path(cfg["paths"]["features"], name))
