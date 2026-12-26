from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import Dataset

from prc_ss import transforms

SPLITS = ("CA2", "FI2", "H2d2", "H2f2")


def image_path(root: str, job) -> str:
    uid, dec, sc = (int(x) for x in job)
    return os.path.join(str(root), SPLITS[sc], "D0" if dec < 0 else f"k{dec:04d}", f"{uid:06d}.png")


class QueryDS(Dataset):
    def __init__(self, q: dict, jobs: np.ndarray, root: str, rows: np.ndarray):
        self.q, self.jobs, self.root, self.rows = q, jobs, root, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = int(self.rows[i])
        xa = transforms.load_rgb(image_path(self.root, self.jobs[int(self.q["job_a"][r])]))
        jb = int(self.q["job_b"][r])
        xb = None if jb < 0 else transforms.load_rgb(image_path(self.root, self.jobs[jb]))
        y = transforms.apply(transforms.mix(xa, xb, float(self.q["alpha"][r])), int(self.q["t"][r]))
        return torch.from_numpy(y), r


class GridDS(Dataset):

    def __init__(self, q: dict, jobs: np.ndarray, root: str, n_pairs: int, n_cond: int, pairs: np.ndarray):
        self.q, self.jobs, self.root = q, jobs, root
        self.np_, self.nc, self.pairs = n_pairs, n_cond, pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        p = int(self.pairs[i])
        rows = np.arange(self.nc) * self.np_ + p
        xa = transforms.load_rgb(image_path(self.root, self.jobs[int(self.q["job_a"][rows[0]])]))
        xb = transforms.load_rgb(image_path(self.root, self.jobs[int(self.q["job_b"][rows[0]])]))
        ys = [transforms.apply(transforms.mix(xa, xb, float(self.q["alpha"][r])), int(self.q["t"][r]))
              for r in rows]
        return torch.from_numpy(np.stack(ys)), torch.from_numpy(rows)


def collate_grid(batch):
    return torch.cat([b[0] for b in batch]), torch.cat([b[1] for b in batch])
