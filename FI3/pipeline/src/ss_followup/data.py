"""Stages `plan-data` and `make-data` (spec §4 B items 1–4, §6 steps 4–5).

plan-data : reads the permitted fresh caption manifest and the old manifests (read only), removes
            overlaps (source id, normalised text, latent seed), fixes the 228,000 sources, pairs,
            key-combination pools, queries and decode jobs deterministically and writes
            data/resource_plan.json (counts, decoder availability, storage, time). BLOCKED with the
            exact shortage when sources, key pools, assets or disk are insufficient.
make-data : --part manifests | latents | decode | features | seal. Full decode trains each key once,
            extracts ready queries in batches and discards PNGs after their last committed use.
            Generation requires --limit N (probe) or --confirm (full run).
            FI2/H2f2 query tables (labels), pair tables, decode jobs and features live in data/sealed.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import re
import shutil
import time
import unicodedata
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from prc_ss import progress

from .common import (Blocked, Run, code_hashes, derived_seed, hash_mod, load_npz, read_json, save_npz, sha256_array,
                     sha256_file, sha256_json, stage, u01, write_json)
from .legacy import Legacy

SPLITS = ("CA2", "FI2", "H2d2", "H2f2")
GROUPED = ("CA2", "FI2")
SEALED = ("FI2", "H2f2")
PARTS = ("manifests", "latents", "decode", "features", "seal")
D0 = -1
QCOLS = ("job_a", "job_b", "alpha", "t", "id1", "id2", "w1", "w2", "lat_a", "lat_b", "grp", "pair", "cond", "sub")
FLOAT_COLS = ("alpha", "w1", "w2")
LABEL_COLS = ("id1", "id2", "w1", "w2", "alpha", "t", "grp", "pair", "cond", "sub")
RUN_SLICE_HOURS = 6.0
VRAM_FRACTION = 0.98
PNG_RAW_BYTES = 512 * 512 * 3
FEATURE_BATCH_ROWS = 512
DECODER_CHECKPOINT_BYTES = 512 * 2 ** 20


def set_names(split: str) -> list[str]:
    return [f"{split}_G{g}" for g in range(4)] if split in GROUPED else [split]


ALL_SETS = [n for s in SPLITS for n in set_names(s)]


def split_of(name: str) -> str:
    return name.split("_")[0]


# ------------------------------------------------------------------ paths
def _dd(run: Run, *sub: str) -> Path:
    p = run.dir.joinpath("data", *sub)
    p.mkdir(parents=True, exist_ok=True)
    return p


def query_path(run: Run, name: str) -> Path:
    sub = ("sealed", "queries") if split_of(name) in SEALED else ("manifests",)
    return _dd(run, *sub) / f"queries_{name}.npz"


def feature_path(run: Run, name: str) -> Path:
    sub = ("sealed", "features") if split_of(name) in SEALED else ("features",)
    return _dd(run, *sub) / f"{name}.npy"


def pairs_path(run: Run, split: str) -> Path:
    sub = ("sealed", "pairs") if split in SEALED else ("manifests",)
    return _dd(run, *sub) / f"pairs_{split}.npz"


def jobs_path(run: Run) -> Path:
    return _dd(run, "sealed") / "decode_jobs.npy"


def sources_path(run: Run) -> Path:
    return _dd(run, "manifests") / "sources.json"


def summary_path(run: Run) -> Path:
    return _dd(run, "manifests") / "summary.json"


def plan_path(run: Run) -> Path:
    return _dd(run) / "resource_plan.json"


def latents_paths(run: Run) -> tuple[Path, Path, Path]:
    d = _dd(run, "latents")
    return d / "latents.npy", d / "latents.done.npy", d / "blocks.json"


def image_path(root, job) -> str:
    uid, dec, sc = (int(x) for x in job)
    return os.path.join(str(root), SPLITS[sc], "D0" if dec < 0 else f"k{dec:04d}", f"{uid:06d}.png")


# ------------------------------------------------------------------ readers for later stages
def load_features(run: Run, name: str, stage_name: str, purpose: str) -> np.ndarray:
    """Model input only (no labels). Split access is checked and logged in the new run."""
    run.access(split_of(name), stage_name, purpose)
    p = feature_path(run, name)
    done = p.with_suffix(".done.npy")
    if not p.exists() or (done.exists() and not np.load(done).all()):
        raise Blocked(f"features missing or incomplete: {p}")
    return np.load(p, mmap_mode="r")


def load_labels(run: Run, name: str, stage_name: str, purpose: str) -> dict:
    """Truth and condition columns; call only after predictions are saved."""
    run.access(split_of(name), stage_name, purpose)
    p = query_path(run, name)
    if not p.exists():
        raise Blocked(f"query table missing: {p}")
    with np.load(p) as d:
        return {k: d[k] for k in LABEL_COLS}


def n_rows(run: Run, name: str) -> int:
    return int(read_json(summary_path(run))["queries"][name])


# ------------------------------------------------------------------ caption manifest
def norm_text(s: str) -> str:
    t = unicodedata.normalize("NFKC", str(s)).casefold()
    return re.sub(r"\s+", " ", t).strip().rstrip(" .!?")


def _cid_key(x) -> tuple:
    s = str(x).strip()
    return (0, int(s), "") if s.lstrip("-").isdigit() else (1, 0, s)


def read_captions(path: str, fields: list[str]) -> tuple[list[dict], dict]:
    p = Path(path)
    if not p.is_file():
        raise Blocked(f"fresh caption manifest not found: {p}")
    suf = p.suffix.lower()
    if suf == ".jsonl":
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    elif suf == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        rows = d.get("rows") if isinstance(d, dict) else d
    elif suf in (".csv", ".tsv"):
        with open(p, newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t" if suf == ".tsv" else ","))
    else:
        raise Blocked(f"unsupported caption manifest format {suf} (use .jsonl/.json/.csv/.tsv)")
    if not isinstance(rows, list) or not rows:
        raise Blocked("caption manifest has no rows")
    absent = [f for f in fields if not any(f in r for r in rows[:1000])]
    if absent:
        raise Blocked(f"caption manifest lacks required fields {absent} (contract: {fields})")
    return rows, {"rows": len(rows)}


def one_per_source(rows: list[dict], fields: list[str], st: dict) -> dict:
    """One caption per (dataset, source_id): the smallest caption_id (spec B1: a source never feeds two pairs)."""
    best: dict[tuple[str, str], dict] = {}
    st["incomplete_rows"] = 0
    for r in rows:
        if any(r.get(f) is None or str(r.get(f)).strip() == "" for f in fields):
            st["incomplete_rows"] += 1
            continue
        k = (str(r["dataset"]).strip(), str(r["source_id"]).strip())
        if k not in best or _cid_key(r["caption_id"]) < _cid_key(best[k]["caption_id"]):
            best[k] = r
    st["unique_sources"] = len(best)
    return best


def old_exclusions(lg: Legacy, cfg: dict) -> dict:
    lat, e0 = lg.latents_meta(), lg.e0_prompts()
    return {"ids": {str(r["image_id"]) for r in lat + e0},
            "texts": {norm_text(r["caption"]) for r in lat + e0},
            "seeds": {int(r["seed"]) for r in lat + e0},
            "aliases": {a.lower() for a in cfg["data"]["old_dataset_aliases"]},
            "n_old_sources": len(lat) + len(e0)}


def select_sources(cfg: dict, best: dict, ex: dict, need: int) -> tuple[list[dict], int, dict]:
    sp, sy = cfg["seeds"]["split"], cfg["seeds"]["synth"]
    drop = {"old_source_id": 0, "old_text": 0, "duplicate_text_new": 0}
    cand = []
    for (ds, sid), r in best.items():
        if ds.lower() in ex["aliases"] and sid in ex["ids"]:
            drop["old_source_id"] += 1
            continue
        t = norm_text(r["caption"])
        if t in ex["texts"]:
            drop["old_text"] += 1
            continue
        cand.append((u01(sp, "src", ds, sid), ds, sid, t, r))
    cand.sort(key=lambda x: (x[0], x[1], x[2]))
    seen: set[str] = set()
    used = set(ex["seeds"])
    out, avail = [], 0
    for _, ds, sid, t, r in cand:
        if t in seen:
            drop["duplicate_text_new"] += 1
            continue
        seen.add(t)
        avail += 1
        if len(out) >= need:
            continue
        k, s = 0, derived_seed(sy, "latent", ds, sid)
        while s in used:
            k += 1
            s = derived_seed(sy, "latent", ds, sid, "retry", k)
        used.add(s)
        out.append({"dataset": ds, "version": str(r["version"]).strip(), "license": str(r["license"]).strip(),
                    "source_id": sid, "caption_id": str(r["caption_id"]).strip(),
                    "caption": str(r["caption"]).strip(), "seed": int(s)})
    return out, avail, drop


# ------------------------------------------------------------------ keys / pairs / queries
def used_combos(lg: Legacy) -> tuple[np.ndarray, list[str]]:
    """Registered key pairs that appeared together anywhere in the old manifests."""
    M = lg.M
    U = np.zeros((M, M), bool)
    A = lg.assignment()
    key = A["key_of"]
    for k, v in A.items():
        if k.startswith("pairs_"):
            ka, kb = key[v[:, 0]], key[v[:, 1]]
            U[ka, kb] = U[kb, ka] = True
    files = sorted(lg.man.glob("queries_*.npz"))
    for p in files:
        with np.load(p) as d:
            a, b = d["id1"], d["id2"]
        two = (a >= 0) & (b >= 0) & (a < M) & (b < M)
        U[a[two], b[two]] = U[b[two], a[two]] = True
    return U, [p.name for p in files]


def combo_pools(cfg: dict, U: np.ndarray) -> dict[str, np.ndarray]:
    """Unused pairs bucketed by the hash of the sorted ids, proportional to the split pair counts."""
    seed = cfg["seeds"]["split"]
    w = np.array([cfg["splits"][s] for s in SPLITS], float)
    edges = np.cumsum(w / w.sum())
    i, j = np.triu_indices(len(U), 1)
    keep = ~U[i, j]
    i, j = i[keep], j[keep]
    u = np.fromiter((u01(seed, "combo", int(a), int(b)) for a, b in zip(i, j)), float, len(i))
    b = np.minimum(np.searchsorted(edges, u, side="right"), len(SPLITS) - 1)
    return {s: np.stack([i[b == k], j[b == k]], 1).astype(np.int32) for k, s in enumerate(SPLITS)}


def pair_keys(cfg: dict, pool: np.ndarray, split: str, n: int) -> np.ndarray:
    if len(pool) == 0:
        raise Blocked(f"{split}: legal key-combination pool is empty")
    seed = cfg["seeds"]["synth"]
    out = np.empty((n, 2), np.int32)
    for i in range(n):
        lo, hi = pool[hash_mod(len(pool), seed, "combo", split, i)]
        out[i] = (lo, hi) if hash_mod(2, seed, "orient", split, i) == 0 else (hi, lo)
    return out


class Jobs:
    def __init__(self):
        self.rows: list[tuple[int, int, int]] = []  # (latent uid, decoder key or -1, split code)
        self.index: dict[tuple[int, int], int] = {}

    def get(self, uid: int, dec: int, split: str) -> int:
        k = (uid, dec)
        if k not in self.index:
            self.index[k] = len(self.rows)
            self.rows.append((uid, dec, SPLITS.index(split)))
        return self.index[k]

    def array(self) -> np.ndarray:
        return np.array(self.rows, dtype=np.int32).reshape(-1, 3)


def _table(rows: list[tuple]) -> dict[str, np.ndarray]:
    cols = list(zip(*rows))
    return {c: np.asarray(v, dtype=np.float32 if c in FLOAT_COLS else np.int32) for c, v in zip(QCOLS, cols)}


def group_tables(cfg: dict, proto: dict, split: str, base: int, keys: np.ndarray, jobs: Jobs,
                 unreg: np.ndarray) -> dict[str, dict]:
    """G0–G3 with the old subtypes; per pair and group an independent uniform condition and subtype."""
    from prc_ss.manifests import TRANSFORMS
    conds = [(float(c["alpha"]), TRANSFORMS.index(c["T"])) for c in proto["main_conditions"]]
    seed, n = cfg["seeds"]["synth"], cfg["splits"][split]

    def U(i: int, uid: int, tag: str) -> int:
        return jobs.get(uid, int(unreg[hash_mod(len(unreg), seed, "unreg", split, i, tag)]), split)

    out = {}
    for g in range(4):
        rows = []
        for i in progress.bar(range(n), desc=f"{split} G{g} queries", unit="pair", every_s=30):
            a, b = base + 2 * i, base + 2 * i + 1
            ka, kb = int(keys[i, 0]), int(keys[i, 1])
            ci = hash_mod(len(conds), seed, "cond", split, f"G{g}", i)
            first = hash_mod(2, seed, "subtype", split, f"G{g}", i) == 0
            sub = 0 if first else 1
            al, t = conds[ci]
            if g == 0:
                r = ((jobs.get(a, D0, split), -1, 1.0, t, -1, -1, 0, 0, a, -1) if first else
                     (jobs.get(a, D0, split), jobs.get(b, D0, split), al, t, -1, -1, 0, 0, a, b))
            elif g == 1:
                r = ((jobs.get(a, ka, split), jobs.get(b, D0, split), al, t, ka, -1, al, 0, a, b) if first else
                     (jobs.get(a, ka, split), -1, 1.0, t, ka, -1, 1.0, 0, a, -1))
            elif g == 2:
                r = (jobs.get(a, ka, split), jobs.get(b, kb, split), al, t, ka, kb, al, 1 - al, a, b)
            else:
                r = ((jobs.get(a, ka, split), U(i, b, "b"), al, t, ka, -1, al, 0, a, b) if first else
                     (U(i, a, "a"), U(i, b, "b"), al, t, -1, -1, 0, 0, a, b))
            rows.append(r + (g, i, ci, sub))
        out[f"{split}_G{g}"] = _table(rows)
    return out


def grid_table(cfg: dict, proto: dict, split: str, base: int, keys: np.ndarray, jobs: Jobs) -> dict:
    """Every pair x 38 H2 conditions, registered(a)+registered(b); rows cond * n_pairs + pair."""
    from prc_ss.manifests import TRANSFORMS
    conds = [(float(c["alpha"]), TRANSFORMS.index(c["T"])) for c in proto["h2_conditions"]]
    n, nc = cfg["splits"][split], len(conds)
    ja = np.array([jobs.get(base + 2 * i, int(keys[i, 0]), split) for i in range(n)], np.int32)
    jb = np.array([jobs.get(base + 2 * i + 1, int(keys[i, 1]), split) for i in range(n)], np.int32)
    al = np.repeat(np.array([c[0] for c in conds], np.float32), n)
    ci = np.repeat(np.arange(nc, dtype=np.int32), n)
    return {"job_a": np.tile(ja, nc), "job_b": np.tile(jb, nc), "alpha": al,
            "t": np.repeat(np.array([c[1] for c in conds], np.int32), n),
            "id1": np.tile(keys[:, 0], nc), "id2": np.tile(keys[:, 1], nc), "w1": al, "w2": (1 - al).astype(np.float32),
            "lat_a": np.tile(base + 2 * np.arange(n, dtype=np.int32), nc),
            "lat_b": np.tile(base + 2 * np.arange(n, dtype=np.int32) + 1, nc),
            "grp": ci, "pair": np.tile(np.arange(n, dtype=np.int32), nc), "cond": ci.copy(),
            "sub": np.zeros(n * nc, np.int32)}


def _cond_counts(tab: dict) -> dict:
    c = collections.Counter(zip(tab["cond"].tolist(), tab["sub"].tolist()))
    return {f"cond{k[0]:02d}_sub{k[1]}": int(v) for k, v in sorted(c.items())}


def design_tables(run: Run, lg: Legacy, caption_path: str) -> dict:
    """Deterministic sources/pairs/queries/jobs. Same inputs -> same tables_sha (plan == make-data)."""
    from prc_ss.manifests import unregistered_ids
    cfg, proto = run.cfg, run.protocol()
    fields = cfg["data"]["caption_fields"]
    need = cfg["data"]["required_sources"]
    if need != 2 * sum(cfg["splits"][s] for s in SPLITS):
        raise Blocked(f"required_sources {need} != 2 x pairs of {SPLITS}")
    progress.log("plan: reading caption manifest")
    rows, rst = read_captions(caption_path, fields)
    best = one_per_source(rows, fields, rst)
    del rows
    ex = old_exclusions(lg, cfg)
    progress.log(f"plan: {rst['unique_sources']} unique sources; removing overlaps with {ex['n_old_sources']} old")
    src, avail, drop = select_sources(cfg, best, ex, need)
    del best
    info = {"caption_rows": rst, "excluded": drop, "eligible_after_dedupe": avail, "required": need,
            "shortage": max(0, need - avail)}
    pop_ds = collections.Counter(f"{r['dataset']}|{r['version']}" for r in src)
    pop_lic = collections.Counter(r["license"] for r in src)
    ext = sorted({r["dataset"] for r in src if r["dataset"].lower() not in ex["aliases"]})
    info["population"] = {"dataset_version": dict(pop_ds), "license": dict(pop_lic), "external_datasets": ext,
                          "note": ("new caption datasets define a population distinct from the old COCO sample; "
                                   "report as an external-distribution replication") if ext else
                                  "same dataset family as the old run (old sources excluded)"}
    if avail < need:
        feas, pos = [], 0
        for s in SPLITS:
            pos += 2 * cfg["splits"][s]
            if pos <= avail:
                feas.append(s)
        info["feasible_splits_in_order"] = feas
        info["note"] = "shortage recorded; no data generated (spec B1: record shortage and possible analyses only)"
        return {"ok": False, "info": info}
    progress.log("plan: old key combinations and new per-split pools")
    U, qfiles = used_combos(lg)
    pools = combo_pools(cfg, U)
    info["combos"] = {"old_used_pairs": int(np.triu(U, 1).sum()), "old_query_files": qfiles,
                      "pool_sizes": {s: int(len(pools[s])) for s in SPLITS}}
    empty = [s for s in SPLITS if len(pools[s]) == 0]
    if empty:
        info["empty_pools"] = empty
        return {"ok": False, "info": info}
    base, ranges = 0, {}
    for s in SPLITS:
        ranges[s] = (base, base + 2 * cfg["splits"][s])
        for k in range(2 * cfg["splits"][s]):
            src[base + k].update(uid=base + k, split=s, pair=k // 2, side="ab"[k % 2])
        base += 2 * cfg["splits"][s]
    jobs, tables, pairs = Jobs(), {}, {}
    for s in SPLITS:
        b0, n = ranges[s][0], cfg["splits"][s]
        keys = pair_keys(cfg, pools[s], s, n)
        idx = np.arange(n)
        pairs[s] = {"pair": idx.astype(np.int32), "uid_a": (b0 + 2 * idx).astype(np.int32),
                    "uid_b": (b0 + 2 * idx + 1).astype(np.int32), "ka": keys[:, 0], "kb": keys[:, 1],
                    "seed_a": np.array([src[b0 + 2 * i]["seed"] for i in idx], np.int64),
                    "seed_b": np.array([src[b0 + 2 * i + 1]["seed"] for i in idx], np.int64)}
        if s in GROUPED:
            unreg = unregistered_ids(lg.cfg, cfg["unregistered_block_of"][s])
            tables.update(group_tables(cfg, proto, s, b0, keys, jobs, unreg))
        else:
            tables[s] = grid_table(cfg, proto, s, b0, keys, jobs)
    J = jobs.array()
    M = lg.M
    dc = {}
    for si, s in enumerate(SPLITS):
        r = J[J[:, 2] == si]
        dc[s] = {"D0": int((r[:, 1] == D0).sum()), "registered": int(((r[:, 1] >= 0) & (r[:, 1] < M)).sum()),
                 "unregistered": int((r[:, 1] >= M).sum())}
    decs = np.unique(J[:, 1])
    summary = {
        "ranges": ranges, "decode_jobs": dc, "decode_total": int(len(J)),
        "decoders": {"D0": bool((decs == D0).any()), "registered": int(((decs >= 0) & (decs < M)).sum()),
                     "unregistered": int((decs >= M).sum())},
        "queries": {k: int(len(v["t"])) for k, v in tables.items()},
        "condition_counts": {k: _cond_counts(v) for k, v in tables.items()},
        "hashes": {"sources": sha256_json(src),
                   "pairs": {s: {c: sha256_array(v) for c, v in p.items()} for s, p in pairs.items()},
                   "queries": {k: {c: sha256_array(v[c]) for c in QCOLS} for k, v in tables.items()},
                   "decode_jobs": sha256_array(J),
                   "main_conditions": proto["main_conditions_sha"], "h2_conditions": proto["h2_conditions_sha"]},
    }
    summary["tables_sha"] = sha256_json(summary["hashes"])
    return {"ok": True, "info": info, "sources": src, "pairs": pairs, "tables": tables, "jobs": J,
            "summary": summary}


# ------------------------------------------------------------------ plan-data
def _old_png_bytes(lg: Legacy) -> tuple[float, str]:
    root = Path(lg.cfg["paths"]["images"])
    sizes = []
    for sub in ("CA/D0", "CA/k0000", "FI/D0", "TR/k0001"):
        d = root / sub
        if not d.is_dir():
            continue
        got = 0
        with os.scandir(d) as it:
            for e in it:
                if e.name.endswith(".png"):
                    sizes.append(e.stat().st_size)
                    got += 1
                    if got >= 64:
                        break
    if sizes:
        return float(np.mean(sizes)), f"mean of {len(sizes)} old PNGs"
    return float(PNG_RAW_BYTES), "no old PNG found; raw 512x512x3 upper bound"


def _measured_rates(run: Run, lg: Legacy) -> dict:
    """Probe measurements of this run first, else the old run's measured batch profile / key stats."""
    out: dict = {"source": {}}
    for part in ("latents", "decode", "features"):
        p = _dd(run) / f"probe_{part}.json"
        if part == "latents" and p.with_name("production_latents.json").is_file():
            p = p.with_name("production_latents.json")
        if p.exists():
            out[part] = read_json(p)
            out["source"][part] = str(p)
    st = Path(lg.cfg["paths"]["state"])
    prof = st / "batch_profile.json"
    if prof.exists():
        d = json.loads(prof.read_text(encoding="utf-8"))
        for name in ("generate", "decode", "extract"):
            e = d.get(name)
            if not e:
                continue
            tr = [t for t in e.get("trials", []) if t.get("batch") == e.get("chosen")]
            out[f"old_{name}_items_per_s"] = tr[0].get("items_per_s") if tr else None
        out["source"]["old_batch_profile"] = str(prof)
    ks = st / "e1_key_stats.jsonl"
    if ks.exists():
        recs = [json.loads(x) for x in ks.read_text(encoding="utf-8").splitlines() if x.strip()]
        ft = [r["finetune_s"] for r in recs if r.get("finetune_s")]
        tot = [r["total_s"] - r.get("finetune_s", 0) for r in recs if r.get("total_s") and r.get("key", -1) >= 0]
        out["old_finetune_s_mean"] = float(np.mean(ft)) if ft else None
        out["old_key_overhead_s_mean"] = float(np.mean(tot)) if tot else None
        out["source"]["old_key_stats"] = str(ks)
    return out


def decoder_plan(lg: Legacy, J: np.ndarray) -> dict:
    P = lg.cfg["paths"]
    decs = np.unique(J[:, 1])
    assets = {k: Path(P[k]).exists() for k in ("ss_repo", "ss_train_dir", "ss_val_dir", "sd_ckpt", "extractor",
                                                "sd_diffusers")}
    return {"saved_per_key_decoders": False,
            "dependency": ("fine-tune each key once with official train() and the original key seed; "
                           "retain the active decoder checkpoint until its step is committed"),
            "refinetunes": int((decs >= 0).sum()), "registered": int(((decs >= 0) & (decs < lg.M)).sum()),
            "unregistered": int((decs >= lg.M).sum()), "assets": assets,
            "blockers": [f"asset missing: {k} ({P[k]})" for k, v in assets.items() if not v]}


class StepRows:
    """Stable grouping of original row indices by the key step that owns them."""

    def __init__(self, steps: np.ndarray, n_steps: int):
        self.rows = np.argsort(steps, kind="stable")
        self.offsets = np.r_[0, np.bincount(steps, minlength=n_steps).cumsum()]

    def __getitem__(self, step: int) -> np.ndarray:
        return self.rows[self.offsets[step]:self.offsets[step + 1]]


class KeySchedule:
    """Key-major image lifetimes. D0 jobs are decoded on first use."""

    def __init__(self, jobs: np.ndarray, tables: dict):
        self.keys = [D0, *np.unique(jobs[jobs[:, 1] >= 0, 1]).tolist()]
        n_steps = len(self.keys)
        rank = np.zeros(max(self.keys) + 2, dtype=np.int32)
        rank[np.asarray(self.keys) + 1] = np.arange(n_steps)
        job_step = rank[jobs[:, 1] + 1]
        release = job_step.copy()
        acquire = np.where(jobs[:, 1] == D0, n_steps, job_step)
        self.queries = {}
        for name, q in tables.items():
            a, b = q["job_a"], q["job_b"]
            both = b >= 0
            required = job_step[a].copy()
            required[both] = np.maximum(required[both], job_step[b[both]])
            if name.endswith("_G0"):
                g1 = tables[name[:-1] + "1"]
                # In mixed G1, the D0 image of side B can also appear in G0.
                # Schedule those G0 rows with G1 so D0 is generated on demand.
                mixed = g1["job_b"] >= 0
                required[mixed] = job_step[g1["job_a"][mixed]]
            np.minimum.at(acquire, a, required)
            np.minimum.at(acquire, b[both], required[both])
            np.maximum.at(release, a, required)
            np.maximum.at(release, b[both], required[both])
            if split_of(name) not in GROUPED:
                pair_count = int(q["pair"].max()) + 1
                grid = required.reshape(-1, pair_count)
                if not (grid == grid[0]).all():
                    raise Blocked(f"{name}: conditions of a pair need different decoder steps")
                required = grid[0]
            self.queries[name] = StepRows(required, n_steps)
        if np.any(acquire == n_steps) or np.any(acquire > release):
            raise Blocked("a decode job has an invalid image lifetime")
        self.acquire, self.release = StepRows(acquire, n_steps), StepRows(release, n_steps)
        self.peak_pngs = int((np.bincount(acquire, minlength=n_steps)
                              - np.bincount(release + 1, minlength=n_steps + 1)[:-1]).cumsum().max())


def storage_plan(run: Run, lg: Legacy, T: dict, schedule: KeySchedule) -> dict:
    cfg = run.cfg
    png, png_src = _old_png_bytes(lg)
    rows = T["summary"]["queries"]
    grouped = sum(v for k, v in rows.items() if split_of(k) in GROUPED)
    grid = sum(v for k, v in rows.items() if split_of(k) not in GROUPED)
    n_cfg = cfg["calibration"]["family_size"] // len(cfg["groups"]) + len(cfg["calibration"]["descriptive_configs"])
    per_pred = (2 + 2 + 2 + cfg["candidates_L"]) * 4
    png_bytes_budget = ((PNG_RAW_BYTES + 16 * 1024 + 65535) // 65536) * 65536
    table_bytes = (T["jobs"].nbytes + sum(v.nbytes for t in T["tables"].values() for v in t.values())
                   + sum(v.nbytes for t in T["pairs"].values() for v in t.values()))
    source_bytes = len(json.dumps(T["sources"], ensure_ascii=False, indent=2).encode("utf-8"))
    b = {"temporary_images": (schedule.peak_pngs + 1) * png_bytes_budget,
         "temporary_training_previews": 16 * 2 ** 20,
         "single_decoder_checkpoint": DECODER_CHECKPOINT_BYTES,
         "latents": len(T["sources"]) * 4 * 64 * 64 * 4,
         "features": (grouped + grid) * 48 * 4,
         "predictions": grouped * n_cfg * per_pred + grid * per_pred,
         "manifests_and_checkpoints": 2 * table_bytes + source_bytes + 64 * 2 ** 20}
    gb = {k: v / 2 ** 30 for k, v in b.items()}
    need = sum(gb.values()) + cfg["data"]["storage_margin_gb"]
    free = shutil.disk_usage(run.root).free / 2 ** 30
    out = {"mode": "key_once_extract_release", "unit": "GiB",
           "bytes_per_png": png, "png_size_source": png_src, "images": len(T["jobs"]),
           "key_steps": len(schedule.keys), "feature_batch_rows_max": FEATURE_BATCH_ROWS,
           "peak_temporary_pngs": schedule.peak_pngs, "budget_bytes_per_png": png_bytes_budget,
           "expected_temporary_png_gib": schedule.peak_pngs * png / 2 ** 30,
           "gb": gb, "need_gb_with_margin": need, "free_gb": free, "blockers": []}
    if free < need:
        out["blockers"].append(f"disk: need {need:.1f} GiB incl. margin, free {free:.1f} GiB on {run.root.anchor}")
    return out


def time_plan(run: Run, lg: Legacy, T: dict, dec: dict) -> dict:
    r = _measured_rates(run, lg)
    n_src = run.cfg["data"]["required_sources"]
    n_jobs = int(len(T["jobs"]))
    n_rows = sum(T["summary"]["queries"].values())
    gen = (r.get("latents") or {}).get("rate_per_s") or r.get("old_generate_items_per_s")
    drate = (r.get("decode") or {}).get("decode_rate_per_s") or r.get("old_decode_items_per_s")
    ft = (r.get("decode") or {}).get("finetune_s_mean") or r.get("old_finetune_s_mean")
    ov = (r.get("decode") or {}).get("key_overhead_s_mean") or r.get("old_key_overhead_s_mean") or 0.0
    frate = (r.get("features") or {}).get("rate_per_s") or r.get("old_extract_items_per_s")
    h = {"latents": n_src / gen / 3600 if gen else None,
         "decode": (dec["refinetunes"] * (ft + ov) + n_jobs / drate) / 3600 if (ft and drate) else None,
         "features": n_rows / frate / 3600 if frate else None}
    combined = h["decode"] + h["features"] if h["decode"] is not None and h["features"] is not None else None
    return {"rates": r, "hours": h, "decode_plus_features_hours": combined,
            "over_6h_need_user_approval": [k for k, v in (("latents", h["latents"]),
                                                          ("decode_plus_features", combined))
                                           if v is None or v > 6],
            "note": ("decode fine-tunes each key once. The full decode command also extracts features. "
                     "Legacy measured rates are estimates; scratch I/O and the CUDA JPEG/feature path can add time.")}


def plan_main(a) -> None:
    run = Run(a.project_root, a.run_id, a.protocol)
    with stage(run, "plan-data", "sources / key pools / decoders / storage / time", requires=("design",)):
        cap = a.fresh_caption_manifest
        if not cap:
            raise Blocked("--fresh-caption-manifest is required (permitted caption list with fields "
                          f"{run.cfg['data']['caption_fields']})")
        lg = Legacy()
        T = design_tables(run, lg, cap)
        plan = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "run_id": run.run_id,
                "caption_manifest": {"path": str(Path(cap).resolve()), "sha256": sha256_file(cap)}, **T["info"]}
        blockers = []
        if not T["ok"]:
            if plan.get("shortage"):
                blockers.append(f"sources: {plan['eligible_after_dedupe']} eligible after overlap removal, "
                                f"{plan['required']} required (short {plan['shortage']})")
            if plan.get("empty_pools"):
                blockers.append(f"empty key-combination pools: {plan['empty_pools']}")
        else:
            plan["summary"] = {k: v for k, v in T["summary"].items() if k != "hashes"}
            plan["tables_sha"] = T["summary"]["tables_sha"]
            schedule = KeySchedule(T["jobs"], T["tables"])
            plan["decoders"] = decoder_plan(lg, T["jobs"])
            plan["storage"] = storage_plan(run, lg, T, schedule)
            plan["time_estimate"] = time_plan(run, lg, T, plan["decoders"])
            blockers += plan["decoders"]["blockers"] + plan["storage"]["blockers"]
        plan["blockers"] = blockers
        p = write_json(plan_path(run), plan)
        if blockers:
            raise Blocked("; ".join(blockers))
        run.set_status("plan-data", "COMPLETE", [p], tables_sha=plan["tables_sha"])
        progress.log(f"plan-data COMPLETE: {p}")
        progress.log(f"decode jobs {plan['summary']['decode_total']}, decoders {plan['summary']['decoders']}, "
                     f"peak PNGs {plan['storage']['peak_temporary_pngs']}, "
                     f"storage {plan['storage']['need_gb_with_margin']:.1f} GiB, "
                     f"key fine-tunes {plan['decoders']['refinetunes']}, hours {plan['time_estimate']['hours']}")


# ------------------------------------------------------------------ make-data helpers
class TimeSliceEnded(Exception):
    """The current invocation has reached a durable stopping boundary."""


class TimeSlice:
    def __init__(self, hours: float):
        self.deadline = time.monotonic() + hours * 3600

    def check(self, reserve: float = 0.0) -> None:
        if time.monotonic() + reserve >= self.deadline:
            raise TimeSliceEnded


def _parts(run: Run) -> dict:
    p = _dd(run) / "parts.json"
    return read_json(p) if p.exists() else {}


def _part_done(run: Run, part: str, outputs: list, **extra) -> None:
    d = _parts(run)
    d[part] = {"status": "COMPLETE", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "outputs": {str(p): sha256_file(p) for p in outputs}, **extra}
    write_json(_dd(run) / "parts.json", d)


def _need_parts(run: Run, *names: str) -> None:
    d = _parts(run)
    for n in names:
        rec = d.get(n, {})
        if rec.get("status") != "COMPLETE":
            raise Blocked(f"make-data part '{n}' is not COMPLETE")
        for p, h in rec.get("outputs", {}).items():
            if not Path(p).exists() or sha256_file(p) != h:
                raise Blocked(f"output of part '{n}' changed or missing: {p}")


def _limit_cuda_allocator() -> None:
    import torch

    from prc_ss import gpu

    if not torch.cuda.is_available():
        raise Blocked("data computation requires CUDA")
    budget, _ = gpu.budget_bytes(VRAM_FRACTION)
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    if budget <= 0:
        raise Blocked("no CUDA memory available within the device budget")
    torch.cuda.set_per_process_memory_fraction(min(VRAM_FRACTION, budget / total))


def _is_cuda_oom(error: RuntimeError) -> bool:
    import torch

    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    # TorchScript can wrap the CUDA allocator error in a plain RuntimeError.
    return any(line.strip().startswith("RuntimeError: CUDA out of memory.")
               for line in str(error).splitlines())


def _batch(run: Run, name: str, step, candidates: list[int], *, max_batch: int | None = None) -> int:
    """Profile the actual follow-up workload and reuse only a compatible CUDA result."""
    import gc

    import torch

    from prc_ss import gpu

    fraction = VRAM_FRACTION
    path = run.d("state") / "batch_profile.json"
    profiles = read_json(path) if path.exists() else {}
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    usable = [n for n in candidates if max_batch is None or n <= max_batch]
    if not usable:
        raise Blocked(f"{name}: no eligible CUDA batch")
    context = {"device": device.name, "total_bytes": device.total_memory, "torch": str(torch.__version__),
               "candidates": usable, "vram_fraction": fraction}
    budget, _ = gpu.budget_bytes(fraction)
    progress.log(f"[batch] {device.name}: PyTorch budget {budget / 2**20:.0f} MiB; device cap {fraction:.0%}")
    record = profiles.get(name, {})
    if (record.get("context") == context and record.get("peak_reserved_bytes", float("inf")) <= budget
            and record["peak_device_bytes"] <= int(fraction * context["total_bytes"])
            and record["chosen"] in usable):
        progress.log(f"[batch] {name}: reusing batch {record['chosen']} for {device.name}")
        return int(record["chosen"])

    def trial(size):
        step(size)
        torch.cuda.synchronize()
        begin = time.monotonic()
        step(size)
        torch.cuda.synchronize()
        return time.monotonic() - begin

    trials = []
    for size in usable:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            seconds = trial(size)
        except RuntimeError as error:
            if not _is_cuda_oom(error):
                raise
            progress.log(f"[batch] {name}: batch {size} OOM")
            break
        peak = torch.cuda.max_memory_reserved()
        free_after, total = torch.cuda.mem_get_info()
        # Non-PyTorch allocations (including nvJPEG) can survive the trial.
        device_bytes = max(peak, total - free_after)
        progress.log(f"[batch] {name}: batch {size}, {size / seconds:.3f}/s, peak {device_bytes / 2**20:.0f} MiB")
        if peak > budget or device_bytes > int(fraction * total):
            break
        trials.append({"batch": size, "items_per_s": size / seconds, "peak_device_bytes": device_bytes,
                       "peak_reserved_bytes": peak})
    torch.cuda.empty_cache()
    if not trials:
        raise Blocked(f"{name}: smallest batch exceeded the CUDA memory budget")
    top_rate = max(t["items_per_s"] for t in trials)
    best = max((t for t in trials if t["items_per_s"] >= 0.98 * top_rate), key=lambda t: t["batch"])
    profiles[name] = {**best, "chosen": best["batch"], "context": context, "trials": trials}
    write_json(path, profiles)
    progress.log(f"[batch] {name}: chosen {best['batch']}; throughput {best['items_per_s']:.3f}/s")
    return int(best["batch"])


def _halving(fn, ids: np.ndarray, cat):
    """Release the failed CUDA frame before retrying the same IDs in smaller batches."""
    import torch

    try:
        return fn(ids)
    except RuntimeError as error:
        if len(ids) == 1 or not _is_cuda_oom(error):
            raise
    torch.cuda.empty_cache()
    half = len(ids) // 2
    progress.log(f"OOM at batch {len(ids)}: retrying the same ids as {half} + {len(ids) - half}")
    return cat([_halving(fn, ids[:half], cat), _halving(fn, ids[half:], cat)])


def _save_png(path: str, img: np.ndarray, tries: int = 8) -> None:
    from PIL import Image
    tmp = path + ".tmp.png"
    for t in range(tries):
        try:
            Image.fromarray(img).save(tmp, format="PNG", compress_level=1)
            os.replace(tmp, path)
            return
        except OSError:
            if t == tries - 1:
                raise
            time.sleep(0.5 * (t + 1))


def _state_sha(m) -> str:
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ parts
def part_manifests(run: Run, lg: Legacy, plan: dict, a, limit) -> bool:
    cap = a.fresh_caption_manifest or plan["caption_manifest"]["path"]
    if sha256_file(cap) != plan["caption_manifest"]["sha256"]:
        raise Blocked("caption manifest differs from the one used by plan-data")
    for s in SPLITS:
        run.access(s, "make-data", "manifests")
    T = design_tables(run, lg, cap)
    if not T["ok"] or T["summary"]["tables_sha"] != plan["tables_sha"]:
        raise Blocked("rebuilt tables differ from plan-data (tables_sha mismatch)")
    sp = summary_path(run)
    if sp.exists() and read_json(sp).get("tables_sha") != T["summary"]["tables_sha"]:
        raise Blocked("existing manifests have a different tables_sha; use a new --run-id")
    files = [write_json(sources_path(run), T["sources"])]
    for s, p in T["pairs"].items():
        files.append(save_npz(pairs_path(run, s), **p))
    for name, tab in progress.bar(list(T["tables"].items()), desc="write query tables", unit="set"):
        files.append(save_npz(query_path(run, name), **tab))
    jp = jobs_path(run)
    np.save(jp, T["jobs"])
    files.append(jp)
    files.append(write_json(sp, T["summary"]))
    _part_done(run, "manifests", files, tables_sha=T["summary"]["tables_sha"])
    progress.log(f"manifests: {len(T['jobs'])} decode jobs, queries {T['summary']['queries']}")
    return True


def _block_in_sha(src: list[dict], blk: int, B: int) -> str:
    return sha256_json([[r["uid"], r["caption"], r["seed"]] for r in src[blk * B:(blk + 1) * B]])


def part_latents(run: Run, lg: Legacy, plan: dict, a, limit) -> bool:
    import torch

    from prc_ss import sd_gen

    time_slice = a.time_slice
    for split in SPLITS:
        run.access(split, "make-data", "latents")
    src = read_json(sources_path(run))
    n, B = len(src), run.cfg["data"]["latent_block"]
    lp, dp, bp = latents_paths(run)
    if dp.exists() and not lp.exists():
        raise Blocked("latent completion map exists but the latent array is missing")
    arr = np.lib.format.open_memmap(lp, mode="r+" if lp.exists() else "w+", dtype=np.float32, shape=(n, 4, 64, 64))
    done = np.load(dp) if dp.exists() else np.zeros(n, bool)
    if arr.shape != (n, 4, 64, 64) or arr.dtype != np.float32 or done.shape != (n,) or done.dtype != bool:
        raise Blocked("latent storage does not match the registered source count")
    blocks = read_json(bp) if bp.exists() else {}
    for k, rec in blocks.items():
        if rec["input_sha"] != _block_in_sha(src, int(k), B):
            raise Blocked(f"latent block {k}: inputs changed since it was generated")
    todo = np.flatnonzero(~done)
    if not len(todo):
        _part_done(run, "latents", [bp], latents_file=str(lp), blocks=len(blocks))
        return True
    if limit:
        todo = todo[:limit]

    time_slice.check(120)
    _limit_cuda_allocator()
    pipe = sd_gen.load_pipeline(lg.cfg, torch.device("cuda"))
    count = progress.Counter(n, "generate latents", unit="img")
    t0, made, batch = time.monotonic(), 0, None
    selection = lp.with_name("generation_batch.json")

    def generate(ids):
        return sd_gen.generate_tensor(pipe, [src[j]["caption"] for j in ids], [src[j]["seed"] for j in ids], lg.cfg)

    def profile(size):
        time_slice.check(180)
        # Disjoint, synthetic trial inputs. The registered image seeds are never advanced by profiling.
        ids = list(range(size))
        return sd_gen.generate_tensor(pipe, [src[0]["caption"]] * size, ids, lg.cfg)

    def commit():
        arr.flush()
        write_json(bp, blocks)
        tmp = dp.with_suffix(".tmp.npy")
        np.save(tmp, done)
        os.replace(tmp, dp)

    try:
        count.update(int(done.sum()))
        if limit is None and selection.is_file():
            batch = int(read_json(selection)["batch"])
        else:
            batch = _batch(run, "followup_generate_v2", profile, [4, 8, 12, 16, 24, 32, 48, 64])
            if limit is None:
                write_json(selection, {"batch": batch, "previously_saved_rows": int(done.sum())})
        t0 = time.monotonic()
        progress.log(f"latents: {int(done.sum())}/{n} done, this invocation up to {len(todo)}, batch {batch}")
        max_batch_seconds = 0.0
        for start in range(0, len(todo), batch):
            time_slice.check(max(120.0, 2 * max_batch_seconds + 20.0))
            batch_start = time.monotonic()
            uids = todo[start:start + batch]
            values = _halving(generate, uids, torch.cat)
            if not torch.isfinite(values).all().item():
                raise FloatingPointError(f"non-finite latents for uids {uids.tolist()}")
            arr[uids] = values.float().cpu().numpy()
            done[uids] = True
            made += len(uids)
            for blk in np.unique(uids // B).tolist():
                lo, hi = blk * B, min(n, (blk + 1) * B)
                if str(blk) not in blocks and done[lo:hi].all():
                    blocks[str(blk)] = {"rows": [lo, hi], "input_sha": _block_in_sha(src, blk, B),
                                        "output_sha": sha256_array(np.asarray(arr[lo:hi]))}
            commit()
            max_batch_seconds = max(max_batch_seconds, time.monotonic() - batch_start)
            count.update(len(uids))
    except TimeSliceEnded:
        progress.log("time slice ended; resume from the saved latent rows on the next explicit command")
    finally:
        count.close()
    segment = time.monotonic() - t0
    if made:
        speed_path = _dd(run) / ("probe_latents.json" if limit else "production_latents.json")
        previous = read_json(speed_path) if limit is None and speed_path.is_file() else {}
        items = made + previous.get("items", 0)
        seconds = segment + previous.get("seconds", 0)
        if limit is None:
            progress.log(f"segment: {made} new latents, {made / segment:.3f} latents/s "
                         f"(all production segments: {items / seconds:.3f} latents/s)")
        write_json(speed_path, {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "items": items, "batch": batch,
                               "seconds": seconds, "rate_per_s": items / seconds})
    if not done.all():
        progress.log(f"latents: {int(done.sum())}/{n} saved (partial)")
        return False
    _part_done(run, "latents", [bp], latents_file=str(lp), blocks=len(blocks))
    return True


def _remove_scratch_pngs(root: Path) -> None:
    """Only delete PNGs under the dedicated follow-up scratch directory."""
    base = root.resolve()
    if base != root.absolute():
        raise Blocked(f"scratch directory resolves outside the intended path: {root}")
    for path in root.rglob("*.png"):
        if not path.resolve().is_relative_to(base):
            raise Blocked(f"scratch PNG resolves outside the intended path: {path}")
        path.unlink(missing_ok=True)


def _decode_key(O, ext, lg, lat, jobs, rows, key, keybook, batch, root, *, checkpoint=None,
                time_slice=None, partial=None, save_partial=None, png_pool=None, base_sha=None):
    import torch

    from prc_ss import metrics, ss_official

    t0 = time.monotonic()
    decoder = O.ae
    record = {"key": int(key), "n_decodes": len(rows)}
    if key == D0:
        record["decoder_sha256"] = base_sha or _state_sha(decoder)
    elif checkpoint is not None and checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["key"] != key:
            raise Blocked("saved decoder checkpoint is for another key")
        decoder = deepcopy(O.ae)
        decoder.encoder = torch.nn.Identity()
        decoder.quant_conv = torch.nn.Identity()
        decoder.load_state_dict(saved["weights"])
        if _state_sha(decoder) != saved["metrics"]["decoder_sha256"]:
            raise Blocked(f"decoder {key} checkpoint hash mismatch")
        record.update(saved["metrics"])
    else:
        decoder, _ = O.finetune(keybook[key], seed=ss_official.key_seed(lg.cfg, key))
        record["finetune_s"] = time.monotonic() - t0
        record["decoder_sha256"] = _state_sha(decoder)
        record.update(O.light_val_stats(decoder, keybook[key]))
        record["key_overhead_s"] = time.monotonic() - t0 - record["finetune_s"]
        if checkpoint is not None:
            tmp = checkpoint.with_suffix(".tmp")
            torch.save({"key": int(key), "weights": decoder.state_dict(), "metrics": record}, tmp)
            if tmp.stat().st_size > DECODER_CHECKPOINT_BYTES:
                tmp.unlink()
                raise Blocked("active decoder checkpoint exceeds its planned size")
            os.replace(tmp, checkpoint)
    key_tensor = torch.as_tensor(keybook[key], device=O.dev, dtype=torch.bool) if key != D0 else None
    partial = [] if partial is None else partial
    processed = sum(item["rows"] for item in partial)

    def decode(job_ids):
        raw = torch.from_numpy(np.array(lat[jobs[job_ids, 0]]))
        images = O.decode(decoder, raw)
        bits = metrics.bit_accuracy(ext(images), key_tensor) if key_tensor is not None else None
        return images, bits

    def merge_decode(parts):
        images, bits = zip(*parts)
        return torch.cat(images), torch.cat(bits) if key_tensor is not None else None

    wall_start = time.monotonic()
    durable_rows = 128 if save_partial is not None else max(1, len(rows))
    if processed > len(rows) or (processed < len(rows) and processed % durable_rows):
        raise Blocked(f"decoder {key}: invalid saved row count")
    for block in range(processed, len(rows), durable_rows):
        stop = min(block + durable_rows, len(rows))
        began = time.monotonic()
        digest = hashlib.sha256()
        bit_totals = []
        writes = deque()
        for start in range(block, stop, batch):
            if time_slice is not None:
                time_slice.check(90)
            part = rows[start:min(start + batch, stop)]
            images, bits = _halving(decode, part, merge_decode)
            if bits is not None:
                bit_totals.append(bits)
            for job, img in zip(part, images.cpu().numpy()):
                digest.update(hashlib.sha256(img.tobytes()).digest())
                if root is not None:
                    path = image_path(root, jobs[job])
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    if png_pool is None:
                        _save_png(path, img)
                    else:
                        writes.append(png_pool.submit(_save_png, path, img))
                        if len(writes) >= 16:
                            writes.popleft().result()
        for write in writes:
            write.result()
        item = {"rows": stop - block, "sha256": digest.hexdigest(),
                "seconds": time.monotonic() - began}
        if bit_totals:
            bits = torch.cat(bit_totals)
            item["bits"] = torch.stack((bits.sum(), (bits == 1).float().sum(), bits.min())).tolist()
        partial.append(item)
        if save_partial is not None:
            save_partial()
    record["decode_s"] = (sum(item["seconds"] for item in partial)
                          if partial else time.monotonic() - wall_start)
    record["images_sha256"] = hashlib.sha256(b"".join(bytes.fromhex(item["sha256"]) for item in partial)).hexdigest()
    if key_tensor is not None and partial:
        stats = torch.tensor([item["bits"] for item in partial], device=O.dev, dtype=torch.float64)
        stats = torch.stack((stats[:, 0].sum() / len(rows), stats[:, 1].sum() / len(rows), stats[:, 2].min()))
        bit_acc, word_acc, bit_min = stats.tolist()
        record.update(gen_bit_acc=bit_acc, gen_word_acc=word_acc, gen_bit_acc_min=bit_min)
    if key != D0:
        del decoder
        torch.cuda.empty_cache()
    return record


def _feature_rows(split: str, first: int, stop: int, n_pairs: int, n_conditions: int) -> np.ndarray:
    pairs = np.arange(first, stop)
    if split in GROUPED:
        return pairs
    return (np.arange(n_conditions)[:, None] * n_pairs + pairs).ravel()


def _scheduled_feature_rows(name, units, ranges, n_conditions):
    split = split_of(name)
    if split in GROUPED:
        return units
    start, stop = ranges[split]
    n_pairs = (stop - start) // 2
    return (np.arange(n_conditions)[:, None] * n_pairs + units).ravel()


def _extract_queries(name, units, n_pairs, n_conditions, q, jobs, root, ext, jpeg, batch, dest, pool, counter):
    from itertools import chain

    import torch

    from .gpu_transforms import query_features
    from prc_ss.transforms import load_rgb

    grid = split_of(name) not in GROUPED
    unit_batch = min(batch, FEATURE_BATCH_ROWS)
    if grid:
        unit_batch = max(1, unit_batch // n_conditions)

    def load(part):
        rows = ((np.arange(n_conditions)[:, None] * n_pairs + part).ravel() if grid else part)
        a, b = q["job_a"][rows], q["job_b"][rows]
        image_ids, inverse = np.unique(np.r_[a, np.where(b >= 0, b, a)], return_inverse=True)
        pixels = list(pool.map(load_rgb, (image_path(root, jobs[j]) for j in image_ids)))
        bank = torch.from_numpy(np.stack(pixels)).pin_memory()
        left, right = np.split(inverse, 2)
        return rows, bank, left, right, q["alpha"][rows], b, q["t"][rows]

    if not len(units):
        return 0
    count = 0
    # One coordinator queues the next CPU read while CUDA processes the current batch.
    with ThreadPoolExecutor(max_workers=1) as prefetch:
        parts = iter(units[i:i + unit_batch] for i in range(0, len(units), unit_batch))
        pending = prefetch.submit(load, next(parts))
        for next_part in chain(parts, (None,)):
            rows, host_bank, left, right, alpha, job_b, transform = pending.result()
            if next_part is not None:
                pending = prefetch.submit(load, next_part)
            bank = host_bank.to(ext.dev, non_blocking=True)
            a, b, weight, source_b, transform = (
                torch.from_numpy(x).to(ext.dev) for x in (left, right, alpha, job_b, transform))
            weight.masked_fill_(source_b < 0, 1.0)
            codes = transform.unique().tolist()

            def extract(indices):
                selected = torch.as_tensor(indices, device=ext.dev)
                selected_transforms = transform[selected]
                groups = [(code, (selected_transforms == code).nonzero(as_tuple=True)[0]) for code in codes]
                groups = [(code, subset) for code, subset in groups if subset.numel()]
                return query_features(ext, jpeg, bank, a[selected], b[selected], weight[selected], groups)

            for offset in range(0, len(rows), batch):
                indices = np.arange(offset, min(offset + batch, len(rows)))
                values = _halving(extract, indices, torch.cat)
                if not torch.isfinite(values).all().item():
                    raise FloatingPointError(f"{name}: non-finite extracted features")
                dest[rows[indices]] = values.cpu().numpy()
                counter.update(len(indices))
                count += len(indices)
    dest.flush()
    return count


def _read_batch_features(run, tables, jobs, ranges, n_conditions, *, resume):
    """Validate pair ownership and open output arrays in their original manifest row order."""
    arrays = {}
    for name, q in tables.items():
        split = split_of(name)
        index = SPLITS.index(split)
        start, stop = ranges[split]
        n_pairs = (stop - start) // 2
        expected = _feature_rows(split, 0, n_pairs, n_pairs, n_conditions) % n_pairs
        if not np.array_equal(q["pair"], expected):
            raise Blocked(f"{name}: query rows do not follow pair and condition order")
        for column in ("job_a", "job_b"):
            lookup = q[column]
            valid = lookup >= 0
            if (column == "job_a" and not valid.all()) or np.any(lookup < -1) or np.any(lookup[valid] >= len(jobs)):
                raise Blocked(f"{name}: invalid decode job reference")
            refs = jobs[lookup[valid]]
            if (not (refs[:, 2] == index).all()
                    or not np.array_equal((refs[:, 0] - start) // 2, expected[valid])):
                raise Blocked(f"{name}: a query refers to an image owned by a different pair")
        path = feature_path(run, name)
        if resume and not path.is_file():
            raise Blocked(f"recorded batch features are missing: {name}")
        if path.is_file():
            values = np.lib.format.open_memmap(path, mode="r+")
            if values.shape != (len(expected), 48) or values.dtype != np.float32:
                raise Blocked(f"existing feature file has a different shape or type: {name}")
        else:
            values = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(expected), 48))
        arrays[name] = values
    return arrays


def part_decode(run: Run, lg: Legacy, plan: dict, a, limit) -> bool:
    """Decode each key once and extract each ready batch before releasing its last-use PNGs."""

    probe = limit is not None
    a.time_slice.check(180)
    if not probe and _parts(run).get("decode", {}).get("status") == "COMPLETE":
        _need_parts(run, "decode")
        return True
    _need_parts(run, "manifests" if probe else "latents")
    for split in SPLITS:
        run.access(split, "make-data", "decode probe" if probe else "batch decode and feature extraction")
    jobs = np.load(jobs_path(run))
    lp, dp, lat_blocks = latents_paths(run)
    if not lp.is_file() or not dp.is_file():
        raise Blocked("latents missing")
    lat = np.load(lp, mmap_mode="r")
    ready = np.load(dp)
    if len(lat) != len(ready) or not ready.any() or (not probe and not ready.all()):
        raise Blocked("required latent rows are incomplete")

    root = _dd(run, "key_png")
    try:
        return _decode_in_batches(run, lg, plan, limit, jobs, lat, ready, lat_blocks, root, a.time_slice)
    finally:
        if probe:
            _remove_scratch_pngs(root / "probe")


def _decode_in_batches(run, lg, plan, limit, jobs, lat, ready, lat_blocks, root, time_slice):
    import torch

    from prc_ss import ss_official
    from .gpu_transforms import cuda_vq_image

    _limit_cuda_allocator()
    dev = torch.device("cuda")
    torch.backends.cudnn.deterministic = True
    training = root / "probe" / "training" if limit is not None else root / "training"
    if root.resolve() != root.absolute():
        raise Blocked(f"scratch directory resolves outside the intended path: {root}")
    O = ss_official.Official(lg.cfg, dev, training, cuda_optimizer=True,
                             vq_transform=lambda image: cuda_vq_image(image, lg.cfg["ss_official"]["img_size"], dev))
    ext = ss_official.Extractor(lg.cfg, dev)
    keys = lg.keys01()
    ready_ids = np.flatnonzero(ready)[:32]
    def decode_trial(size):
        time_slice.check(120)
        images = O.decode(O.ae, torch.from_numpy(np.array(lat[ready_ids[:size]])))
        ext(images)

    journal = run.dir / "data" / "decode" / "key_steps.json"
    if limit is None and journal.is_file():
        bdec = int(read_json(journal)["inputs"]["decode_batch"])
    else:
        bdec = _batch(run, "followup_decode_v2", decode_trial,
                      [1, 2, 3, 4, 5, 6, 8, 12], max_batch=len(ready_ids))

    if limit is not None:
        ready_rows = np.flatnonzero(ready[jobs[:, 0]])
        active = jobs[ready_rows, 1]
        per_key = run.cfg["data"]["probe_decode_rows_per_key"]
        probe_keys = sorted(set(active) - {D0})[:limit]
        records = []
        for key in progress.bar([D0, *probe_keys], desc="probe decoder keys", unit="key"):
            time_slice.check(180)
            selected = ready_rows[active == key][:per_key]
            if len(selected):
                records.append(_decode_key(O, ext, lg, lat, jobs, selected, key, keys, bdec, None,
                                           time_slice=time_slice))
        if not records:
            raise Blocked("no decode jobs have available latents for the probe")
        fine = [r for r in records if r["key"] >= 0]
        decoded = sum(r["n_decodes"] for r in records)
        write_json(_dd(run) / "probe_decode.json",
                   {"keys": len(records), "decode_batch": bdec,
                    "finetune_s_mean": float(np.mean([r["finetune_s"] for r in fine])) if fine else None,
                    "key_overhead_s_mean": float(np.mean([r["key_overhead_s"] for r in fine])) if fine else None,
                    "decode_rate_per_s": decoded / sum(r["decode_s"] for r in records),
                    "note": "decode probe uses available latents; PNG writes and feature extraction are excluded"})
        return False

    return _run_key_schedule(run, plan, O, ext, lg, keys, jobs, lat, lat_blocks, root, bdec, time_slice)


def _release_images(root: Path, jobs: np.ndarray, indices: np.ndarray) -> None:
    base = root.resolve()
    if base != root.absolute():
        raise Blocked(f"scratch directory resolves outside the intended path: {root}")
    for index in indices:
        path = Path(image_path(root, jobs[index]))
        if not path.resolve().is_relative_to(base):
            raise Blocked(f"scratch PNG resolves outside the intended path: {path}")
        path.unlink(missing_ok=True)
        path.with_suffix(".tmp.png").unlink(missing_ok=True)


def _publish_decode_rates(run, records, bdec, bfeat, workers, rows):
    decode = [record for step in records for record in step["decode"]]
    fine = [record for record in decode if record["key"] >= 0]
    write_json(_dd(run) / "probe_decode.json",
               {"decode_batch": bdec, "keys": len(fine),
                "finetune_s_mean": float(np.mean([r["finetune_s"] for r in fine])),
                "key_overhead_s_mean": float(np.mean([r["key_overhead_s"] for r in fine])),
                "decode_rate_per_s": sum(r["n_decodes"] for r in decode) / sum(r["decode_s"] for r in decode),
                "note": "full decode, including PNG writes"})
    write_json(_dd(run) / "probe_features.json",
               {"extract_batch": bfeat, "workers": workers, "rows": rows,
                "rate_per_s": rows / sum(step["feature_s"] for step in records)})


def _run_key_schedule(run, plan, O, ext, lg, keys, jobs, lat, lat_blocks, root, bdec, time_slice):
    import torch

    from prc_ss.manifests import TRANSFORMS
    from .gpu_transforms import BACKEND, CudaJpeg, query_features

    names = ALL_SETS
    summary = read_json(summary_path(run))
    ranges = summary["ranges"]
    conditions = len(run.protocol()["h2_conditions"])
    tables = {name: load_npz(query_path(run, name)) for name in names}
    schedule = KeySchedule(jobs, tables)
    storage = plan["storage"]
    if (storage.get("mode") != "key_once_extract_release"
            or storage["peak_temporary_pngs"] != schedule.peak_pngs):
        raise Blocked("key schedule differs from resource plan; rerun plan-data")

    decode_dir = _dd(run, "decode")
    journal = decode_dir / "key_steps.json"
    if (decode_dir / "batches.json").exists():
        raise Blocked("pair-major decode output already exists; a separate run is required")
    checkpoint = decode_dir / "active_decoder.pt"
    checkpoint_tmp = checkpoint.with_suffix(".tmp")
    inputs = {"tables_sha": summary["tables_sha"], "latents_blocks_sha": sha256_file(lat_blocks),
              "decode_batch": bdec, "code_sha": sha256_json(code_hashes()), "transform_backend": BACKEND}
    state = read_json(journal) if journal.is_file() else {"inputs": inputs, "steps": []}
    if state["inputs"] != inputs:
        same_data = {**state["inputs"], "code_sha": inputs["code_sha"]} == inputs
        untouched = (not state["steps"] and "feature_batch" not in state
                     and not journal.with_name("active_step.json").exists()
                     and not checkpoint.exists() and not checkpoint_tmp.exists())
        if not (same_data and untouched):
            raise Blocked("key schedule inputs changed after execution was initialized")
        # A failed first batch profile leaves an empty journal, with no batches to migrate.
        state["inputs"] = inputs
        write_json(journal, state)
    steps = state["steps"]
    if [record["key"] for record in steps] != schedule.keys[:len(steps)]:
        raise Blocked("decoder completion journal is out of order")

    # Verify the scratch layout before writing. Pending files are required after an interrupted step.
    if root.resolve() != root.absolute():
        raise Blocked(f"scratch directory resolves outside the intended path: {root}")
    if not journal.is_file() and checkpoint.is_file():
        raise Blocked("active decoder has no matching decode journal")
    checkpoint_tmp.unlink(missing_ok=True)
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        saved_key = saved["key"]
        del saved
        if saved_key in schedule.keys[:len(steps)]:
            checkpoint.unlink()
        elif len(steps) == len(schedule.keys) or saved_key != schedule.keys[len(steps)]:
            raise Blocked("active decoder does not match the next step")
    if steps:
        _release_images(root, jobs, schedule.release[len(steps) - 1])
    if not journal.is_file():
        write_json(journal, state)

    features = _read_batch_features(run, tables, jobs, ranges, conditions, resume=bool(steps))
    for index, record in enumerate(steps):
        for name, digest in record["feature_sha"].items():
            rows = _scheduled_feature_rows(name, schedule.queries[name][index], ranges, conditions)
            if sha256_array(features[name][rows]) != digest:
                raise Blocked(f"{name}: committed features changed in decoder step {index}")
    with CudaJpeg(ext.dev) as jpeg:
        # Profile the transform and feature kernels together with JPEG workspaces.
        def query_trial(n):
            time_slice.check(120)
            bank = torch.zeros(2 * n, 512, 512, 3, dtype=torch.uint8, device=ext.dev)
            ids = torch.arange(n, device=ext.dev)
            alpha = torch.full((n,), 0.5, device=ext.dev)
            groups = [(TRANSFORMS.index("resize05_jpeg50"), ids)]
            query_features(ext, jpeg, bank, ids, ids + n, alpha, groups)

        if "feature_batch" not in state:
            state["feature_batch"] = _batch(
                run, "followup_cuda_query_features_v2", query_trial,
                [4, 8, 16, 24, 32, 38, 48, 64, 76, 96, 128], max_batch=FEATURE_BATCH_ROWS)
            write_json(journal, state)
        bfeat = state["feature_batch"]
        progress.log(f"decode batch {bdec}; feature batch {bfeat}; {len(steps)}/{len(schedule.keys)} committed keys")
        return _execute_key_schedule(run, O, ext, lg, keys, jobs, lat, root, bdec, checkpoint, schedule,
                                     journal, state, tables, features, ranges, conditions, jpeg, bfeat, time_slice)


def _execute_key_schedule(run, O, ext, lg, keys, jobs, lat, root, bdec, checkpoint, schedule,
                          journal, state, tables, features, ranges, conditions, jpeg, bfeat, time_slice):
    steps = state["steps"]
    workers = min(8, max(2, (os.cpu_count() or 8) - 2))
    total_rows = sum(len(q["pair"]) for q in tables.values())
    active_path = journal.with_name("active_step.json")
    active = read_json(active_path) if active_path.exists() else None
    if active is not None and active["index"] < len(steps):
        active_path.unlink()
        active = None
    if active is not None and (not 0 <= active["index"] < len(schedule.keys)
                               or active["index"] != len(steps)
                               or active["key"] != schedule.keys[active["index"]]):
        raise Blocked("partial decoder journal is out of order")

    counter = progress.Counter(total_rows, "key schedule features", unit="q")
    try:
        committed = sum(record["feature_rows"] for record in steps)
        if active is not None:
            committed += sum(rec["rows"] for rec in active["features"].values())
        counter.update(committed)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            base_sha = _state_sha(O.ae) if len(steps) < len(schedule.keys) else None
            pending = list(enumerate(schedule.keys))[len(steps):]
            for index, key in progress.bar(pending, desc="one fine-tune per decoder key", unit="key"):
                time_slice.check(180)
                if active is None:
                    active = {"index": index, "key": key, "decode": {}, "features": {}}
                    write_json(active_path, active)
                rows = schedule.acquire[index]
                decode = active["decode"]

                def save_active():
                    write_json(active_path, active)

                step_records = []
                for decoder_key in [D0] if key == D0 else [D0, key]:
                    decoder_rows = rows[jobs[rows, 1] == decoder_key]
                    if not len(decoder_rows):
                        continue
                    saved = decode.setdefault(str(decoder_key), {"blocks": []})
                    if "record" not in saved:
                        time_slice.check(180 if decoder_key != D0 else 120)
                        saved["record"] = _decode_key(
                            O, ext, lg, lat, jobs, decoder_rows, decoder_key, keys, bdec, root,
                            checkpoint=checkpoint if decoder_key != D0 else None,
                            time_slice=time_slice, partial=saved["blocks"], save_partial=save_active,
                            png_pool=pool, base_sha=base_sha)
                        save_active()
                    step_records.append(saved["record"])

                feature_sha = {}
                count = 0
                for name, q in tables.items():
                    units = schedule.queries[name][index]
                    if not len(units):
                        continue
                    split = split_of(name)
                    n_pairs = (ranges[split][1] - ranges[split][0]) // 2
                    saved = active["features"].setdefault(name, {"units": 0, "rows": 0, "seconds": 0.0})
                    # A maximum of 512 feature rows per durable commit, including H2 condition rows.
                    unit_chunk = FEATURE_BATCH_ROWS if split in GROUPED else max(1, FEATURE_BATCH_ROWS // conditions)
                    for lo in range(saved["units"], len(units), unit_chunk):
                        time_slice.check(120)
                        start = time.monotonic()
                        chunk = units[lo:lo + unit_chunk]
                        emitted = _extract_queries(name, chunk, n_pairs, conditions, q, jobs, root, ext,
                                                   jpeg, bfeat, features[name], pool, counter)
                        saved["units"] += len(chunk)
                        saved["rows"] += emitted
                        saved["seconds"] += time.monotonic() - start
                        save_active()
                    out_rows = _scheduled_feature_rows(name, units, ranges, conditions)
                    feature_sha[name] = sha256_array(features[name][out_rows])
                    count += saved["rows"]
                steps.append({"key": key, "decode": step_records, "feature_rows": count,
                              "feature_s": sum(rec["seconds"] for rec in active["features"].values()),
                              "feature_sha": feature_sha})
                write_json(journal, state)
                _release_images(root, jobs, schedule.release[index])
                if key != D0:
                    checkpoint.unlink(missing_ok=True)
                active_path.unlink()
                active = None
    except TimeSliceEnded:
        saved_rows = sum(record["feature_rows"] for record in steps)
        pending = read_json(active_path) if active_path.exists() else None
        if pending is not None and pending["index"] == len(steps):
            saved_rows += sum(rec["rows"] for rec in pending["features"].values())
        progress.log(f"time slice ended: {len(steps)}/{len(schedule.keys)} complete keys; "
                     f"{saved_rows}/{total_rows} feature rows saved")
        return False
    finally:
        counter.close()
    if sum(record["feature_rows"] for record in steps) != total_rows:
        raise Blocked("key schedule feature count does not match the query tables")
    _remove_scratch_pngs(root)
    _publish_decode_rates(run, steps, bdec, bfeat, workers, total_rows)
    _part_done(run, "decode", [journal], images=len(jobs), keys=len(schedule.keys))
    return True


def part_features(run: Run, lg: Legacy, plan: dict, a, limit) -> bool:
    """Publish features already committed by the fused decode/extract step."""
    _need_parts(run, "decode")
    if limit is not None:
        probe = read_json(_dd(run) / "probe_features.json")
        progress.log(f"features were measured during decode: {probe['rows']} rows at {probe['rate_per_s']:.1f} rows/s")
        return False
    outs = []
    for name in progress.bar(ALL_SETS, desc="finalize batch features", unit="set"):
        path = feature_path(run, name)
        f = np.load(path, mmap_mode="r")
        if f.shape != (n_rows(run, name), 48):
            raise Blocked(f"{name}: feature rows are incomplete or invalid")
        outs.append(path)
    _part_done(run, "features", outs)
    return True

def part_seal(run: Run, lg: Legacy, plan: dict, a, limit) -> bool:
    """Leakage / duplicate checks, seal index (FI2/H2f2) and open data index; make-data COMPLETE."""
    from .gpu_transforms import BACKEND
    _need_parts(run, "manifests", "latents", "decode", "features")
    for s in SPLITS:
        run.access(s, "make-data", "seal")
    src = read_json(sources_path(run))
    summ = read_json(summary_path(run))
    for what, key in (("source", lambda r: (r["dataset"], r["source_id"])), ("normalised text",
                      lambda r: norm_text(r["caption"])), ("latent seed", lambda r: r["seed"])):
        vals = [key(r) for r in src]
        if len(set(vals)) != len(vals):
            raise Blocked(f"duplicate {what} across the new splits")
    ex = old_exclusions(lg, run.cfg)
    if any(norm_text(r["caption"]) in ex["texts"] or r["seed"] in ex["seeds"] for r in src):
        raise Blocked("overlap with old sources (text or latent seed)")
    jobs = np.load(jobs_path(run))
    for si, s in enumerate(SPLITS):
        lo, hi = summ["ranges"][s]
        u = jobs[jobs[:, 2] == si, 0]
        if len(u) and (u.min() < lo or u.max() >= hi):
            raise Blocked(f"{s}: decode job outside its source range")
        for name in set_names(s):
            q = load_npz(query_path(run, name))
            for c in ("lat_a", "lat_b"):
                v = q[c][q[c] >= 0]
                if len(v) and (v.min() < lo or v.max() >= hi):
                    raise Blocked(f"{name}: {c} outside the {s} source range")
    sealed, opened = {}, {}
    for name in ALL_SETS:
        rec = {"queries": str(query_path(run, name)), "queries_sha256": sha256_file(query_path(run, name)),
               "features": str(feature_path(run, name)), "features_sha256": sha256_file(feature_path(run, name)),
               "rows": n_rows(run, name)}
        (sealed if split_of(name) in SEALED else opened)[name] = rec
    for s in SPLITS:
        (sealed if s in SEALED else opened)[f"pairs_{s}"] = {"path": str(pairs_path(run, s)),
                                                            "sha256": sha256_file(pairs_path(run, s))}
    sealed["decode_jobs"] = {"path": str(jobs_path(run)), "sha256": sha256_file(jobs_path(run))}
    parts = _parts(run)
    seal = write_json(_dd(run) / "seal_index.json",
                      {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "sealed_splits": list(SEALED),
                       "access": {s: run.protocol()["split_access"][s] for s in SEALED}, "files": sealed})
    idx = write_json(_dd(run) / "data_index.json",
                     {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "tables_sha": summ["tables_sha"],
                      "sources": {"path": str(sources_path(run)), "sha256": sha256_file(sources_path(run))},
                      "summary": {"path": str(summary_path(run)), "sha256": sha256_file(summary_path(run))},
                      "files": opened, "parts": parts,
                      "caption_manifest": plan["caption_manifest"], "population": plan.get("population"),
                       "transform_backend": BACKEND})
    _part_done(run, "seal", [seal, idx])
    run.set_status("make-data", "COMPLETE", [seal, idx, summary_path(run)], tables_sha=summ["tables_sha"],
                   seal_index_sha=sha256_file(seal), data_index_sha=sha256_file(idx))
    progress.log(f"make-data COMPLETE: {seal}")
    return True


PART_FN = {"manifests": part_manifests, "latents": part_latents, "decode": part_decode,
           "features": part_features, "seal": part_seal}


def make_main(a) -> None:
    run = Run(a.project_root, a.run_id, a.protocol)
    part = a.part
    if a.max_hours is not None and (part not in ("latents", "decode") or not 0 < a.max_hours
                                    or a.max_hours > RUN_SLICE_HOURS):
        raise SystemExit("--max-hours requires latents or decode and must be greater than 0 and at most 6")
    a.time_slice = TimeSlice(a.max_hours if a.max_hours is not None else RUN_SLICE_HOURS)
    if part not in PARTS:
        raise SystemExit(f"--part must be one of {PARTS}")
    with stage(run, "make-data", f"part {part}", requires=("design", "plan-data"),
               boundary=a.time_slice.check if part in ("latents", "decode") else None):
        plan = read_json(plan_path(run))
        if plan.get("tables_sha") != run.statuses()["stages"]["plan-data"].get("tables_sha"):
            raise Blocked("resource_plan.json does not match the COMPLETE plan-data record")
        limit = int(a.limit) if a.limit else None
        if part in ("latents", "decode") and not (a.confirm or limit):
            raise Blocked(f"part {part}: a full run needs --confirm (see time_estimate in resource_plan.json); "
                          "use --limit N for a measured probe")
        if a.confirm:
            limit = None
        if part == "latents":
            _need_parts(run, "manifests")
        lg = Legacy()
        try:
            ok = PART_FN[part](run, lg, plan, a, limit)
        except TimeSliceEnded:
            progress.log("time slice ended at a stopping boundary")
            ok = False
        if part != "seal":
            run.set_status("make-data", "PLANNED", note=f"part {part}: {'COMPLETE' if ok else 'partial/probe'}",
                           parts={k: v.get("status") for k, v in _parts(run).items()})
            progress.log(f"make-data part {part}: {'COMPLETE' if ok else 'partial/probe (part stays open)'}")
