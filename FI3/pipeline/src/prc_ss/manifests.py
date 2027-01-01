"""Deterministic manifests for 가설_실험계획.md §5.

All randomness derives from seeds.master. Outputs are .npz/.json files whose
SHA-256 hashes are recorded by the stage gate.

Query table columns (every query set uses the same layout):
  job_a, job_b   decode-job ids of the two components (job_b=-1 for a single image)
  alpha          weight of component a (1.0 for a single image)
  t              transform code (TRANSFORMS index)
  id1, id2       registered source ids present (-1 if absent); id1 belongs to job_a if registered
  w1, w2         mixing weight of id1/id2 (ratio target)
  lat_a, lat_b   latent uids (for leakage checks)
  grp            group code (G0..G3) or bank task id
  pair           pair index inside the split (-1 for bank)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import progress

TRANSFORMS = ["none", "jpeg80", "jpeg50", "resize05", "jpeg35", "resize05_jpeg50"]
SPLIT_ORDER = ["TR", "DV", "CA", "FI", "H2d", "H2f"]
PAIRED = ["DV", "CA", "FI", "H2d", "H2f"]
COMBO_BUCKET_OF = {"TR": "TR", "DV": "DV", "CA": "CA", "FI": "FI", "H2d": "DV", "H2f": "FI"}
BUCKET_CODE = {"TR": 0, "DV": 1, "CA": 2, "FI": 3}
UNREG_BLOCK = {"TR": 0, "DV": 1, "CA": 2, "FI": 3}
D0 = -1
QCOLS = ["job_a", "job_b", "alpha", "t", "id1", "id2", "w1", "w2", "lat_a", "lat_b", "grp", "pair"]


def _u01(text: str) -> float:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") / 2**64


# ---------------------------------------------------------------- captions/splits
def first_captions(captions_json: Path | str) -> list[tuple[int, str]]:
    d = json.loads(Path(captions_json).read_text(encoding="utf-8"))
    first: dict[int, tuple[int, str]] = {}
    for a in sorted(d["annotations"], key=lambda a: a["id"]):
        first.setdefault(a["image_id"], (a["id"], a["caption"].strip()))
    return sorted((iid, cap) for iid, (_, cap) in first.items())


def split_latents(caps: list[tuple[int, str]], cfg: dict) -> dict:
    seed = cfg["seeds"]["master"]
    order = sorted(caps, key=lambda x: _u01(f"{seed}:img:{x[0]}"))
    n_e0 = cfg["generation"]["e0_prompts"]
    need = n_e0 + sum(cfg["splits"].values())
    if len(order) < need:
        raise ValueError(f"only {len(order)} captions, need {need}")
    e0 = order[:n_e0]
    rows, pos = [], n_e0
    for s in SPLIT_ORDER:
        for iid, cap in order[pos:pos + cfg["splits"][s]]:
            rows.append((s, iid, cap))
        pos += cfg["splits"][s]
    return {
        "e0": [{"image_id": i, "caption": c, "seed": seed + 10_000_000 + k} for k, (i, c) in enumerate(e0)],
        "latents": [{"uid": u, "split": s, "image_id": i, "caption": c, "seed": seed + u}
                    for u, (s, i, c) in enumerate(rows)],
    }


# ---------------------------------------------------------------- keys/buckets
def make_keys(cfg: dict) -> np.ndarray:
    n = cfg["keys"]["registered"] + cfg["keys"]["unregistered"]
    rng = np.random.default_rng([cfg["seeds"]["master"], 1])
    keys, seen = [], set()
    while len(keys) < n:
        k = rng.integers(0, 2, cfg["keys"]["bits"], dtype=np.uint8)
        s = k.tobytes()
        if s not in seen:
            seen.add(s)
            keys.append(k)
    return np.stack(keys)


def bucket_matrix(cfg: dict) -> np.ndarray:
    m = cfg["keys"]["registered"]
    seed = cfg["seeds"]["master"]
    cb = cfg["combo_buckets"]
    edges = np.cumsum([cb["TR"], cb["DV"], cb["CA"], cb["FI"]])
    B = np.full((m, m), -1, dtype=np.int8)
    for i in range(m):
        for j in range(i + 1, m):
            u = _u01(f"{seed}:combo:{i}:{j}")
            B[i, j] = B[j, i] = int(np.searchsorted(edges, u, side="right"))
    return B


def unregistered_ids(cfg: dict, split: str) -> np.ndarray:
    m, u = cfg["keys"]["registered"], cfg["keys"]["unregistered"]
    q = u // 4
    b = UNREG_BLOCK[COMBO_BUCKET_OF[split]]
    return np.arange(m + b * q, m + (b + 1) * q)


# ---------------------------------------------------------------- assignment
def assign(cfg: dict, lat: list[dict], B: np.ndarray) -> dict:
    m = cfg["keys"]["registered"]
    rng = np.random.default_rng([cfg["seeds"]["master"], 2])
    split_of = np.array([SPLIT_ORDER.index(r["split"]) for r in lat])
    key_of = np.full(len(lat), -1, dtype=np.int32)
    pairs: dict[str, np.ndarray] = {}
    pool = rng.permutation(np.tile(np.arange(m), len(lat) // m + 2))
    pp = 0
    tr = np.flatnonzero(split_of == 0)
    key_of[tr] = pool[pp:pp + len(tr)]
    pp += len(tr)
    for s in PAIRED:
        idx = rng.permutation(np.flatnonzero(split_of == SPLIT_ORDER.index(s)))
        n = len(idx) // 2
        a, b = idx[:n], idx[n:2 * n]
        code = BUCKET_CODE[COMBO_BUCKET_OF[s]]
        for i in range(n):
            ka = int(pool[pp]); pp += 1
            ok = np.flatnonzero(B[ka] == code)
            kb = int(rng.choice(ok))
            key_of[a[i]], key_of[b[i]] = ka, kb
        pairs[s] = np.stack([a, b], 1).astype(np.int32)
    return {"key_of": key_of, "split_of": split_of, "pairs": pairs}


# ---------------------------------------------------------------- decode jobs
class Jobs:
    def __init__(self):
        self.rows: list[tuple[int, int, int]] = []  # (latent uid, decoder key id or -1, split code)
        self.index: dict[tuple[int, int], int] = {}

    def get(self, uid: int, dec: int, split: str) -> int:
        k = (uid, dec)
        if k not in self.index:
            self.index[k] = len(self.rows)
            self.rows.append((uid, dec, SPLIT_ORDER.index(split)))
        return self.index[k]

    def array(self) -> np.ndarray:
        return np.array(self.rows, dtype=np.int32).reshape(-1, 3)


def _q(job_a, job_b, alpha, t, id1, id2, w1, w2, lat_a, lat_b, grp, pair):
    return (job_a, job_b, alpha, t, id1, id2, w1, w2, lat_a, lat_b, grp, pair)


def _table(rows: list[tuple]) -> dict[str, np.ndarray]:
    arr = list(zip(*rows)) if rows else [[] for _ in QCOLS]
    out = {}
    for c, v in zip(QCOLS, arr):
        out[c] = np.asarray(v, dtype=np.float32 if c in ("alpha", "w1", "w2") else np.int32)
    return out


def main_conditions(cfg: dict) -> list[tuple[float, int]]:
    c = cfg["conditions"]
    return [(a, TRANSFORMS.index(t)) for t in c["main_T"] for a in c["main_alpha"]]


def grid(alphas: list[float], ts: list[str]) -> list[tuple[float, int]]:
    return [(a, TRANSFORMS.index(t)) for t in ts for a in alphas]


def group_queries(cfg: dict, s: str, A: dict, jobs: Jobs, rng) -> dict[str, dict]:
    """G0-G3 for DV/CA/FI (§5.3): one pre-assigned main condition per query."""
    P = A["pairs"][s]
    n = len(P)
    first = np.zeros(n, bool)
    first[rng.permutation(n)[: n // 2]] = True
    unreg = unregistered_ids(cfg, s)
    upool = rng.permutation(np.tile(unreg, (3 * n) // len(unreg) + 2))
    up = 0
    conds = main_conditions(cfg)
    key = A["key_of"]
    out = {}
    u_of: dict[tuple[int, str], int] = {}

    def U(uid: int, tag: str) -> int:
        nonlocal up
        if (uid, tag) not in u_of:
            u_of[(uid, tag)] = int(upool[up]); up += 1
        return jobs.get(uid, u_of[(uid, tag)], s)

    for g in range(4):
        cidx = rng.permutation(np.resize(np.arange(len(conds)), n))
        rows = []
        for i, (a, b) in enumerate(P):
            a, b = int(a), int(b)
            al, t = conds[cidx[i]]
            ka, kb = int(key[a]), int(key[b])
            if g == 0:
                if first[i]:
                    r = _q(jobs.get(a, D0, s), -1, 1.0, t, -1, -1, 0, 0, a, -1, 0, i)
                else:
                    r = _q(jobs.get(a, D0, s), jobs.get(b, D0, s), al, t, -1, -1, 0, 0, a, b, 0, i)
            elif g == 1:
                if first[i]:
                    r = _q(jobs.get(a, ka, s), jobs.get(b, D0, s), al, t, ka, -1, al, 0, a, b, 1, i)
                else:
                    r = _q(jobs.get(a, ka, s), -1, 1.0, t, ka, -1, 1.0, 0, a, -1, 1, i)
            elif g == 2:
                r = _q(jobs.get(a, ka, s), jobs.get(b, kb, s), al, t, ka, kb, al, 1 - al, a, b, 2, i)
            else:
                if first[i]:
                    r = _q(jobs.get(a, ka, s), U(b, "b"), al, t, ka, -1, al, 0, a, b, 3, i)
                else:
                    r = _q(U(a, "a"), U(b, "b"), al, t, -1, -1, 0, 0, a, b, 3, i)
            rows.append(r)
        out[f"G{g}"] = _table(rows)
    return out


def grid_queries(s: str, A: dict, jobs: Jobs, conds: list[tuple[float, int]]) -> dict:
    """Every pair x every condition, registered(a)+registered(b) (RQ1 map, H2)."""
    P, key = A["pairs"][s], A["key_of"]
    rows = []
    for ci, (al, t) in enumerate(conds):
        for i, (a, b) in enumerate(P):
            a, b = int(a), int(b)
            ka, kb = int(key[a]), int(key[b])
            rows.append(_q(jobs.get(a, ka, s), jobs.get(b, kb, s), al, t, ka, kb, al, 1 - al, a, b, ci, i))
    return _table(rows)


def bank_queries(cfg: dict, A: dict, B: np.ndarray, jobs: Jobs, rng) -> tuple[dict, list]:
    """240k TR queries: 48 TASKs = T(4) x alpha bin(3) x source group(4), §5.5."""
    key = A["key_of"]
    tr = np.flatnonzero(A["split_of"] == 0)
    perm = rng.permutation(tr)
    n_d0 = cfg["decode_jobs"]["TR"]["D0"]
    n_u = cfg["decode_jobs"]["TR"]["unregistered"]
    d0_set, u_set = perm[:n_d0], perm[n_d0:n_d0 + n_u]
    unreg = unregistered_ids(cfg, "TR")
    u_key = {int(u): int(unreg[i % len(unreg)]) for i, u in enumerate(rng.permutation(u_set))}
    G = cfg["bank"]["source_groups"]
    by_g = [tr[key[tr] % G == g] for g in range(G)]
    d0_g = [d0_set[d0_set % G == g] for g in range(G)]
    u_g = [u_set[u_set % G == g] for g in range(G)]
    per = cfg["bank"]["per_task"]
    mix = cfg["bank"]["s_mix"]
    n2 = int(round(per * mix["2"]))
    n1 = int(round(per * mix["1"]))
    n0 = per - n2 - n1
    types1 = ["R", "R+D0", "R+U"]
    types0 = ["D0", "D0+D0", "U", "U+U"]
    tasks, rows = [], []
    T_list = [TRANSFORMS.index(t) for t in cfg["conditions"]["main_T"]]
    bins = cfg["conditions"]["bank_alpha_bins"]
    lo_r, hi_r = cfg["conditions"]["bank_alpha_range"]
    if bins[0][0] != lo_r or bins[-1][1] != hi_r or any(a[1] != b[0] for a, b in zip(bins, bins[1:])):
        raise ValueError("bank_alpha_bins must tile bank_alpha_range contiguously")
    code_tr = BUCKET_CODE["TR"]

    def other(pool, a):
        while True:
            b = int(rng.choice(pool))
            if b != a:
                return b

    for t in T_list:
        for bi, (lo, hi) in enumerate(bins):
            for g in range(G):
                tid = len(tasks)
                tasks.append({"task": tid, "t": TRANSFORMS[t], "alpha_bin": [lo, hi], "group": g})
                plan = ["RR"] * n2 + [types1[i % 3] for i in range(n1)] + [types0[i % 4] for i in range(n0)]
                for typ in plan:
                    al = float(rng.uniform(lo, hi))
                    if typ == "RR":
                        a = int(rng.choice(by_g[g])); ka = int(key[a])
                        while True:
                            b = other(tr, a); kb = int(key[b])
                            if kb != ka and B[ka, kb] == code_tr:
                                break
                        r = _q(jobs.get(a, ka, "TR"), jobs.get(b, kb, "TR"), al, t, ka, kb, al, 1 - al, a, b, tid, -1)
                    elif typ == "R":
                        a = int(rng.choice(by_g[g])); ka = int(key[a])
                        r = _q(jobs.get(a, ka, "TR"), -1, 1.0, t, ka, -1, 1.0, 0, a, -1, tid, -1)
                    elif typ == "R+D0":
                        a = int(rng.choice(by_g[g])); ka = int(key[a]); b = other(d0_set, a)
                        r = _q(jobs.get(a, ka, "TR"), jobs.get(b, D0, "TR"), al, t, ka, -1, al, 0, a, b, tid, -1)
                    elif typ == "R+U":
                        a = int(rng.choice(by_g[g])); ka = int(key[a]); b = other(u_set, a)
                        r = _q(jobs.get(a, ka, "TR"), jobs.get(b, u_key[b], "TR"), al, t, ka, -1, al, 0, a, b, tid, -1)
                    elif typ == "D0":
                        a = int(rng.choice(d0_g[g]))
                        r = _q(jobs.get(a, D0, "TR"), -1, 1.0, t, -1, -1, 0, 0, a, -1, tid, -1)
                    elif typ == "D0+D0":
                        a = int(rng.choice(d0_g[g])); b = other(d0_set, a)
                        r = _q(jobs.get(a, D0, "TR"), jobs.get(b, D0, "TR"), al, t, -1, -1, 0, 0, a, b, tid, -1)
                    elif typ == "U":
                        a = int(rng.choice(u_g[g]))
                        r = _q(jobs.get(a, u_key[a], "TR"), -1, 1.0, t, -1, -1, 0, 0, a, -1, tid, -1)
                    else:
                        a = int(rng.choice(u_g[g])); b = other(u_set, a)
                        r = _q(jobs.get(a, u_key[a], "TR"), jobs.get(b, u_key[b], "TR"), al, t, -1, -1, 0, 0, a, b, tid, -1)
                    rows.append(r)
    # every TR latent gets its registered decode even if no query drew it (decode table is fixed by plan)
    for u in tr:
        jobs.get(int(u), int(key[u]), "TR")
    for u in d0_set:
        jobs.get(int(u), D0, "TR")
    for u in u_set:
        jobs.get(int(u), u_key[int(u)], "TR")
    return _table(rows), tasks


def ensure_paired_registered(A: dict, jobs: Jobs) -> None:
    for s in PAIRED:
        for a, b in A["pairs"][s]:
            jobs.get(int(a), int(A["key_of"][a]), s)
            jobs.get(int(b), int(A["key_of"][b]), s)
            if s in ("DV", "CA", "FI"):
                jobs.get(int(a), D0, s)
                jobs.get(int(b), D0, s)


# ---------------------------------------------------------------- build & checks
def build(cfg: dict, captions: list[tuple[int, str]], out_dir: Path | str) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    progress.log("manifests: splitting captions")
    sp = split_latents(captions, cfg)
    progress.log("manifests: keys and combo buckets (1024x1024)")
    keys = make_keys(cfg)
    B = bucket_matrix(cfg)
    A = assign(cfg, sp["latents"], B)
    jobs = Jobs()
    rng = np.random.default_rng([cfg["seeds"]["master"], 3])
    q: dict[str, dict] = {}
    for s in ["DV", "CA", "FI"]:
        progress.log(f"manifests: groups {s}")
        for g, tab in group_queries(cfg, s, A, jobs, rng).items():
            q[f"{s}_{g}"] = tab
    ensure_paired_registered(A, jobs)
    c = cfg["conditions"]
    progress.log("manifests: RQ1 map grid and H2 grids")
    q["MAP"] = grid_queries("FI", A, jobs, grid(c["map_alpha"], c["main_T"]))
    q["H2d"] = grid_queries("H2d", A, jobs, grid(c["map_alpha"], c["h2_T"]))
    q["H2f"] = grid_queries("H2f", A, jobs, grid(c["map_alpha"], c["h2_T"]))
    progress.log("manifests: 48-task training bank (240,000 queries)")
    q["BANK"], tasks = bank_queries(cfg, A, B, jobs, rng)
    J = jobs.array()
    files = []
    np.save(out / "keys.npy", keys); files.append(out / "keys.npy")
    np.save(out / "combo_bucket.npy", B); files.append(out / "combo_bucket.npy")
    np.savez(out / "assignment.npz", key_of=A["key_of"], split_of=A["split_of"],
             **{f"pairs_{s}": v for s, v in A["pairs"].items()}); files.append(out / "assignment.npz")
    np.save(out / "decode_jobs.npy", J); files.append(out / "decode_jobs.npy")
    for name, tab in q.items():
        p = out / f"queries_{name}.npz"
        np.savez(p, **tab); files.append(p)
    (out / "latents.json").write_text(json.dumps(sp["latents"], ensure_ascii=False), encoding="utf-8")
    (out / "e0_prompts.json").write_text(json.dumps(sp["e0"], ensure_ascii=False), encoding="utf-8")
    (out / "bank_tasks.json").write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    files += [out / "latents.json", out / "e0_prompts.json", out / "bank_tasks.json"]
    summary = check(cfg, keys, B, A, J, q)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    files.append(out / "summary.json")
    progress.log(f"manifests: {len(J)} decode jobs, checks passed")
    return files


def check(cfg, keys, B, A, J, q) -> dict:
    """Assertions that tie manifests to the plan's counts and isolation rules."""
    m = cfg["keys"]["registered"]
    assert len(np.unique(keys, axis=0)) == len(keys)
    counts = {}
    for si, s in enumerate(SPLIT_ORDER):
        rows = J[J[:, 2] == si]
        d0 = int((rows[:, 1] == D0).sum())
        reg = int(((rows[:, 1] >= 0) & (rows[:, 1] < m)).sum())
        un = int((rows[:, 1] >= m).sum())
        counts[s] = {"D0": d0, "registered": reg, "unregistered": un}
        exp = cfg["decode_jobs"][s]
        assert counts[s] == exp, f"{s} decode counts {counts[s]} != {exp}"
        if un:
            allowed = set(unregistered_ids(cfg, s).tolist())
            assert set(rows[rows[:, 1] >= m][:, 1].tolist()) <= allowed, f"{s} unregistered leak"
    for s in PAIRED:
        P = A["pairs"][s]
        ka, kb = A["key_of"][P[:, 0]], A["key_of"][P[:, 1]]
        assert (ka != kb).all()
        assert (B[ka, kb] == BUCKET_CODE[COMBO_BUCKET_OF[s]]).all(), f"{s} combo bucket"
    bank = q["BANK"]
    two = bank["id2"] >= 0
    assert (B[bank["id1"][two], bank["id2"][two]] == BUCKET_CODE["TR"]).all()
    assert len(bank["t"]) == 240000
    n = {k: int(len(v["t"])) for k, v in q.items()}
    for s, per in (("DV", 2000), ("CA", 20000), ("FI", 10000)):
        for g in range(4):
            assert n[f"{s}_G{g}"] == per
    assert n["MAP"] == 10000 * 76 and n["H2d"] == 2000 * 38 and n["H2f"] == 2000 * 38
    tr_lat = set(np.flatnonzero(A["split_of"] == 0).tolist())
    assert set(bank["lat_a"].tolist()) <= tr_lat
    return {"decode_counts": counts, "queries": n, "decode_total": int(len(J))}
