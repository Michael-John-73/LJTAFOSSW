"""FI3-only source selection and CUDA rendering using the established FI2 pipeline."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit
import gc

import numpy as np
import torch

from study import (ROOT, SRC, OUT, OLD, PREV, PROTOCOL, SPLITS_OLD, GROUPS, N, DESIGN,
                   old_pair_file, code_index, historical_index, need, read_json, write_json, sha256_array, sha256_file,
                   sha256_json, save_npz, load_npz, freeze, checked, progress, LOCK, now)
from ss_followup.legacy import Legacy
from prc_ss.manifests import unregistered_ids

# A private instance keeps all FI3 paths and split names out of ss_followup.data.
spec = importlib.util.spec_from_file_location("ss_followup.fi3_data", SRC/"ss_followup/data.py")
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)
engine.SPLITS = engine.GROUPED = engine.SEALED = ("FI3",)
engine.ALL_SETS = engine.set_names("FI3")
PLAN = OUT/"plan.json"
MANIFEST = OUT/"manifest_receipt.json"
SEAL = OUT/"seal_receipt.json"
NAMES = tuple("FI3_"+g for g in GROUPS)
WIT = "google-research-datasets/wit"


class Run:
    def __init__(self):
        self.root, self.dir = OUT, OUT
        self.cfg = read_json(SRC/"configs/followup.json")
        self.cfg["data"]["required_sources"] = 2*N
        self.cfg["splits"] = {"FI3": N}
        self.cfg["seeds"].update(split=DESIGN["split_seed"], synth=DESIGN["synth_seed"])
        self.cfg["calibration"].update(family_size=44, descriptive_configs=[])
        self.proto = read_json(PROTOCOL)
        self.proto["split_access"]["FI3"] = ["generate", "feature-only inference", "sealed evaluation"]
        need(len(self.proto["main_conditions"]) == 20, "Invalid condition count")

    def protocol(self):
        return self.proto

    def d(self, name):
        p = OUT/name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def access(self, split, stage, purpose):
        need(split == "FI3" and stage == "make-data" and not SEAL.exists(), "Closed FI3 data")
        with (OUT/"access.log").open("a", encoding="utf-8") as f:
            print(now(), stage, split, purpose, file=f)

    def set_status(self, stage, status, paths, **kw):
        write_json(OUT/"generation.json", dict(stage=stage, status=status, **kw))


def legacy(data_root):
    lg = Legacy()
    shared = Path(data_root).resolve()
    paths = lg.cfg["paths"]
    for key, path in list(paths.items()):
        parts = path.replace("\\", "/")
        if "assets/" in parts:
            paths[key] = str(shared / parts.split("assets/", 1)[1])
        elif "work/" in parts:
            paths[key] = str(OLD / parts.split("work/", 1)[1])
    paths["root"] = str(OLD)
    lg.root, lg.man, lg.feat = OLD, OLD/"data/manifests", OLD/"data/features"
    lg.md, lg.res, lg.pred = OLD/"models_judges", OLD/"results", OLD/"results/predictions"
    base = read_json(PROTOCOL)["generation_inherited"]
    for key in ("generation", "ss_official"):
        need(lg.cfg[key] == base[key], f"Changed generation setting {key}")
    need(lg.M == 1024 and lg.L == 32, "Expected 1024 registered keys and top 32")
    return lg


def source_id(s):
    # In WIT the image URL, not its caption ID, identifies the source.
    url = urlsplit(str(s).strip())
    need(url.hostname and url.scheme.lower() in ("http", "https"), "Expected WIT image URL")
    path = unquote(url.path).replace(" ", "_")
    if url.hostname.lower() == "upload.wikimedia.org" and "/thumb/" in path:
        path = path.replace("/thumb/", "/", 1).rsplit("/", 1)[0]
    return url.hostname.lower() + path


def select(run, lg, manifests):
    cfg = run.cfg
    fields = cfg["data"]["caption_fields"]
    old = read_json(PREV/"manifests/sources.json")
    hashes = read_json(PREV/"manifests/summary.json")["hashes"]
    need(len(old) == 228000 and sha256_json(old) == hashes["sources"], "Prior source list mismatch")
    used = {source_id(r["source_id"]) for r in old}
    ex = engine.old_exclusions(lg, cfg)
    ex["texts"].update(engine.norm_text(r["caption"]) for r in old)
    ex["seeds"].update(int(r["seed"]) for r in old)
    del old
    count, removed, best = 0, 0, {}
    for path in manifests:
        rows, _ = engine.read_captions(str(path), fields)
        count += len(rows)
        for row in rows:
            if any(row.get(k) is None or not str(row[k]).strip() for k in fields):
                removed += 1
                continue
            r = {k:str(row[k]).strip() for k in fields}
            need(r["dataset"].casefold() == WIT and r["version"].casefold() == "wit_v1",
                 "FI3 prespecifies the same WIT v1 population as FI2")
            r["dataset"] = WIT
            sid = source_id(r["source_id"])
            if sid in used or not engine.norm_text(r["caption"]):
                removed += 1
                continue
            key = (engine._cid_key(r["caption_id"]), r["source_id"], r["caption"], r["license"])
            if sid not in best or key < best[sid][0]:
                best[sid] = (key, r)
        del rows
    choices = {(WIT, r["source_id"]): r for _, r in best.values()}
    src, available, drop = engine.select_sources(cfg, choices, ex, N*2)
    info = dict(rows=count, incomplete_or_prior_id=removed, unique_new_ids=len(best),
                excluded=drop, eligible=available, required=2*N, shortage=max(0, 2*N-available))
    write_json(OUT/"source_counts.json", info)
    need(len(src) == 2*N, f"Insufficient eligible sources: {info}")
    for i, r in enumerate(src):
        r.update(uid=i, split="FI3", pair=i//2, side="ab"[i%2])
    need(len({r["seed"] for r in src}) == 2*N and
         not any(r["seed"] in ex["seeds"] for r in src), "Latent seed reuse")
    return src, info


def tables(run, lg, src):
    used, _ = engine.used_combos(lg)
    prev = read_json(PREV/"manifests/summary.json")["hashes"]["pairs"]
    for split in SPLITS_OLD:
        k = load_npz(old_pair_file(split))
        for col in ("ka", "kb"):
            need(sha256_array(k[col]) == prev[split][col], f"{split}: wrong key pairs")
        a, b = k["ka"], k["kb"]
        used[a,b] = used[b,a] = True
    i, j = np.triu_indices(lg.M, 1)
    pool = np.stack((i, j), 1)[~used[i,j]].astype(np.int32)
    keys = engine.pair_keys(run.cfg, pool, "FI3", N)
    other = unregistered_ids(lg.cfg, "FI")
    need(len(other) == 32, "Unexpected unregistered key block")
    jobs = engine.Jobs()
    groups = engine.group_tables(run.cfg, run.proto, "FI3", 0, keys, jobs, other)
    ix = np.arange(N, dtype=np.int32)
    seeds = np.array([r["seed"] for r in src], dtype=np.int64)
    pair = dict(pair=ix, uid_a=2*ix, uid_b=2*ix+1, ka=keys[:,0], kb=keys[:,1],
                seed_a=seeds[0::2], seed_b=seeds[1::2])
    jobs = jobs.array()
    digest = dict(sources=sha256_json(src), jobs=sha256_array(jobs),
                  pair={k:sha256_array(v) for k,v in pair.items()},
                  queries={k:{c:sha256_array(v) for c,v in q.items()} for k,q in groups.items()})
    summary = dict(ranges={"FI3":[0,2*N]}, queries={key:N for key in NAMES},
                   n_jobs=len(jobs), eligible_key_pairs=len(pool),
                   unique_key_pairs=len(np.unique(np.sort(keys, axis=1), axis=0)),
                   conditions={k:engine._cond_counts(q) for k,q in groups.items()},
                   hashes=digest, tables_sha=sha256_json(digest))
    return dict(summary=summary, jobs=jobs, sources=src, pairs={"FI3":pair}, tables=groups)


def write_inputs(run, t):
    files = [write_json(engine.sources_path(run), t["sources"]),
             write_json(engine.summary_path(run), t["summary"]),
             save_npz(engine.pairs_path(run, "FI3"), **t["pairs"]["FI3"])]
    for name, q in t["tables"].items():
        files.append(save_npz(engine.query_path(run, name), **q))
    path = engine.jobs_path(run)
    np.save(path, t["jobs"], allow_pickle=False)
    engine._part_done(run, "manifests", [*files, path], tables_sha=t["summary"]["tables_sha"])


def plan(run, lg, args):
    if PLAN.is_file() and not MANIFEST.exists():
        get_plan(run)
        return
    need(not PLAN.exists() and not LOCK.exists() and not MANIFEST.exists(),
         "Already planned. The source population is closed.")
    paths = [p.resolve(strict=True) for p in args.captions]
    need(len(set(paths)) == len(paths), "Repeated input file")
    manifests = {str(p):sha256_file(p) for p in paths}
    src, counts = select(run, lg, paths)
    for p in paths:
        checked(p, manifests[str(p)])
    t = tables(run, lg, src)
    schedule = engine.KeySchedule(t["jobs"], t["tables"])
    dec = engine.decoder_plan(lg, t["jobs"])
    storage = engine.storage_plan(run, lg, t, schedule)
    info = dict(caption_manifest=manifests, population=counts, tables_sha=t["summary"]["tables_sha"],
                data_root=str(args.data_root.resolve()), decoders=dec, storage=storage,
                n_jobs=len(t["jobs"]), code=code_index(), archive=historical_index(), source_seeds=DESIGN["synth_seed"])
    write_json(OUT/"requirements.json", info)
    blockers = dec["blockers"] + storage["blockers"]
    need(not blockers, " | ".join(blockers))
    write_inputs(run, t)
    info["manifest_outputs"] = engine._parts(run)["manifests"]["outputs"]
    digest = freeze(PLAN, info)
    freeze(MANIFEST, {"plan_sha256":digest})
    print(f"Planned {N} pairs. Peak budget {storage['need_gb_with_margin']:.2f} GiB")


def get_plan(run):
    p = read_json(PLAN)
    receipt = {"plan_sha256":sha256_file(PLAN)}
    if not MANIFEST.exists():
        need(not LOCK.exists(), "Missing plan receipt")
        freeze(MANIFEST, receipt)
    need(read_json(MANIFEST) == receipt, "Source plan changed")
    need(p["code"] == code_index(), "Source generation code changed after plan")
    engine._need_parts(run, "manifests")
    need(p["manifest_outputs"] == engine._parts(run)["manifests"]["outputs"], "Manifests changed")
    return p

def check_latents(run):
    lp, dp, bp = engine.latents_paths(run)
    arr = np.load(lp, mmap_mode="r")
    done = np.load(dp)
    rec = read_json(bp)
    bs = run.cfg["data"]["latent_block"]
    need(arr.shape == (2*N,4,64,64) and done.shape == (2*N,) and done.all(), "Incomplete latents")
    for lo in range(0, 2*N, bs):
        block = rec[str(lo//bs)]
        need(block["output_sha"] == sha256_array(arr[lo:lo+bs]), f"Corrupt latent block at {lo}")


def generate(run, lg, p, step):
    need(not SEAL.exists(), "Generation is sealed")
    stages = ("manifests","latents","decode","features","seal")
    engine._need_parts(run, *stages[:stages.index(step)])
    if step not in engine._parts(run):
        if step == "decode":
            check_latents(run)
        if step == "seal":
            for name in NAMES:
                features = np.load(engine.feature_path(run, name), mmap_mode="r")
                need(features.shape == (N,48) and features.dtype == np.float32, name)
        arg = SimpleNamespace(time_slice=engine.TimeSlice(float("inf")))
        ok = engine.PART_FN[step](run, lg, p, arg, None)
        need(ok, f"Incomplete {step}")
        gc.collect()
        torch.cuda.empty_cache()
    engine._need_parts(run, step)
    if step == "seal":
        freeze(SEAL, dict(lock=sha256_file(LOCK), plan=sha256_file(PLAN),
                          parts=sha256_file(OUT/"data/parts.json"),
                          index=sha256_file(OUT/"data/seal_index.json")))


def check_seal(run):
    receipt = read_json(SEAL)
    for item, path in [("lock",LOCK), ("plan", PLAN), ("parts",OUT/"data/parts.json"),
                       ("index",OUT/"data/seal_index.json")]:
        checked(path, receipt[item])
    engine._need_parts(run, *engine.PARTS)
    files = read_json(OUT/"data/seal_index.json")["files"]
    for name in NAMES:
        rec = files[name]
        need(rec["rows"] == N, name)
        checked(engine.query_path(run, name), rec["queries_sha256"])
        checked(engine.feature_path(run, name), rec["features_sha256"])
