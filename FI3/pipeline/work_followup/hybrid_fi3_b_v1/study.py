"""FI3 immutable design and local I/O. No experiment runs on import."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import os
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(os.environ.get("FI3_OUTPUT", ROOT.parent.parent / "fi3-historical-run")).resolve()
V1 = HERE.parent / "hybrid_fi2_v1"
V2 = HERE.parent / "hybrid_fi2_v2"
SRC = ROOT / "src"
CUDA_SRC = ROOT / "cuda_adapters"
for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE",
            "PIP_NO_INDEX", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[key] = "1"
sys.path[:0] = [str(SRC), str(V1)]
import prc_ss
# We load the CUDA adapters in this process before we import the generator.
prc_ss.__path__.insert(0, str(CUDA_SRC))
from prc_ss import progress
from ss_followup.common import (read_json, write_json, sha256_file, sha256_json,
                                sha256_array, load_npz, save_npz)
from hybrid_data import BASE, OLD, LS, SEEDS, GROUPS, JOINT

N = 45000
K = 7
B = tuple(f"B_s{s}" for s in SEEDS)
REF = (*JOINT, "R0")
NEW = tuple(m+"_k7" for m in REF)
RAW = (*B, *REF)
ALL = (*RAW, *NEW)
ORIGIN = {m: m.removesuffix("_k7") for m in ALL}
PROTOCOL = BASE / "protocol/protocol.json"
OLD_LOCK = BASE / "lock/evaluation_lock.json"
V1CAL = V1 / "results/calibration.json"
V2CAL = V2 / "results/calibration.json"
SPLITS_OLD = ("CA2", "FI2", "H2d2", "H2f2")
PREV = BASE / "data"
LOCK = OUT / "lock.json"
BRANCHES = {"original": dict(tests=9, bounds=28, methods=list(RAW)),
            "expanded": dict(tests=15, bounds=44, methods=list(ALL))}
DESIGN = dict(study="hybrid_fi3_b_v1", n=N, independent_sources=2*N,
              shared_queries_per_group=N, groups=list(GROUPS), seeds=list(SEEDS),
              primary=list(B), locked=list(REF), matched=list(NEW), arms=ORIGIN,
              calibration=dict(split="CA2", per_group=40000, k=K,
                               rule="strict score > max of group (k+1)th wrong scores"),
              alpha=.05, original_floor=.05, target=.055, far=.001,
              branches=BRANCHES, bootstrap=dict(draws=20000, seed=90503),
              split_seed=90501, synth_seed=90502, batch=4096,
              missing="stop, retain the registered denominator and source IDs",
              joint_success="expanded, every B lower bound > .055, all 12 paired wins and 44 FAR bounds",
              unregistered_key_block="FI", conditions="archived main_conditions",
              independent_unit="source pair, fixed models, no FI2 pooling")


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def freeze(path, value):
    if path.is_file():
        need(read_json(path) == value, f"Locked object differs: {path}")
    else:
        write_json(path, value)
    return sha256_file(path)


def rel(path):
    return path.relative_to(ROOT).as_posix()


def index(paths):
    return {rel(f): sha256_file(f) for f in sorted(set(paths))}


def checked(path, expected):
    need(path.is_file() and sha256_file(path) == expected, f"Missing or changed: {path}")


def old_pair_file(split):
    area = "sealed/pairs" if split in ("FI2", "H2f2") else "manifests"
    return PREV / area / f"pairs_{split}.npz"


def ca_file(g):
    return V1 / "results/predictions" / f"CA2_{g}.npz"


def ca_label(g):
    return PREV / "manifests" / f"queries_CA2_{g}.npz"


def weight(m):
    if m in B:
        return V1 / "results/models" / (m.replace("B_", "H1_")+".pt")
    return OLD / "models_judges" / (m+".pt")


def code_index():
    files = [*HERE.glob("*.py"), HERE/"run.ps1", *[CUDA_SRC / (n+".py")
             for n in ("progress", "sd_gen", "ss_official")],
             *[V1 / (n+".py") for n in ("hybrid_data", "hybrid_model", "hybrid_stats")],
             *[SRC / "configs" / (n+".json") for n in ("study", "followup")]]
    for pkg in ("prc_ss", "ss_followup"):
        files += list((SRC / pkg).glob("*.py"))
    return index(files)


def historical_index():
    man = OLD / "data/manifests"
    files = [PROTOCOL, OLD_LOCK, V1CAL, V2CAL, LS/"selection_lock.json",
             V1/"results/design.json", V2/"results/design.json",
             man/"keys.npy", man/"assignment.npz", man/"latents.json", man/"e0_prompts.json",
             PREV/"manifests/sources.json", PREV/"manifests/summary.json",
             *(old_pair_file(s) for s in SPLITS_OLD), *man.glob("queries_*.npz"),
             *(weight(m) for m in (*B, *JOINT)),
             *(ca_file(g) for g in GROUPS), *(ca_label(g) for g in GROUPS)]
    return index(files)


def validate_archive(files):
    v1, v2, old = map(read_json, (V1CAL, V2CAL, OLD_LOCK))
    for folder, cal in ((V1, v1), (V2, v2)):
        checked(folder/"results/design.json", cal["design_sha256"])
        need(read_json(folder/"results/status.json")["state"] == "COMPLETE", str(folder))
    checked(PROTOCOL, old["protocol_sha"])
    design = read_json(V2 / "results/design.json")["files"]
    for p in [OLD/"data/manifests/keys.npy", *(ca_file(g) for g in GROUPS),
              *(ca_label(g) for g in GROUPS), V1/"hybrid_model.py", V1/"hybrid_data.py",
              SRC/"prc_ss/judges.py", SRC/"prc_ss/cands.py"]:
        checked(p, design[rel(p)])
    for m in B:
        orig = m.replace("B_", "H1_")
        need(files[rel(weight(m))] == v1["weights"][orig], f"Wrong H1 weights {m}")
    for m in JOINT:
        need(files[rel(weight(m))] == old["models"][m], f"Wrong J weights {m}")
    summary = read_json(PREV/"manifests/summary.json")
    need(sha256_json(summary["hashes"]) == old["tables_sha"], "Prior tables changed")


def read_lock():
    value = read_json(LOCK)
    checked(LOCK, read_json(OUT/"lock_receipt.json")["sha256"])
    need(value["design"] == DESIGN and value["code"] == code_index(),
         "Protocol or implementation changed after locking")
    need(value["archive"] == historical_index(), "Archived input changed after locking")
    return value
