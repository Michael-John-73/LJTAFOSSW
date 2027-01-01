"""Study configuration loading and strict schema validation.

Unknown keys, missing keys, wrong types and placeholder strings are errors.
Semantic checks tie the configuration to the counts in 가설_실험계획.md.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
STUDY_PATH = CONFIG_DIR / "study.json"

NUM = (int, float)
STR, INT, BOOL = str, int, bool
LIST_NUM = ("list", NUM)
LIST_INT = ("list", int)
LIST_STR = ("list", str)

SCHEMA: dict[str, Any] = {
    "study_id": STR,
    "protocol_version": STR,
    "paths": {k: STR for k in [
        "root", "ss_repo", "sd_ckpt", "sd_diffusers", "extractor", "coco_captions",
        "coco_val_images", "coco_val_instances", "ss_train_dir", "ss_val_dir", "manifests",
        "latents", "images", "features", "runs", "logs", "state"]},
    "seeds": {"master": INT, "ss_finetune": INT, "judges": LIST_INT,
              "primary_judge_seed": INT, "bootstrap": INT},
    "generation": {"resolution": INT, "guidance_scale": NUM, "steps": INT, "scheduler": STR,
                   "latent_scaling_factor": NUM, "e0_prompts": INT},
    "ss_official": {"batch_size": INT, "img_size": INT, "loss_i": STR, "loss_w": STR,
                    "lambda_i": NUM, "lambda_w": NUM, "optimizer": STR, "steps": INT,
                    "warmup_steps": INT, "num_bits": INT, "log_freq": INT, "save_img_freq": INT,
                    "train_images": INT, "val_images": INT, "official_val_keys": INT,
                    "light_val_images": INT},
    "keys": {"registered": INT, "unregistered": INT, "bits": INT},
    "splits": {k: INT for k in ["TR", "DV", "CA", "FI", "H2d", "H2f"]},
    "combo_buckets": {k: NUM for k in ["TR", "DV", "CA", "FI"]},
    "decode_jobs": {s: {"D0": INT, "registered": INT, "unregistered": INT}
                    for s in ["TR", "DV", "CA", "FI", "H2d", "H2f"]},
    "conditions": {"main_alpha": LIST_NUM, "main_T": LIST_STR, "map_alpha": LIST_NUM,
                   "h2_T": LIST_STR, "bank_alpha_range": LIST_NUM,
                   "bank_alpha_bins": ("list", list)},
    "bank": {"per_task": INT, "source_groups": INT, "s_mix": {"2": NUM, "1": NUM, "0": NUM}},
    "judges": {"candidates_L": INT, "token_hidden": INT, "token_out": INT, "pair_hidden": INT,
               "ratio_hidden": INT, "ratio_loss_weight": NUM, "capacity_tolerance": NUM,
               "fomaml": {"tasks_per_step": INT, "support": INT, "query": INT, "inner_lr": NUM,
                          "inner_steps": INT, "outer_lr": NUM, "steps": INT},
               "rls_lambdas": LIST_NUM, "flops_tolerance": NUM},
    "calibration": {"target_rate": NUM, "max_errors_per_group": INT, "h1_family_size": INT,
                    "aux_family_size": INT, "alpha": NUM},
    "statistics": {"bootstrap": INT, "permutation": INT, "holm_alpha": NUM,
                   "target_margin_pp": NUM},
    "h2": {"l2": NUM, "brier_margin": NUM, "ece_bins": INT, "ece_max": NUM,
           "min_class_pairs": INT},
    "e0_gate": {"vae_max_abs_diff": NUM, "extractor_max_abs_diff": NUM, "bit_acc_min": NUM, "psnr_range": LIST_NUM,
                "ssim_min": NUM, "storage_margin_gb": NUM},
    "gpu": {"vram_fraction": NUM, "batch_candidates": LIST_INT},
}

PLACEHOLDERS = ("TODO", "TBD", "FIXME", "XXX", "???")
KNOWN_T = {"none", "jpeg80", "jpeg50", "resize05", "jpeg35", "resize05_jpeg50"}


class ConfigError(ValueError):
    pass


def _check(node: Any, schema: Any, path: str, errors: list[str]) -> None:
    if isinstance(schema, dict):
        if not isinstance(node, dict):
            errors.append(f"{path}: expected object")
            return
        for k in node:
            if k not in schema:
                errors.append(f"{path}.{k}: unknown key")
        for k, sub in schema.items():
            if k not in node:
                errors.append(f"{path}.{k}: missing")
            else:
                _check(node[k], sub, f"{path}.{k}", errors)
        return
    if isinstance(schema, tuple) and schema[0] == "list":
        if not isinstance(node, list) or not node:
            errors.append(f"{path}: expected non-empty list")
            return
        for i, v in enumerate(node):
            if isinstance(v, bool) or not isinstance(v, schema[1]):
                errors.append(f"{path}[{i}]: wrong type")
            if isinstance(v, str) and any(p in v.upper() for p in PLACEHOLDERS):
                errors.append(f"{path}[{i}]: placeholder")
        return
    if node is None:
        errors.append(f"{path}: null")
        return
    if isinstance(node, bool) and schema is not BOOL:
        errors.append(f"{path}: bool not allowed")
        return
    if not isinstance(node, schema):
        errors.append(f"{path}: expected {schema}")
        return
    if isinstance(node, str) and any(p in node.upper() for p in PLACEHOLDERS):
        errors.append(f"{path}: placeholder")
    if isinstance(node, float) and not math.isfinite(node):
        errors.append(f"{path}: non-finite")


def semantic_errors(cfg: dict) -> list[str]:
    e: list[str] = []
    sp = cfg["splits"]
    if sum(sp.values()) != 92000:
        e.append(f"splits sum {sum(sp.values())} != 92000")
    if any(v % 2 for k, v in sp.items() if k != "TR"):
        e.append("paired splits must be even")
    if abs(sum(cfg["combo_buckets"].values()) - 1.0) > 1e-9:
        e.append("combo_buckets must sum to 1")
    dj = cfg["decode_jobs"]
    tot = {t: sum(dj[s][t] for s in dj) for t in ("D0", "registered", "unregistered")}
    if tot != {"D0": 72000, "registered": 92000, "unregistered": 52000}:
        e.append(f"decode totals {tot} != 72k/92k/52k")
    for s in dj:
        if dj[s]["registered"] != sp[s]:
            e.append(f"{s}: registered decodes must equal latents")
    for s in ("DV", "CA", "FI"):
        n_pairs = sp[s] // 2
        if dj[s]["D0"] != 2 * n_pairs or dj[s]["unregistered"] != 3 * n_pairs // 2:
            e.append(f"{s}: G0/G1/G3 construction needs D0=2N, unregistered=1.5N")
    k = cfg["keys"]
    if k["unregistered"] % 4:
        e.append("unregistered keys must split into 4 exclusive blocks")
    c = cfg["conditions"]
    if len(c["main_alpha"]) * len(c["main_T"]) != 20:
        e.append("main conditions must be 20")
    if len(c["map_alpha"]) != 19 or len(c["map_alpha"]) * len(c["main_T"]) != 76:
        e.append("map conditions must be 19x4=76")
    if len(c["map_alpha"]) * len(c["h2_T"]) != 38:
        e.append("H2 conditions must be 38")
    for t in c["main_T"] + c["h2_T"]:
        if t not in KNOWN_T:
            e.append(f"unknown transform {t}")
    if set(c["main_T"]) & set(c["h2_T"]):
        e.append("H2 transforms must be unseen in training/calibration")
    b = cfg["bank"]
    n_tasks = len(c["main_T"]) * len(c["bank_alpha_bins"]) * b["source_groups"]
    if n_tasks != 48 or n_tasks * b["per_task"] != 240000:
        e.append("bank must be 48 tasks x 5000")
    if abs(sum(b["s_mix"].values()) - 1.0) > 1e-9:
        e.append("s_mix must sum to 1")
    j = cfg["judges"]
    if j["candidates_L"] != 32:
        e.append("candidates_L fixed at 32 (529 sets)")
    cal = cfg["calibration"]
    if cal["h1_family_size"] != 4 * len(cfg["seeds"]["judges"]):
        e.append("H1 family (per method I, J) must be 4 groups x seeds = 12")
    if cal["aux_family_size"] != 6 * 4 * len(cfg["seeds"]["judges"]) + 2 * 4:
        e.append("aux family must be 6x4x3 + 2x4 = 80")
    if cfg["seeds"]["primary_judge_seed"] not in cfg["seeds"]["judges"]:
        e.append("primary seed must be one of judge seeds")
    so = cfg["ss_official"]
    if so["batch_size"] * so["steps"] > so["train_images"]:
        e.append("official loader draws batch*steps images without replacement")
    return e


def validate(cfg: dict) -> None:
    errors: list[str] = []
    _check(cfg, SCHEMA, "study", errors)
    if not errors:
        errors += semantic_errors(cfg)
    if errors:
        raise ConfigError("config invalid:\n  " + "\n  ".join(errors))


def load(path: Path | str = STUDY_PATH) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    validate(cfg)
    return cfg


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()
