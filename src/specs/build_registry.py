from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
DOC = {
    "paths": "가설_실험계획.md §4–5; src/README.md",
    "seeds": "가설_실험계획.md §3 (반복), §6",
    "generation": "가설_실험계획.md §4",
    "ss_official": "가설_실험계획.md §4 (공식 train() 기본값)",
    "keys": "가설_실험계획.md §5.1",
    "splits": "가설_실험계획.md §5.1",
    "combo_buckets": "가설_실험계획.md §5.1",
    "decode_jobs": "가설_실험계획.md §5.2",
    "conditions": "가설_실험계획.md §5.4",
    "bank": "가설_실험계획.md §5.5",
    "judges": "가설_실험계획.md §6; 기여도_입증_실험보완.md §4–5",
    "calibration": "가설_실험계획.md §7; 기여도_입증_실험보완.md §9",
    "statistics": "가설_실험계획.md §8",
    "h2": "가설_실험계획.md §3, §8",
    "e0_gate": "가설_실험계획.md §9",
    "gpu": "src/README.md (VRAM 자동 배치)",
    "study_id": "가설_실험계획.md 제목",
    "protocol_version": "가설_실험계획_변경기록.md",
}

BLOCK_USE = {"paths", "decode_jobs", "splits", "combo_buckets", "bank.s_mix", "ss_official", "e0_gate"}


def leaves(d, pre=""):
    for k, v in d.items():
        p = f"{pre}.{k}" if pre else k
        if isinstance(v, dict) and p not in ("bank.s_mix",) and not p.startswith(("decode_jobs.", "combo_buckets")):
            yield from leaves(v, p)
        else:
            yield p, v


def main() -> int:
    cfg = json.loads((SRC / "configs" / "study.json").read_text(encoding="utf-8"))
    code = {p: p.read_text(encoding="utf-8") for p in sorted(SRC.rglob("*.py"))
            if "tests" not in p.parts and p.name not in (Path(__file__).name, "config.py")}
    rows, unused = [], []
    for key, val in leaves(cfg):
        last = key.split(".")[-1]
        pat = re.compile(rf"""["']{re.escape(last)}["']""")
        users = sorted({str(p.relative_to(SRC)).replace("\\", "/") for p, t in code.items() if pat.search(t)})
        block = any(key == b or key.startswith(b + ".") for b in BLOCK_USE)
        if not users and not block:
            unused.append(key)
        rows.append({"key": key, "value": json.dumps(val, ensure_ascii=False), "section": DOC[key.split(".")[0]],
                     "used_in": ";".join(users) if users else ("(block)" if block else "UNUSED")})
    out = SRC / "specs" / "parameter_registry.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} keys -> {out}")
    if unused:
        print("UNUSED:", ", ".join(unused))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
