"""We replay frozen FI3 decisions and paired analyses in separate output directories."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE, help="Extracted FI3 data folder")
    p.add_argument("--features", type=Path, help="Alternate directory with four FI3_G*.npy arrays")
    p.add_argument("--out", type=Path, required=True, help="New directory outside the input folder")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--judge-batch-size", type=int)
    args = p.parse_args()
    root = args.root.resolve(strict=True)
    out = args.out.resolve()
    if out.exists() or out.is_relative_to(root):
        p.error("A new --out directory outside the input folder is required")
    common = ["--root", str(root), "--device", args.device]
    pred = out / "scoring"
    extras = []
    for name in ("features", "batch_size", "judge_batch_size"):
        value = getattr(args, name)
        if value is not None:
            extras.extend(["--" + name.replace("_", "-"), str(value)])
    for script, options in [
        ("predict_fi3.py", ["--out", str(pred), *extras]),
        ("analyze_fi3.py", ["--predictions", str(pred / "predictions"), "--out", str(out / "analysis")]),
    ]:
        cmd = [sys.executable, "-B", str(HERE / script), *common, *options]
        print(subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, check=True)
    print("FI3 report:", out / "analysis" / "report.md")


if __name__ == "__main__":
    main()
