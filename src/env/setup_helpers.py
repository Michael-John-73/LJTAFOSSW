from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from prc_ss import config


def hascuda() -> int:
    try:
        import torch
    except ImportError:
        return 1
    return 0 if torch.cuda.is_available() else 1


def check() -> int:
    import diffusers
    import numpy
    import omegaconf
    import pytorch_lightning
    import scipy
    import torch
    import transformers
    print(f"python {sys.version.split()[0]}  torch {torch.__version__} (cuda {torch.version.cuda})  "
          f"numpy {numpy.__version__}  scipy {scipy.__version__}  pl {pytorch_lightning.__version__}  "
          f"omegaconf {omegaconf.__version__}  diffusers {diffusers.__version__}  transformers {transformers.__version__}")
    if not torch.cuda.is_available():
        print("!! torch.cuda.is_available() is False")
        return 1
    x = torch.randn(2048, 2048, device="cuda")
    v = float((x @ x).sum())
    torch.cuda.synchronize()
    pr = torch.cuda.get_device_properties(0)
    print(f"cuda ok: {pr.name} sm_{pr.major}{pr.minor} {pr.total_memory / 2**30:.1f} GiB (matmul sum {v:.1f})")
    from prc_ss import ss_official
    ss_official._import_official(config.load()["paths"]["ss_repo"])
    print("official Stable Signature modules import ok")
    return 0


def sd() -> int:
    from huggingface_hub import hf_hub_download, snapshot_download
    P = config.load()["paths"]
    snap = Path(P["sd_diffusers"])
    rev = snap.name
    repo = snap.parents[1].name.removeprefix("models--").replace("--", "/")
    got = snapshot_download(repo, revision=rev, cache_dir=str(snap.parents[2]), allow_patterns=[
        "model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "unet/*.safetensors",
        "unet/*.json", "vae/*.safetensors", "vae/*.json", "feature_extractor/*"])
    if Path(got).resolve() != snap.resolve():
        print(f"!! snapshot at {got}, study.json expects {snap}")
        return 1
    ck = Path(P["sd_ckpt"])
    p = hf_hub_download(repo, ck.name, revision=rev, local_dir=str(ck.parent))
    print(f"diffusers {got}\nckpt {p}")
    return 0


def tests() -> int:
    st = Path(config.load()["paths"]["state"])
    st.mkdir(parents=True, exist_ok=True)
    log = st / "unit_tests.log"
    p = subprocess.Popen([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=SRC,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    with log.open("w", encoding="utf-8") as f:
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
    rc = p.wait()
    h = hashlib.sha256(log.read_bytes()).hexdigest()[:16]
    (st / "unit_tests.status").write_text(f"{'PASS' if rc == 0 else 'FAIL'} "
                                          f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {h}\n", encoding="utf-8")
    print(f"unit tests {'PASS' if rc == 0 else 'FAIL'} -> {log}")
    return rc


if __name__ == "__main__":
    cmds = {"hascuda": hascuda, "check": check, "sd": sd, "tests": tests}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        sys.exit(f"usage: setup_helpers.py {'|'.join(cmds)}")
    sys.exit(cmds[sys.argv[1]]())
