"""We check portable input digests separately from the historical evaluation lock."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def verify_inputs(*manifests, only=None):
    seen = set()
    for filename in manifests:
        path = ROOT / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing {filename}. Extract the archives together as described in README.md.")
        for line in path.read_text(encoding="utf8").splitlines():
            digest, name = line.split("  ", 1)
            if only is not None and name not in only:
                continue
            seen.add(name)
            file = (ROOT / name).resolve()
            if not file.is_relative_to(ROOT) or not file.is_file():
                raise ValueError(f"Missing or invalid release path {name}")
            if sha256(file.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Input digest mismatch for {name}")
    if only is not None and seen != only:
        raise ValueError(f"Missing manifest entries for {only - seen}")
