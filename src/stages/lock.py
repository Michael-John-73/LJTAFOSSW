from __future__ import annotations

from pathlib import Path

from _common import SRC, Stage, args, models_dir

from prc_ss import progress
from prc_ss.state import sha256_file


def main() -> None:
    args()
    with Stage("LOCK", None, "잠금") as S:
        cfg = S.cfg
        files = sorted(p for p in SRC.rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".ps1")
                       and "__pycache__" not in p.parts)
        files += sorted(p for p in Path(cfg["paths"]["manifests"]).iterdir() if p.is_file())
        md = models_dir(cfg)
        files += sorted(p for p in md.iterdir() if p.suffix in (".pt", ".json", ".npy"))
        lo = Path(cfg["paths"]["state"]) / "live_overrides.json"
        if lo.exists():
            files.append(lo)
        if not (md / "tau.json").exists():
            raise FileNotFoundError("tau.json missing")
        hashes = {str(p): sha256_file(p) for p in progress.bar(files, desc="hash locked files", unit="file")}
        S.state.set_lock(hashes)
        S.state.change("LOCK", f"{len(hashes)} files locked")
        out = S.write("lock_manifest.json", hashes)
        S.state.finish("LOCK", "TECH_PASS", [out], note=f"{len(hashes)} files locked")
        progress.log(f"LOCK TECH_PASS ({len(hashes)} files)")


if __name__ == "__main__":
    main()
