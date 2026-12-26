from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from prc_ss import config, manifests


def _digest(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.iterdir()):
        if p.suffix == ".npz":
            with np.load(p) as z:
                for k in sorted(z.files):
                    h.update(k.encode()); h.update(np.ascontiguousarray(z[k]).tobytes())
        elif p.suffix in (".npy",):
            h.update(np.load(p).tobytes())
        else:
            h.update(p.read_bytes())
    return h.hexdigest()


class TestManifests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config.load()
        n = cls.cfg["generation"]["e0_prompts"] + sum(cls.cfg["splits"].values()) + 500
        cls.caps = [(100000 + i, f"synthetic caption {i}") for i in range(n)]

    def test_build_counts_isolation_determinism(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            manifests.build(self.cfg, self.caps, a)
            s = json.loads((Path(a) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s["decode_total"], 72000 + 92000 + 52000)
            self.assertEqual(s["queries"]["BANK"], 240000)
            lat = json.loads((Path(a) / "latents.json").read_text(encoding="utf-8"))
            e0 = json.loads((Path(a) / "e0_prompts.json").read_text(encoding="utf-8"))
            self.assertEqual(len(lat), 92000)
            self.assertFalse({x["image_id"] for x in e0} & {x["image_id"] for x in lat})
            with np.load(Path(a) / "queries_FI_G2.npz") as z:
                fi_lat = set(z["lat_a"].tolist()) | set(z["lat_b"].tolist())
            with np.load(Path(a) / "queries_BANK.npz") as z:
                bank_lat = set(z["lat_a"].tolist()) | set(z["lat_b"].tolist())
            fi_lat.discard(-1); bank_lat.discard(-1)
            self.assertFalse(fi_lat & bank_lat, "FI latents leak into the training bank")
            manifests.build(self.cfg, self.caps, b)
            self.assertEqual(_digest(Path(a)), _digest(Path(b)))


if __name__ == "__main__":
    unittest.main()
