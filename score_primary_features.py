"""We rescore the FI2 queries from saved extractor features and frozen judges."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
import torch

from recount import BASE, GROUPS, upper
from scoring import cands, judges
from scoring.stats import full_match, select_tau, wrong_scores


def read_split(root, split, group):
    folder = root / BASE / "data"
    if split == "FI2":
        feat, query = folder / "sealed/features", folder / "sealed/queries"
    else:
        feat, query = folder / "features", folder / "manifests"
    features = torch.as_tensor(np.load(feat / f"{split}_{group}.npy"),
                               dtype=torch.float32, device="cuda")
    with np.load(query / f"queries_{split}_{group}.npz", allow_pickle=False) as records:
        a, b = (torch.as_tensor(records[key], dtype=torch.long, device="cuda")
                for key in ("id1", "id2"))
    return features, a, b


@torch.inference_mode()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    study = root / BASE
    if args.output.exists():
        parser.error("Use a new output path.")
    if not torch.cuda.is_available():
        parser.error("A CUDA-enabled PyTorch installation and an NVIDIA GPU are required.")
    torch.set_float32_matmul_precision("highest")
    key_file = root / "work/data/manifests/keys.npy"
    keys = cands.keys_pm(torch.as_tensor(np.load(key_file)[:1024], device="cuda"))
    model_dir = root / "work/models_judges"
    model_names = ("I_s11", "J_s11")
    models = {}
    for name in model_names:
        model = (judges.IndependentJudge() if name.startswith("I") else judges.JointJudge()).cuda().eval()
        state = torch.load(model_dir / f"{name}.pt", map_location="cuda", weights_only=True)
        model.load_state_dict(state)
        models[name] = model
    methods = (*model_names, "R_LS")
    locked = json.loads((study / "lock/evaluation_lock.json").read_text(encoding="utf-8"))["taus"]
    far_reference = json.loads((study / "evaluation/far_bounds.json").read_text(encoding="utf-8"))
    wrong = {name: {} for name in methods}
    result = {name: {"groups": {}} for name in methods}
    for split in ("CA2", "FI2"):
        for group in GROUPS:
            f, a, b = read_split(root, split, group)
            pieces = {name: [] for name in methods}
            for start in range(0, len(f), 4096):
                candidates = cands.pack(f[start:start+4096], keys, 32)
                for name, model in models.items():
                    pieces[name].append(model.propose(candidates))
                pieces["R_LS"].append(judges.rule_ls(candidates, .2))
            for name in methods:
                ids, scores = (torch.cat([batch[k] for batch in pieces[name]], dim=0)
                               for k in ("ids", "score"))
                bad = wrong_scores(ids, scores, a, b)
                if split == "CA2":
                    wrong[name][group] = bad
                else:
                    threshold = result[name]["cutoff"]
                    out = torch.where((ids >= 0) & (scores.double() > threshold), ids, -1)
                    errors = int((bad > threshold).sum())
                    item = dict(queries=len(f), errors=errors, far_upper=upper(errors, len(f), .05/104))
                    ref = far_reference["configs"][name]
                    if errors != ref[group]["errors"]:
                        raise ValueError(f"FI2 error count differs from archived {name}/{group}")
                    if group == "G2":
                        item["exact"] = int(full_match(out, a, b).sum())
                        if item["exact"] != ref["G2_full_recovery"]:
                            raise ValueError(f"FI2 exact recovery differs from archived {name}")
                    result[name]["groups"][group] = item
            print(f"{split} {group} complete", flush=True)
        if split == "CA2":
            for name in methods:
                cutoff = select_tau(wrong[name], 1)["tau"]
                if abs(cutoff - locked[name]) > 1e-6:
                    raise ValueError(f"CA2 cutoff differs from archived {name}")
                result[name]["cutoff"] = cutoff
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    for name in methods:
        print(f'{name}: {result[name]["groups"]["G2"]["exact"]}/50000 exact')


if __name__ == "__main__":
    main()
