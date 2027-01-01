"""We reconstruct the FI3 decision tables from fixed numerical records."""
from pathlib import Path
import json
import math
import hashlib
import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent
def read(file):
    return json.loads((ROOT/file).read_text(encoding="utf-8-sig"))

def check(ok, message):
    if not ok:
        raise ValueError(message)

def absent(ids, y):
    return ((ids >= 0) & (ids != y[:, :1]) & (ids != y[:, 1:])).any(1)

def exact(ids, y):
    return (np.sort(ids, axis=1) == y).all(1)

def truth(f):
    return np.sort(np.stack([f["id1"], f["id2"]], axis=1), axis=1)

def scientific(logp):
    power = math.floor(logp / math.log(10))
    return f"{math.exp(logp-power*math.log(10)):.5f}e{power}"

def main():
    data = read("design.json")
    result = read("results.json")
    design = data["design"]
    P = data["policies"]
    groups = design["groups"]
    n = design["n"]
    family = result["expanded"]
    B = design["primary"]
    J = [f"J_s{i}_k7" for i in design["seeds"]]
    raw = list(dict.fromkeys(z["source"] for z in P.values()))
    check(P == result["policies"], "Different policy records")
    check(data["original_lock_sha256"] == result["inputs"]["lock"], "Lock identity")
    print("CA2 thresholds (all matched policies)")
    cuts = {m: [] for m in raw}
    for group in groups:
        with np.load(ROOT/f"calibration/CA2_{group}.npz") as ca:
            y = truth(ca)
            for m in raw:
                bad = absent(ca[m+"_ids"], y)
                wrong = ca[m+"_score"][bad]
                cuts[m].append(np.partition(wrong,-8)[-8] if wrong.size >= 8 else -np.inf)
    for m in raw:
        policy = m if m in B else m+"_k7"
        tau = max(cuts[m])
        check(tau == P[policy]["tau"], policy)
        print(policy, tau)
    success = {}
    print("S9: group, policy, wrong, adjusted upper bound (%)")
    for group in groups:
        file = ROOT/f"predictions/FI3_{group}.npz"
        check(hashlib.sha256(file.read_bytes()).hexdigest() ==
              read("predictions.json")["groups"][group], group)
        with np.load(file) as pred, np.load(ROOT/f"queries/FI3_{group}.npz") as lab:
            y = truth(lab)
            check(np.array_equal(lab["pair"], np.arange(n)), "Pair order")
            if group == "G2":
                t, alpha = lab["t"], lab["alpha"]
                top = exact(pred["top1"], y)
                check(np.array_equal(top, exact(pred["R0_ids"], y)), "Candidate set")
                print("G2 correct first choices", top.sum())
            for m, cfg in P.items():
                source = cfg["source"]
                inp = pred[source+"_ids"]
                accept = pred[source+"_score"] > cfg["tau"]
                out = np.where(accept[:,None], inp, -1)
                check(np.array_equal(out, pred[m+"_out"]), m+" output")
                err = absent(out, y)
                k = int(err.sum())
                upper = beta.isf(.05/44, k+1, n-k)
                check(abs(upper-family["far"][m][group]["upper"])<1e-10, m+" FAR")
                print(group, m, k, f"{100*upper:.5f}")
                if group != "G2":
                    continue
                success[m] = exact(out, y)
                x = int(success[m].sum())
                check(x == result["groups"][group][m]["correct"], m+" count")
                proposed = int(exact(inp, y).sum())
                leads = ((out >= 0).any(1) & ~err).sum()
                pairs = (out >= 0).all(1).sum()
                print("  Table 2 / S10", m, "exact", x, f"{100*x/n:.4f}%",
                      "proposed", proposed, "withheld", proposed-x, "error-free leads", leads)
                if m in B or m == "R0_k7":
                    print("  entry losses", top.sum()-proposed,
                          "retained %", 100*x/top.sum(), "precision %", 100*x/pairs)
                if m in B:
                    lb = beta.ppf(.05/30, x, n-x+1)
                    check(abs(lb-family["lower"][m])<1e-10, m+" lower bound")
                    print("  adjusted lower bound %", 100*lb)
    print("S8: policies, discordances, difference (pp), stored CI (pp), adjusted P")
    for name,z in result["differences"].items():
        a,b = success[z["method"]],success[z["reference"]]
        u,v = int((a & ~b).sum()), int((~a & b).sum())
        check((u,v) == (z["b_only"],z["reference_only"]), name)
        total = u+v
        mass = sum(math.comb(total,i) for i in range(min(u,v)+1))
        logp = min(0.,math.log(30*mass)-total*math.log(2))
        check(abs(logp-family["comparisons"][name]["adjusted_log_p"])<1e-8, name+" P")
        print(name,u,v,100*(u-v)/n,z["ci_pp"],scientific(logp))
    print("S11: stratum, n, B counts, mean rates (%) B J R0")
    masks = [(f"t={i}",t==i) for i in range(4)] + [("processed",t!=0)]
    masks += [(f"weight={x:.2f}",alpha==x) for x in np.unique(alpha)] + [("all", t>=0)]
    for desc,mask in masks:
        rates = [100*np.mean([success[m][mask].mean() for m in methods])
                 for methods in (B,J,["R0_k7"])]
        print(desc,mask.sum(),[int(success[m][mask].sum()) for m in B],rates)
    print("S7: previously recorded FI2 selection rates (%)")
    v1,v2 = (read(f"selection/hybrid_fi2_v{i}.json")["fi2"]["g2"] for i in (1,2))
    for seed in design["seeds"]:
        print(seed, [100*src[f"{m}_s{seed}"]["all"]["recovery"]
                     for src,m in [(v1,"H8_base"),(v1,"H8")]+[(v2,m) for m in "ABCD"]])
if __name__ == "__main__":
    main()
