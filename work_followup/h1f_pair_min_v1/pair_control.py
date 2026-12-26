"""We recalibrate the pair-only independent rule on CA2 before evaluating FI2."""
from pathlib import Path
from datetime import datetime
import sys, json, subprocess
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "ss_overlap_followup_v1"
sys.path.insert(0,str(ROOT/"src"))
from ss_followup.cuda_analysis import select_tau, wrong_scores, cp_upper, outcomes, full_match
from ss_followup.common import derived_seed

SEEDS = (11,22,33)
GROUPS = ("G0","G1","G2","G3")
N = 50000
B = 20000
FAMILY = 104+len(SEEDS)*len(GROUPS)
def read(p):
    return json.loads((BASE/p).read_text(encoding="utf-8-sig"))
def save(p,o):
    (HERE/p).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def log(i,txt):
    print(f"[{'#'*i}{'.'*(20-i)}] {i*5:3d}% {datetime.now():%H:%M:%S} {txt}",flush=True)
    if i in (1,7,11,15,19):
        subprocess.run(["nvidia-smi.exe","--query-gpu=name,utilization.gpu,memory.used,memory.total","--format=csv,noheader"],check=False)
def gpu(x):
    return torch.as_tensor(x,device="cuda")
def labels(split,g):
    part="manifests" if split=="CA2" else "sealed/queries"
    with np.load(BASE/"data"/part/f"queries_{split}_{g}.npz",allow_pickle=False) as z:
        a,b=gpu(z["id1"]).long(),gpu(z["id2"]).long()
        assert a.shape==b.shape==((40000 if split=="CA2" else N),)
        return a,b
def predictions(split,method,seed):
    part="calibration" if split=="CA2" else "evaluation"
    return np.load(BASE/part/"predictions"/f"{split}_{method}_s{seed}.npz",allow_pickle=False)
def pair(z,g,n):
    ids=gpu(z[g+"_ids"]).long()
    sc=gpu(z[g+"_score"]).double()
    assert ids.shape==sc.shape==(n,2) and (ids>=0).all() and (ids[:,0]!=ids[:,1]).all()
    assert sc.isfinite().all()
    return ids,sc.amin(1)
def calibration():
    orig=read("calibration/thresholds.json")
    assert orig["max_errors_per_group"]==1
    y={g:labels("CA2",g) for g in GROUPS}
    res={}
    for j,s in enumerate(SEEDS):
        w={}
        with predictions("CA2","I",s) as z:
            for g in GROUPS:
                ids,v=pair(z,g,40000)
                w[g]=wrong_scores(ids,v[:,None].expand(-1,2),*y[g])
        result=select_tau(w,1)
        result["locked_I_tau"]=orig["configs"][f"I_s{s}"]["tau"]
        result["locked_J_tau"]=orig["configs"][f"J_s{s}"]["tau"]
        result["binding_groups"]=[g for g in GROUPS if result["per_group_tau"][g]==result["tau"]]
        assert result["tau"]<=result["locked_I_tau"]
        res[s]=result
        log(3+2*j,f'CA2 seed {s}, tau I={result["locked_I_tau"]:.7f} -> pair={result["tau"]:.7f}')
    save("ca2_thresholds.json",res)
    return res
def compare(x,y,seed):

    b,c,both,neither=torch.stack(((x&~y).sum(),(y&~x).sum(),(x&y).sum(),(~x&~y).sum())).tolist()
    n=b+c
    k=torch.arange(min(b,c)+1,dtype=torch.float64,device='cuda')
    nt=k.new_tensor(n)
    logp=(torch.logsumexp((nt+1).lgamma()-(k+1).lgamma()-(nt-k+1).lgamma(),0)
          +(1-nt)*k.new_tensor(2).log()).clamp(max=0)
    log10=logp/k.new_tensor(10).log()
    exp=log10.floor()
    mant=(10**(log10-exp)).item()
    d=x.double()-y.double()
    gen=torch.Generator(device='cuda').manual_seed(seed)
    bs=torch.empty(B,dtype=d.dtype,device='cuda')
    for i in range(0,B,500):
        ix=torch.randint(N,(500,N),generator=gen,device='cuda')
        bs[i:i+500]=d[ix].mean(1)
    ci=torch.quantile(bs,d.new_tensor([0.025,0.975]))*100
    return dict(J_only=b,pair_only=c,both=both,neither=neither,diff_pp=(100*d.mean()).item(),
                ci95_pp=ci.tolist(),bootstrap_seed=seed,log10_p=log10.item(),
                p_exact=f"{mant:.6f}e{int(exp):+d}")
def main():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    t0=datetime.now().astimezone()
    gpu_name=torch.cuda.get_device_name()
    log(1,"CUDA "+gpu_name)
    save("method.json",dict(base=BASE.name,created=t0.isoformat(),purpose="post-hoc H1-F acceptance control",
       rule="Two original I proposals, accept both iff min(logit_1, logit_2)>tau; else empty, all groups.",
       calibration="CA2 max over G0..G3 of second largest score on a pair containing an absent ID; 40000/group.",
       primary_seed=11,replication=[22,33],FI2_per_group=N,bootstrap=B,
       FAR="per query incl. abstention. CP upper 0.05/104 for comparability; 0.05/116 for 104 + 12 new bounds.",
       test="two-sided exact McNemar for J vs recalibrated I; Holm across 3 seeds, also report raw p; paired percentile CI conditional on CA2.",
       gpu=gpu_name,torch=torch.__version__))
    ca=calibration()
    log(8,"CA2 thresholds saved. Opening FI2.")
    original=read("evaluation/far_bounds.json")
    y={g:labels("FI2",g) for g in GROUPS}
    allrows={}
    results={}
    bounds={}
    for j,s in enumerate(SEEDS):
        tau=ca[s]["tau"]
        t_i=ca[s]["locked_I_tau"]
        summary={m:{"groups":{}} for m in ("I","I_fixed_pair","I_pair","J")}
        full={}
        log(9+4*j,f"FI2 {s} paired decisions and group FARs")
        with predictions("FI2","I",s) as iz, predictions("FI2","J",s) as jz:
            for g in GROUPS:
                ids,score=pair(iz,g,N)
                a,b=y[g]
                locked_i=gpu(iz[g+"_out"]).long()
                locked_j=gpu(jz[g+"_out"]).long()
                def decide(t):
                    return torch.where((score>t)[:,None],ids,-1)
                outs={"I":locked_i,"I_fixed_pair":decide(t_i),"I_pair":decide(tau),"J":locked_j}
                if g=="G2":
                    proposals=full_match(ids,a,b)
                    allrows[f"s{s}_min"]=score.cpu().numpy()
                    allrows[f"s{s}_correct_proposal"]=proposals.cpu().numpy()
                for m,out in outs.items():
                    outcome=outcomes(out,a,b)
                    bad=outcome["mis"]
                    err=int(bad.sum())
                    if err not in bounds:
                        bounds[err]={f"upper_{fam}_pct":100*cp_upper(err,N,.05/fam) for fam in (104,FAMILY)}
                    cnt=(out>=0).sum(1)
                    rec=dict(n=N,errors=err,far_pct=float(100*bad.double().mean()),
                             singletons=int((cnt==1).sum()),abstentions=int((cnt==0).sum()),**bounds[err])
                    summary[m]["groups"][g]=rec
                    allrows[f"s{s}_{g}_{m}_far"]=bad.cpu().numpy()
                    if m in ("I","J"):
                        assert err==original["configs"][f"{m}_s{s}"][g]["errors"]
                    if g=="G2":
                        full[m]=outcome["full"]
                        h=summary[m]
                        h["exact"]=int(full[m].sum())
                        h["recovery_pct"]=float(100*full[m].double().mean())
                        allrows[f"s{s}_{m}_exact"]=full[m].cpu().numpy()
                        if m in ("I","J"):
                            assert h["exact"]==original["configs"][f"{m}_s{s}"]["G2_full_recovery"]
        assert torch.equal(full["I"],full["I_fixed_pair"]) and not (full["I"] & ~full["I_pair"]).any()
        for m,h in summary.items():
            h["max_upper_116_pct"]=max(f["upper_116_pct"] for f in h["groups"].values())
            h["far_ok"]=h["max_upper_116_pct"]<=0.1
        log(10+4*j,f"seed {s} paired bootstrap x20,000")
        rng=derived_seed(80403,"paired_bootstrap","H1-F","primary" if s==11 else "replication",f"J_s{s}",f"I_s{s}")
        mc=compare(full["J"],full["I_pair"],rng)
        results[s]=dict(methods=summary,J_vs_pair=mc,I_correct_proposals=int(proposals.sum()),
                        newly_recovered=int((full["I_pair"] & ~full["I"]).sum()))
        log(11+4*j,f'seed {s}: I={summary["I"]["exact"]}, pair={summary["I_pair"]["exact"]}, J={summary["J"]["exact"]}, delta={mc["diff_pp"]:.3f} pp')

    logs=gpu(np.asarray([results[s]["J_vs_pair"]["log10_p"] for s in SEEDS],dtype=np.float64))
    vals,order=logs.sort()
    adj=(vals+logs.new_tensor([3.,2.,1.]).log10()).cummax(0).values.clamp(max=0)
    for pos,idx in enumerate(order.tolist()):
        c=results[SEEDS[idx]]["J_vs_pair"]
        c["holm_log10_p"]=adj[pos].item()
        c["holm_p"]=f"{float(10**(adj[pos]-adj[pos].floor())):.6f}e{int(adj[pos].floor()):+d}"
    np.savez_compressed(HERE/"paired_outcomes.npz",**allrows)
    prior=read("report/verdicts.json")["verdicts"]["H1-F"]["verdict"]
    summary=dict(prior_locked_H1F=prior,analysis="exploratory CA2/FI2 reuse",seeds=results,thresholds=ca,
      all_far_ok=all(r["methods"][m]["far_ok"] for r in results.values() for m in ("I_pair","J")),
      positive_all=all(r["J_vs_pair"]["diff_pp"]>0 for r in results.values()),
      started=t0.isoformat(),finished=datetime.now().astimezone().isoformat(),
      gpu=gpu_name,peak_allocated_MiB=torch.cuda.max_memory_allocated()/1048576)
    save("results.json",summary)
    log(20,"COMPLETE. Results saved in "+str(HERE))
if __name__=="__main__":
    with torch.inference_mode():
        main()
