"""We recalibrate each exploratory configuration on CA2 before scoring FI2."""
import argparse
from pathlib import Path
import sys, time, json, csv
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from prc_ss import cands, judges, train, progress
from ss_followup import cuda_analysis as ca
D = HERE.parent/'ss_overlap_followup_v1'/'data'
W = ROOT/'work'
M = W/'models_judges'
OUT = ROOT/'replay_outputs'/'sensitivity'
JC=json.loads((ROOT/'src/configs/study.json').read_text(encoding='utf-8'))['judges']
MASKS={'sum':(0,64),'product':(64,128),'coeff':(128,130),'resid':(130,131),'sim':(131,132)}
GRID=(0.,.01,.02,.05,.10,.15,.20,.25,.30,.40)

FAMILY=4*(3*4+len(GRID)-1+5+1+1+1)
def save(obj, path):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def build(kind='J',file=None,L=32):
    m=judges.build(kind,JC).cuda()
    if file:
        m.load_state_dict(torch.load(file,map_location='cuda',weights_only=True))
    m.L=L
    return m.eval()

def matched(K):
    torch.manual_seed(11)
    torch.cuda.manual_seed_all(11)
    j=build().train()
    schedule=np.load(M/'schedule_s11.npy')
    with np.load(W/'data/manifests/queries_BANK.npz') as q:
        data=train.BankData(np.load(W/'data/features/open/BANK.npy'),q,K,32,"cuda")
    assert schedule.shape==(4000,4,12)
    opt=torch.optim.AdamW(j.parameters(),lr=JC['fomaml']['outer_lr'])
    start=time.perf_counter()
    for i in progress.bar(range(len(schedule)),desc="Ordinary 9 passes",unit="step"):
        rows=schedule[i]
        parts=[a for task in rows for a in (task[:8],task[8:])]+[rows[:,8:]]
        opt.zero_grad(set_to_none=True)
        total=K.new_zeros(())
        for sel in parts:
            p,y=data.batch(sel)
            loss=j.loss(p,y,ratio_w=.1).sum()/64
            loss.backward()
            total.add_(loss.detach())
        for param in j.parameters():
            if param.grad is None:
                param.grad=torch.zeros_like(param)
        if not total.isfinite().item(): raise FloatingPointError(i)
        opt.step()
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    torch.save(j.state_dict(),OUT/'matched.pt')
    save(dict(seed=11,method='nine ordinary microbatches, no adaptation, one AdamW update',
              loss=float(total),seconds=elapsed,steps=4000,forward_backward_passes=36000,
              gradient_examples=256000,unique_positions_per_update=48,query_weight=2,
              note='Same model passes as J. No claim of identical wall time or optimizer overhead.'),OUT/'training.json')
    return j.eval()

def load(split,g):
    name=f"{split}_G{g}"
    base=D if split=='CA2' else D/'sealed'
    f=torch.as_tensor(np.load(base/'features'/f'{name}.npy'),device='cuda',dtype=torch.float32)
    with np.load(base/('manifests' if split=='CA2' else 'queries')/f'queries_{name}.npz') as z:
        a,b=[torch.as_tensor(z[x],device='cuda',dtype=torch.long) for x in ('id1','id2')]
    assert len(a)==len(b)==len(f)==(40000 if split=='CA2' else 50000)
    return f,a,b

@torch.inference_mode()
def evaluate(K,L,methods,stem):

    size=min(8192,1150000//(L*(L-1)//2))
    traces={k:dict(method=k,L=L,sets=cands.n_sets(L)) for k in methods}
    cal={k:{} for k in methods}
    for split in ['CA2','FI2']:
        n=40000 if split=='CA2' else 50000
        meter=progress.Counter(4*n,f"{stem} {split}",unit='query')
        for g in range(4):
            f,a,b=load(split,g)
            ids={k:torch.empty((n,2),device='cuda',dtype=torch.long) for k in methods}
            scores={k:torch.empty((n,2),device='cuda') for k in methods}
            hits=torch.zeros((),device='cuda',dtype=torch.long)
            for start in range(0,n,size):
                sl=slice(start,start+size)
                p=cands.pack(f[sl],K,L)
                if split=='FI2' and g==2:
                    hits+=((p['idx']==a[sl,None]).any(1)&(p['idx']==b[sl,None]).any(1)).sum()
                for k,m in methods.items():
                    pred=judges.rule_ls(p,m) if isinstance(m,float) else m.propose(p)
                    ids[k][sl]=pred['ids']
                    scores[k][sl]=pred['score']
                del pred,p
                meter.update(len(f[sl]))
            for k in methods:
                ca.check_scores(scores[k],ids[k],k)
                if split=='CA2':
                    cal[k][g]=ca.wrong_scores(ids[k],scores[k],a,b)
                    continue
                row=traces[k]
                final=torch.where((ids[k]>=0)&(scores[k].double()>row['tau']),ids[k],-1)
                oc=ca.outcomes(final,a,b)
                row[f'wrong_G{g}']=int(oc['mis'].sum())
                if g==2:
                    row['covered']=int(hits)
                    row['proposed']=int(ca.full_match(ids[k],a,b).sum())
                    row['exact']=int(oc['full'].sum())
                    row['empty']=int((final<0).all(1).sum())
                    row['pairs']=int((final>=0).all(1).sum())
                    assert row['exact']<=row['proposed']<=row['covered']
        meter.close()
        if split=='CA2':
            for k in methods:
                info=ca.select_tau(cal[k],1)
                if not np.isfinite(info['tau']): raise ValueError((k,info))
                traces[k]['tau']=info['tau']
    for k,row in traces.items():
        x=max(row[f'wrong_G{g}'] for g in range(4))
        row['max_upper']=ca.cp_upper(x,50000,.05/FAMILY)
        progress.log(f"{stem} {k}: exact {row['exact']}/50000, peak errors {x}, upper {100*row['max_upper']:.4f}%")
    save(list(traces.values()),OUT/(stem+'.json'))
    return list(traces.values())

def main():
    from release_io import verify_inputs
    verify_inputs("SHA256SUMS", "FEATURE_SHA256SUMS", "REVIEW_SHA256SUMS")
    parser=argparse.ArgumentParser()
    parser.add_argument('--part',choices=['grid','ordinary','refits','identity','all'],default='all')
    parser.add_argument('--refitted', action='store_true', help='Use new weights in replay_outputs/refits')
    args=parser.parse_args()
    part=args.part
    weights=ROOT/('replay_outputs' if args.refitted else 'records/review')/'refits'
    OUT.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.is_available(), 'Requires CUDA'
    progress.init(part,OUT,boundary=lambda:None)
    progress.tee_console(OUT/(part+'.log'))
    progress.log(f"Device {torch.cuda.get_device_name(0)} {torch.__version__}")
    K=torch.tensor(np.load(W/'data/manifests/keys.npy')[:1024],dtype=torch.float32,device='cuda')*2-1
    if part in ('grid','all'):
        for L in (32,16,64,128):
            methods={'J':build('J',M/'J_s11.pt',L),'I':build('I',M/'I_s11.pt',L)}
            methods.update({f'LS_{v:.2f}':v for v in (GRID if L==32 else (.2,))})
            result=evaluate(K,L,methods,f'list{L}')
            if L==32:
                for r in result:
                    if r['method'] in ('J','I','LS_0.20'):
                        expected={'J':2241,'I':84,'LS_0.20':840}[r['method']]
                        if r['exact']!=expected: raise RuntimeError(('Check archived reference',r,expected))
    if part in ('ordinary','all'):
        mod=matched(K)
        evaluate(K,32,{'ordinary9':mod},'ordinary')
    if part in ('refits','all'):
        models={}
        for key,(lo,hi) in MASKS.items():
            m=build('J',weights/f'{key}.pt')
            if torch.count_nonzero(m.pair[0].weight[:,lo:hi]).item(): raise ValueError(key)
            models['omit_'+key]=m
        if (weights/'full.pt').exists():
            models['full_refit']=build('J',weights/'full.pt')
        evaluate(K,32,models,'ablations')
    if part in ('identity','all'):
        evaluate(K,32,{'zero_inner':build('J',weights/'zero_inner.pt')},'identity')

        paths=[OUT/(name+'.json') for name in ('list16','list32','list64','list128','ordinary','ablations','identity')]
        entries={path:json.loads(path.read_text(encoding='utf8')) for path in paths}
        assert sum(len(a) for a in entries.values())*4==FAMILY
        for path,rows in entries.items():
            for row in rows:
                x=max(row[f'wrong_G{g}'] for g in range(4))
                row['max_upper']=ca.cp_upper(x,50000,.05/FAMILY)
                row['review_family']=FAMILY
            save(rows,path)
    progress.log('Complete. New contrasts are exploratory. No lock is changed.')
if __name__=='__main__': main()
