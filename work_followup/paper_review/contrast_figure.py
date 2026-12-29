"""We plot the recorded decision controls for Figure 4."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

root=Path(__file__).resolve().parent
out=root.parents[1]/'replay_outputs/figures'
out.mkdir(parents=True,exist_ok=True)

def read(name):
    return json.loads((root.parents[1]/'records/review/sensitivity'/f'{name}.json').read_text(encoding='utf8'))

plt.rcParams.update({'font.size':8.3,'font.family':'DejaVu Sans','pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':1.46,'axes.edgecolor':'#8a97a1','text.color':'#17232d',
                     'axes.labelcolor':'#334858','xtick.color':'#334858','ytick.color':'#334858'})
blue,teal,amber,red='#204968','#117d72','#a65c2f','#983825'
fig,(a,b,c)=plt.subplots(1,3,figsize=(7.15,2.53),gridspec_kw={'width_ratios':[1,1,1.02]})
fig.subplots_adjust(left=.062,bottom=.23,top=.83,right=.974,wspace=.64)
for ax in (a,b,c):
    ax.tick_params(length=2.4,width=1.46,pad=2,labelsize=7.5)
    ax.set_axisbelow(True)
    ax.grid(axis='y' if ax!=c else 'x',color='#e6edf1',lw=1.46)
def plot(ax, x, y, color, label, marker):
    ax.plot(x,y,color=color,marker=marker,ms=3.2,lw=1.62,markeredgewidth=1.46,label=label,clip_on=False)
def title(ax, label):
    ax.set_title(label,fontweight='bold',fontsize=8.6,loc='left',pad=9)
title(a,'a   Joint rule')
title(b,'b   Set penalty')
title(c,'c   Pair inputs removed')
grid=[16,32,64,128]
rows=[[r for r in read(f'list{k}') if r['method']=='J'][0] for k in grid]
x=np.arange(4)
for k,col,l,m in [('covered',blue,'Both listed','s'),('proposed',amber,'Proposed','^'),('exact',teal,'Accepted','o')]:
    plot(a,x,[r[k]/500 for r in rows],col,l,m)
a.set(xticks=x,xticklabels=grid,xlim=(-.12,3.15),ylim=(0,52),yticks=[0,10,20,30,40,50],xlabel='Candidates',ylabel='FI2-G2 queries (%)')
a.legend(loc='upper left',frameon=False,fontsize=7.1,handlelength=1.2,borderpad=0,handletextpad=.4,labelspacing=.2)
rls=[r for r in read('list32') if r['method'].startswith('LS_')]
xx=[float(r['method'].split('_')[1]) for r in rls]
b.axhline(rows[1]['exact']/500,color=teal,ls='--',lw=1.46)
b.axvline(.2,color='#99a6af',ls=':',lw=1.46)
plot(b,xx,[r['exact']/500 for r in rls],amber,'Least squares','o')
b.text(.385,4.65,'Joint  4.482%',color=teal,fontsize=7.6,ha='right')
b.text(.002,3.58,'LS  3.264% at 0',color=amber,fontsize=7.2,bbox=dict(facecolor='white',edgecolor='none',pad=.15))
b.annotate('1.680%',xy=(.2,1.68),xytext=(.25,2.45),fontsize=7.3,arrowprops=dict(arrowstyle='-',color=amber,lw=1.46))
b.set(xticks=[0,.1,.2,.3,.4],xlim=(-.014,.412),ylim=(0,5.32),yticks=[0,1,2,3,4,5],xlabel=r'Penalty $\lambda$',ylabel='Exact recovery (%)')
ab=read('ablations')
labels=['None','Sum','Product','Coefficients','Residual','Key corr.']
rr=[ab[-1]]+ab[:-1]
val=[r['exact']/500 for r in rr]
c.axvline(val[0],color='#99a6af',ls=':',lw=1.46)
for j,(v,row) in enumerate(zip(val,rr)):
    color=red if row['max_upper']>.001 else (blue if j==0 else teal)
    c.barh(j,v,height=.47,color=color)
    c.text(v+.11,j,f'{v:.3f}'+('*' if color==red else ''),va='center',color=color,fontsize=7.1,
           bbox=dict(facecolor='white',edgecolor='none',pad=.18))
c.set(yticks=range(6),yticklabels=labels,xticks=[0,2,4],xlabel='Exact recovery (%)',xlim=(0,6.35),ylim=(5.6,-.6))
c.tick_params(axis='y',length=0,pad=3)
fig.savefig(out/'decision_sensitivity.pdf',metadata={'CreationDate':None,'ModDate':None})
