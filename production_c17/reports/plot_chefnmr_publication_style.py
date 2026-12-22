#!/usr/bin/env python3
"""Publication figures from completed ChefNMR v2/v3 statistical CSVs.
No model inference or resampling. Reads CSVs only; outputs to a new directory.
Example: python plot_chefnmr_publication_style.py --input reports/experimental_C1_C7_FINAL_20261130 --out reports/C1_C7_publication_figures
"""
import argparse
from pathlib import Path
import math
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, MaxNLocator

TEAL='#087E8B'; DARK='#29323C'; GREY='#A5AFB8'; GRID='#E3E7E9'; MUTED='#59636E'
MARKS=['o','D','s']; TONES=['#087E8B','#285C65','#54A5AC']; STYLES=['-','--',':']
DS=['bmrb100','specteach']; LABEL={'bmrb100':'BMRB100','specteach':'SpecTeach'}
MET=['top1','oracle10']; ML=['Top-1 exact','Oracle Top-10']; CFG=[0,1,2]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':GREY,'axes.labelcolor':DARK,'xtick.color':DARK,'ytick.color':DARK,'text.color':DARK,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white','axes.facecolor':'white'})

def save(fig,out,name):
    for ext in ['pdf','svg','png']:
        fig.savefig(out/f'{name}.{ext}',dpi=220)
    plt.close(fig)

def validate(df,key,value,expected):
    df=df[df.metric.isin(MET)].copy()
    if df.duplicated(key).any(): raise ValueError(f'Duplicate primary records: {key}')
    if set(map(tuple,df[key].itertuples(index=False,name=None))) != expected:
        raise ValueError(f'Unexpected coverage for {value}')
    for c in [value,'ci95_low','ci95_high']:
        df[c]=pd.to_numeric(df[c],errors='raise')
        if not np.isfinite(df[c]).all(): raise ValueError(f'Non-finite {c}')
    if (df.ci95_low>df.ci95_high).any(): raise ValueError('Reversed CI endpoints')
    if (df.n<=0).any() or df.groupby('dataset').n.nunique().max()!=1: raise ValueError('Inconsistent cohort size')
    return df

def limits(df, val, symmetric=False):
    lo=min(0,df.ci95_low.min(),df[val].min()); hi=max(0,df.ci95_high.max(),df[val].max())
    # Leave room to annotate estimates, never crop any interval.
    pad=max(2,(hi-lo)*.08); lo-=pad; hi+=pad
    if symmetric:
        cap=math.ceil(max(abs(lo),abs(hi))/5)*5; return (-cap,cap)
    return (math.floor(lo/5)*5,math.ceil(hi/5)*5)

def base_axis(ax,xlim):
    ax.set_xlim(xlim); ax.xaxis.set_major_locator(MultipleLocator(5 if xlim[1]-xlim[0]<=55 else 10))
    ax.grid(axis='x',color=GRID,linewidth=.8); ax.set_axisbelow(True)
    ax.axvline(0,color=DARK,linewidth=1.15,zorder=2)
    ax.tick_params(axis='y',length=0); ax.tick_params(axis='x',length=3.5)

def lookup(df,ds,cfg,metric):
    r=df[(df.dataset==ds)&(df.cfg==cfg)&(df.metric==metric)]
    if len(r)!=1: raise ValueError(f'Expected one row: {ds}/{cfg}/{metric}')
    return r.iloc[0]

def forest(df,value,title,subtitle,xlabel,notes,xlim,out,name):
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.55),sharey=True)
    fig.subplots_adjust(left=.225,right=.975,top=.745,bottom=.265,wspace=.20)
    fig.text(.055,.945,title,fontsize=20,weight='bold',ha='left')
    fig.text(.055,.885,subtitle,fontsize=10.5,color=MUTED,ha='left')
    ys=[5.3,4.3,3.3,1.85,.85,-.15]
    pairs=[(d,c) for d in DS for c in CFG]
    for j,ax in enumerate(axes):
        base_axis(ax,xlim); ax.set_ylim(-.85,6.0)
        ax.axhline(2.58,color='#CDD3D7',linewidth=.9)
        ax.set_title(f'{"AB"[j]}    {ML[j]}',loc='left',fontsize=15,weight='bold',pad=15)
        for y,(ds,cfg) in zip(ys,pairs):
            r=lookup(df,ds,cfg,MET[j]); x=r[value]; lo=r.ci95_low; hi=r.ci95_high
            ax.hlines(y,lo,hi,color=GREY,linewidth=2.2,zorder=3)
            ax.vlines([lo,hi],y-.085,y+.085,color=GREY,linewidth=1.3,zorder=3)
            ax.scatter(x,y,s=85,c=TEAL,edgecolors='white',linewidths=.85,zorder=4)
            # +0.0 instead of a numerical negative zero.
            display=0.0 if abs(x)<.05 else x
            ax.annotate(f'{display:+.1f} pp',(x,y),xytext=((-7 if x>xlim[0]+.80*(xlim[1]-xlim[0]) else 7),-14),textcoords='offset points',ha=('right' if x>xlim[0]+.80*(xlim[1]-xlim[0]) else 'left'),va='center',color=TEAL,weight='bold',fontsize=10.5)
        ax.set_yticks(ys,[f'{LABEL[d]}  ·  CFG {c}' for d,c in pairs]); ax.tick_params(labelleft=j==0)
        ax.set_xlabel(xlabel,labelpad=10,fontsize=11)
    for i,n in enumerate(notes): fig.text(.225,.115-i*.034,n,fontsize=9.1,color=MUTED,ha='left')
    save(fig,out,name)

def accuracy(df,stage,out):
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.3),sharey=True)
    fig.subplots_adjust(left=.225,right=.975,top=.73,bottom=.25,wspace=.20)
    fig.text(.055,.94,f'{stage} | Experimental structure identification',fontsize=20,weight='bold')
    fig.text(.055,.875,'BMRB100 and SpecTeach · supplied experimental NMR spectra',fontsize=10.5,color=MUTED)
    handles=[Line2D([0],[0],marker='o',color='none',markeredgecolor=DARK,markerfacecolor='white',markersize=8,label='Reference-only'),Line2D([0],[0],marker='o',color='none',markeredgecolor=TEAL,markerfacecolor=TEAL,markersize=8,label='Augmented')]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.98,.89),frameon=False,ncol=2,fontsize=10)
    pairs=[(d,c) for d in DS for c in CFG]; ys=[5.3,4.3,3.3,1.85,.85,-.15]
    for j,ax in enumerate(axes):
        ax.set_title(f'{"AB"[j]}    {ML[j]}',loc='left',fontsize=15,weight='bold',pad=15)
        ax.set_ylim(-.85,6);ax.set_xlim(0,100);ax.xaxis.set_major_locator(MultipleLocator(20));ax.grid(axis='x',color=GRID);ax.set_axisbelow(True);ax.axhline(2.58,color='#CDD3D7',lw=.9)
        for y,(d,c) in zip(ys,pairs):
            r=lookup(df,d,c,MET[j]); a=100*r.augmented;b=100*r.reference
            ax.plot([b,a],[y,y],lw=2.2,color=GREY,zorder=2)
            ax.scatter(b,y,s=70,facecolor='white',edgecolor=DARK,lw=1.6,zorder=3)
            ax.scatter(a,y,s=85,facecolor=TEAL,edgecolor='white',lw=.8,zorder=4)
            ax.annotate(f'{r.delta_pp:+.1f} pp',(max(a,b),y),xytext=(5,-14),textcoords='offset points',ha='left' if max(a,b)<82 else 'right',va='center',color=TEAL,fontsize=10,weight='bold')
        ax.set_yticks(ys,[f'{LABEL[d]}  ·  CFG {c}' for d,c in pairs]);ax.tick_params(axis='y',length=0,labelleft=j==0);ax.set_xlabel('Recovery rate (%)',labelpad=10)
    fig.text(.225,.105,'Top-1 = first sampled candidate; Oracle Top-10 = correct structure among ten candidates.',fontsize=9,color=MUTED)
    fig.text(.225,.065,'Signed annotations: augmented minus reference-only (percentage points).',fontsize=9,color=MUTED)
    save(fig,out,f'Accuracy_{stage}')

def evolution(df,val,title,subtitle,ylabel,notes,stages,out,name,transition=False):
    fig,axes=plt.subplots(2,2,figsize=(max(12.8,len(stages)*.82+4),7.5),sharey=True,sharex=True)
    fig.subplots_adjust(left=.10,right=.975,top=.80,bottom=.19,hspace=.43,wspace=.13)
    fig.text(.055,.95,title,fontsize=20,weight='bold');fig.text(.055,.905,subtitle,fontsize=10.5,color=MUTED)
    handles=[Line2D([0],[0],color=TONES[c],marker=MARKS[c],ls=STYLES[c],label=f'CFG {c}',markersize=6) for c in CFG]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.98,.895),ncol=3,frameon=False,fontsize=10)
    x=np.arange(len(stages)); lim=limits(df,val,transition)
    for i,ds in enumerate(DS):
        for j,m in enumerate(MET):
            ax=axes[i,j]; ax.spines['left'].set_visible(True); ax.set_axisbelow(True);ax.grid(axis='y',color=GRID,lw=.8);ax.axhline(0,color=DARK,lw=1)
            ax.set_ylim(*lim);ax.set_xlim(-.5,len(stages)-.5);ax.yaxis.set_major_locator(MaxNLocator(6,integer=True))
            for c in CFG:
                sub=df[(df.dataset==ds)&(df.cfg==c)&(df.metric==m)].set_index('plot_stage').loc[stages]
                xx=x+(c-1)*.18; yy=sub[val].to_numpy(); low=sub.ci95_low.to_numpy(); high=sub.ci95_high.to_numpy()
                ax.vlines(xx,low,high,color=GREY,lw=1.2,zorder=2);ax.hlines(low,xx-.045,xx+.045,color=GREY,lw=1.0);ax.hlines(high,xx-.045,xx+.045,color=GREY,lw=1.0)
                ax.plot(xx,yy,color=TONES[c],marker=MARKS[c],ls='none' if transition else STYLES[c],lw=1.35,markersize=5.8,markeredgecolor='white',markeredgewidth=.5,zorder=3)
            ax.set_title(f'{"ABCD"[i*2+j]}    {LABEL[ds]} · {ML[j]}',fontsize=12.7,loc='left',weight='bold',pad=8)
            if j==0:ax.set_ylabel(ylabel,fontsize=10.5)
            ax.set_xticks(x,stages,rotation=30 if transition or len(stages)>10 else 0,ha='right' if transition or len(stages)>10 else 'center')
    for i,n in enumerate(notes):fig.text(.10,.085-i*.028,n,fontsize=9,color=MUTED)
    save(fig,out,name)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);a=ap.parse_args()
    if a.input.resolve()==a.out.resolve():raise ValueError('Output must be separate from source')
    e0=pd.read_csv(a.input/'paired_effects.csv');d0=pd.read_csv(a.input/'training_did.csv');c0=pd.read_csv(a.input/'conditioning_did.csv')
    stages=sorted(e0.stage.unique(),key=lambda s:int(s[1:])); K=len(stages)
    if K<2 or stages!=[f'C{i}' for i in range(1,K+1)]:raise ValueError('Expected consecutive C1–Cn')
    keys={(s,d,c,m) for s in stages for d in DS for c in CFG for m in MET}
    E=validate(e0,['stage','dataset','cfg','metric'],'delta_pp',keys);C=validate(c0,['stage','dataset','cfg','metric'],'conditioning_did_pp',keys)
    import itertools
    pairs=list(itertools.combinations(stages,2)); primary=list(zip(stages[:-1],stages[1:])); overall=(stages[0],stages[-1]);
    if overall not in primary:primary.append(overall)
    D=validate(d0,['from','to','dataset','cfg','metric'],'did_pp',{(s,t,d,c,m) for s,t in pairs for d in DS for c in CFG for m in MET})
    if not np.allclose(E.delta_pp,100*(E.augmented-E.reference),atol=2e-6,rtol=0):raise ValueError('Paired effect arithmetic mismatch')
    if not np.allclose(C.conditioning_did_pp,C.aug_minus_ref_with_spectra_pp-C.aug_minus_ref_zero_pp,atol=2e-6,rtol=0):raise ValueError('Conditioning DiD arithmetic mismatch')
    if not np.allclose(D.did_pp,D.advantage_after_pp-D.advantage_before_pp,atol=2e-6,rtol=0):raise ValueError('Training DiD arithmetic mismatch')
    prim=D[D[['from','to']].apply(tuple,axis=1).isin(primary)].copy(); num=len(primary)*12
    if len(prim)!=num or not (prim.bonferroni_n_tests==num).all() or not np.isfinite(prim[['bonferroni_low','bonferroni_high']]).all().all():raise ValueError('Primary training DiD family mismatch')
    if (prim.bonferroni_low>prim.bonferroni_high).any(): raise ValueError('Reversed Bonferroni interval')
    nsign=int(((prim.bonferroni_low>0)|(prim.bonferroni_high<0)).sum())
    ns=E.groupby('dataset').n.first(); cohort=f'BMRB100 (n={int(ns["bmrb100"])}) · SpecTeach (n={int(ns["specteach"])})'
    if a.out.exists() and any(a.out.iterdir()):raise FileExistsError(f'Choose a new empty output directory: {a.out}')
    a.out.mkdir(parents=True,exist_ok=True)
    foot='Dots: estimates; grey bars: pointwise 95% molecule-paired bootstrap CIs.'
    seednote='Uncertainty is conditional on the two evaluated training trajectories, not independent model seeds.'
    for s in stages:
        ee=E[E.stage==s];cc=C[C.stage==s]
        forest(ee,'delta_pp',f'{s} | Augmentation advantage',cohort+' · supplied experimental spectra','Augmented − reference (pp)',[foot,'Positive values favour augmented training. Exact McNemar / Holm results remain in the source CSV.',seednote],limits(E,'delta_pp'),a.out,f'Advantage_{s}')
        forest(cc,'conditioning_did_pp',f'{s} | Dependence of augmentation advantage on spectral conditioning',cohort,'Conditioning interaction (pp)',[foot,'DiD = (augmented − reference) with supplied spectra − (augmented − reference) with both-zero spectra.',seednote],limits(C,'conditioning_did_pp'),a.out,f'Conditioning_DiD_{s}')
        accuracy(ee,s,a.out)
    for s,t in primary:
        sub=D[(D['from']==s)&(D['to']==t)];sig=int(((sub.bonferroni_low>0)|(sub.bonferroni_high<0)).sum())
        forest(sub,'did_pp',f'Did augmentation’s advantage change between {s} and {t}?',cohort,'Change in augmentation advantage (pp)',[foot,f'DiD = ({t} augmented − {t} reference) − ({s} augmented − {s} reference).',f'Bonferroni family: {num} primary contrasts; {sig}/12 adjusted intervals exclude zero for this transition.'],limits(prim,'did_pp',True),a.out,f'Training_DiD_{s}_{t}')
    E['plot_stage']=E.stage;C['plot_stage']=C.stage;prim['plot_stage']=prim['from']+'→'+prim['to']
    evolution(E,'delta_pp',f'Augmentation advantage across C1–{stages[-1]}',cohort,'Augmented − reference (pp)',[foot,seednote],stages,a.out,'Overview_augmentation_advantage')
    evolution(C,'conditioning_did_pp',f'Spectral-conditioning interaction across C1–{stages[-1]}',cohort,'Conditioning DiD (pp)',[foot,'Supplied-spectrum augmentation advantage minus both-zero-spectrum augmentation advantage.'],stages,a.out,'Overview_conditioning_DiD')
    evolution(prim,'did_pp',f'Training-stage difference-in-differences | C1–{stages[-1]}',cohort,'Training-stage DiD (pp)',[foot,f'{nsign}/{num} primary Bonferroni-adjusted intervals exclude zero; adjusted intervals are retained in the source CSV.'],[s+'→'+t for s,t in primary],a.out,'Overview_training_DiD',True)
    meta={'stages':stages,'primary_training_did_tests':num,'adjusted_intervals_excluding_zero':nsign,'source_csv_sha256':{f:hashlib.sha256((a.input/f).read_bytes()).hexdigest() for f in ('paired_effects.csv','training_did.csv','conditioning_did.csv')},'plot_intervals':'existing pointwise 95% CIs; no recalculation','benchmark_n':{k:int(v) for k,v in ns.items()}}
    (a.out/'plot_provenance.json').write_text(json.dumps(meta,indent=2)+'\n');print(f'PASS: {K} stages, {num} primary training DiDs, {nsign} adjusted intervals exclude zero; {a.out}')
if __name__=='__main__':main()
