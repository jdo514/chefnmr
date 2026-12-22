#!/usr/bin/env python3
"""ChefNMR C1-C3 publication figures and molecule-paired statistics.

Run on NMRbox indium, in ~/spec2mol-chefnmr:
    ./venv/bin/python reports/make_chefnmr_c1_c3_rebinned_figures.py --check-only
    ./venv/bin/python reports/make_chefnmr_c1_c3_rebinned_figures.py \
       --out reports/experimental_C1_C3_rebinned_20261112 --bootstrap 20000

No inference, checkpoint access, job control, or network access. Read-only
input, writes only to --out. Figures are PDFs/SVGs/PNGs.

C1/C2/C3 SpecTeach inputs are exclusively the corrected 13C-rebinned runs.
BMRB100 comes from the existing independent historical evaluation runs.
BMRB100 C3 CFG1 uses the separately completed two-job evaluation (never interpolated).

Top-1 is the FIRST sampled candidate, not a confidence-ranked structure.
Oracle Top-5/10 uses ground-truth selection among candidates.
SpecTeach's evaluator mode 'experimental' means supplied SYNTHETIC NMR.

C1/C2/C3 have one training trajectory per model, not replicate trainings.
Paired bootstrap resamples molecules, not independent models/seeds.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# All source directories and checkpoint identities are explicit; no filesystem
# auto-discovery, which could silently select an older uncorrected test run.
RUNS = {
    ('C1','specteach',0): 'c1_specteach_c13_rebinned_20261111',
    ('C1','specteach',1): 'c1_specteach_c13_rebinned_20261111',
    ('C1','specteach',2): 'c1_specteach_c13_rebinned_20261111',
    ('C2','specteach',0): 'c2_specteach_c13_rebinned_20261111',
    ('C2','specteach',1): 'c2_specteach_c13_rebinned_20261111',
    ('C2','specteach',2): 'c2_specteach_c13_rebinned_20261111',
    ('C3','specteach',0): 'paired_c3_aug1984_ref2006_c13harmonized_cfg012_v2',
    ('C3','specteach',1): 'paired_c3_aug1984_ref2006_c13harmonized_cfg012_v2',
    ('C3','specteach',2): 'paired_c3_aug1984_ref2006_c13harmonized_cfg012_v2',
    ('C1','bmrb100',0): 'aug723_ref728_experimental_full_v1',
    ('C1','bmrb100',1): 'aug723_ref728_cfg1_added_20261110',
    ('C1','bmrb100',2): 'aug723_ref728_experimental_full_v1',
    ('C2','bmrb100',0): 'aug1406_ref1423_experimental_full_v1',
    ('C2','bmrb100',1): 'aug1406_ref1423_cfg1_added_20261110',
    ('C2','bmrb100',2): 'aug1406_ref1423_experimental_full_v1',
    ('C3','bmrb100',0): 'aug1984_ref2006_step1998743_experimental_full_v1',
    ('C3','bmrb100',1): 'c3_bmrb100_cfg1_completion_20261112',
    ('C3','bmrb100',2): 'aug1984_ref2006_step1998743_experimental_full_v1',
}
CHECKPOINTS = {
    'C1': {'augmented': (723,741888), 'reference': (728,725089)},
    'C2': {'augmented': (1406,1422156), 'reference': (1423,1417756)},
    'C3': {'augmented': (1984,1997844), 'reference': (2006,1998743)},
}
EXPECTED_N = {'bmrb100': 79, 'specteach': 213}
STAGES = ('C1','C2','C3')
DATASETS = ('bmrb100','specteach')
METRICS = (
    ('top1', 'Top-1 exact structure match'),
    ('oracle10', 'Oracle Top-10 coverage'),
    ('oracle5', 'Oracle Top-5 coverage'),
    ('first_tanimoto', 'First-candidate Tanimoto'),
    ('best_tanimoto', 'Best-of-10 Tanimoto'),
    ('valid_fraction', 'Chemically valid candidates'),
)
SHORT = {'top1': 'Top-1 exact', 'oracle10':'Oracle Top-10', 'oracle5':'Oracle Top-5',
         'first_tanimoto':'First Tanimoto','best_tanimoto':'Best Tanimoto',
         'valid_fraction':'Valid candidates'}
SUMMARY_NAMES = {'top1':'top1_exact','oracle10':'oracle_top10','oracle5':'oracle_top5',
                 'first_tanimoto':'first_tanimoto','best_tanimoto':'best_tanimoto',
                 'valid_fraction':'valid_fraction'}

TEAL = '#087E8B'
DARK = '#29323C'
MUTED = '#61717D'
GRID = '#E0E7EB'
BLUE = '#2476B5'
ORANGE = '#EF7D14'
THIRD = '#7A579D'
STAGE_COLORS = {'C1':BLUE,'C2':ORANGE,'C3':THIRD}
STAGE_MARKERS = {'C1':'o','C2':'D','C3':'s'}


def rows_csv(path:Path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing source file: {path}')
    with path.open(newline='') as f:
        r = csv.DictReader(f)
        if not r.fieldnames: raise ValueError(f'Empty CSV header: {path}')
        return list(r)


def write_csv(path:Path, rows):
    if not rows:return
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def numeric_bool(s, label):
    if s in (True, False):return int(s)
    s=str(s).strip()
    if s in ('1','1.0','True','true'):return 1
    if s in ('0','0.0','False','false'):return 0
    raise ValueError(f'Invalid binary {label}: {s!r}')


def make_per_molecule(path, dataset, model, cfg):
    records=rows_csv(path)
    required={'molecule_id','condition','candidate','exact_graph_match','tanimoto',
              'valid_full','target_canonical','guidance','steps','model','dataset','atom_order'}
    assert records, f'Empty predictions {path}'
    missing=required-set(records[0]);assert not missing, f'{path}: missing columns {missing}'
    n=EXPECTED_N[dataset]
    if len(records)!=n*2*10:
        raise ValueError(f'{path}: {len(records)} rows (expected {n*2*10})')
    grouped=defaultdict(list)
    for r in records:
        if r['condition'] not in ('experimental','zero') or r['dataset']!=dataset or r['atom_order']!='shuffled':
            raise ValueError(f'{path}: unexpected condition, dataset, or atom order: {r}')
        if float(r['guidance']) != float(cfg) or int(r['steps']) != 50:
            raise ValueError(f'{path}: unexpected CFG/steps: {r}')
        if not r['model'].startswith(model+'_epoch'):
            raise ValueError(f'{path}: wrong checkpoint model {r["model"]}')
        idx=int(r['candidate']); assert 1<=idx<=10, f'{path}: candidate {idx}'
        t=r.get('tanimoto')
        try:sim=float(t)
        except (TypeError,ValueError):sim=float('nan')
        if not math.isfinite(sim): sim=0.0
        if not 0<=sim<=1:raise ValueError(f'{path}: invalid tanimoto {sim}')
        exact=numeric_bool(r['exact_graph_match'],'exact_graph_match')
        valid=numeric_bool(r['valid_full'],'valid_full')
        key=(r['condition'],str(r['molecule_id']))
        grouped[key].append((idx,exact,valid,sim,r['target_canonical']))
    data={}
    for mode in ('experimental','zero'):
        out={}
        for (condition,mol_id),items in grouped.items():
            if condition!=mode:continue
            items.sort(key=lambda x:x[0])
            if [x[0] for x in items]!=list(range(1,11)):
                raise ValueError(f'{path}: duplicate or missing candidate index for {mol_id}')
            targets={x[4] for x in items}
            if len(targets)!=1 or not next(iter(targets)):
                raise ValueError(f'{path}: inconsistent target for {mol_id}')
            out[mol_id]={
                'target':items[0][4],
                'top1':float(items[0][1]),
                'oracle5':float(max(x[1] for x in items[:5])),
                'oracle10':float(max(x[1] for x in items)),
                'first_tanimoto':float(items[0][3]),
                'best_tanimoto':float(max(x[3] for x in items)),
                'valid_fraction':float(sum(x[2] for x in items)/10),
            }
        if len(out)!=n:raise ValueError(f'{path}: mode {mode}: {len(out)} molecules (expected {n})')
        data[mode]=out
    if set(data['experimental'])!=set(data['zero']):
        raise ValueError(f'{path}: supplied and zero molecule IDs differ')
    return data


def find_summary_row(comparison_csv, dataset, model, cfg, mode):
    records=rows_csv(comparison_csv)
    hit=[r for r in records if r['dataset']==dataset and r['model']==model
         and float(r['guidance'])==float(cfg) and r['condition']==mode
         and r['atom_order']=='shuffled' and int(r['seed'])==42]
    if len(hit)!=1:raise ValueError(f'{comparison_csv}: {len(hit)} matching rows, expected 1 for {dataset}/{model}/{cfg}/{mode}')
    return hit[0]


def validate_metadata(summary, stage, model, dataset):
    epoch,step=CHECKPOINTS[stage][model]
    for name,want in (('epoch',epoch),('optimizer_step',step),('n_molecules',EXPECTED_N[dataset])):
        if int(summary[name])!=want:
            raise ValueError(f'{stage} {dataset} {model}: {name} {summary[name]} != {want}')


def validate_summary(summary, data, path):
    for metric,_ in METRICS:
        observed=np.mean([v[metric] for v in data.values()])
        reference=float(summary[SUMMARY_NAMES[metric]])
        if not np.isclose(observed,reference,rtol=0,atol=2e-7):
            raise ValueError(f'Summary mismatch {path} {metric}: candidates={observed:.9f}, summary={reference:.9f}')


def validate_cross_sources(preds):
    # Across all checkpoints and both models, each molecule ID must refer to
    # an identical canonical target (within a dataset).
    targets={}
    for (stage,dataset,cfg,model),d in preds.items():
        for mode in ('experimental','zero'):
            for mol,item in d[mode].items():
                k=(dataset,mol)
                if k in targets and targets[k]!=item['target']:
                    raise ValueError(f'Canonical target differs across comparisons: {k}')
                targets[k]=item['target']
    for dataset in DATASETS:
        keys=[set(d['experimental']) for (s,ds,c,m),d in preds.items() if ds==dataset]
        if not keys:continue
        if any(k!=keys[0] for k in keys[1:]):
            raise ValueError(f'{dataset} molecule ID sets differ across models/checkpoints')


def load_all(root):
    logs=root/'logs/experimental_comparisons'
    preds={};source=[]
    for (stage,dataset,cfg),run in RUNS.items():
        directory=logs/run
        file=directory/'comparison/all_model_results.csv'
        for model in ('augmented','reference'):
            predpath=directory/'results'/f'{dataset}_{model}_cfg{cfg}'/'candidates.csv'
            data=make_per_molecule(predpath,dataset,model,cfg)
            for mode in ('experimental','zero'):
                summary=find_summary_row(file,dataset,model,cfg,mode)
                validate_metadata(summary,stage,model,dataset)
                validate_summary(summary,data[mode],predpath)
            preds[stage,dataset,cfg,model]=data
            source.append({'stage':stage,'dataset':dataset,'cfg':cfg,'model':model,
                           'directory':str(directory),'predictions':str(predpath),
                           'sha256':hashlib.sha256(predpath.read_bytes()).hexdigest(),
                           'n_molecules':EXPECTED_N[dataset]})
            print(f'PASS {stage:2} {dataset:8} CFG{cfg} {model:9} '
                  f'Top1={100*np.mean([v["top1"] for v in data["experimental"].values()]):.2f}% '
                  f'Top10={100*np.mean([v["oracle10"] for v in data["experimental"].values()]):.2f}%',flush=True)
    validate_cross_sources(preds)
    return preds,source


def vector(preds,stage,dataset,cfg,model,mode,metric,ids):
    d=preds[stage,dataset,cfg,model][mode]
    if set(ids)!=set(d):raise ValueError(f'Molecule IDs mismatch: {stage}/{dataset}/{cfg}/{model}/{mode}')
    return np.asarray([d[x][metric] for x in ids],dtype=float)


def boot_ci(diff,B,key,quantiles=(2.5,97.5)):
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little'))
    n=len(diff);means=np.empty(B)
    for start in range(0,B,512):
        k=min(512,B-start)
        ix=rng.integers(0,n,size=(k,n))
        means[start:start+k]=diff[ix].mean(axis=1)*100
    return tuple(float(v) for v in np.percentile(means,quantiles))


def exact_mcnemar(a,r):
    gained=int(np.sum((a==1)&(r==0)))
    lost=int(np.sum((a==0)&(r==1)))
    n=gained+lost
    if n==0:return gained,lost,1.0
    k=min(gained,lost)
    # Exact binomial two-sided tail, avoids SciPy dependency.
    p=min(1.0,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
    return gained,lost,p


def holm_adjust(rows,key='mcnemar_exact_p'):
    rows=sorted(rows,key=lambda r:float(r[key]))
    last=0.0;count=len(rows)
    for i,row in enumerate(rows):
        last=max(last,min(1.0,(count-i)*float(row[key])))
        row['holm_adjusted_p']=last


def analyses(preds,B):
    absolute=[];paired=[];conditioning=[];did=[];discord=[];progression=[]
    for stage in STAGES:
        for dataset in DATASETS:
            for cfg in (0,1,2):
                if (stage,dataset,cfg) not in RUNS:continue
                ids=sorted(preds[stage,dataset,cfg,'augmented']['experimental'])
                for model in ('augmented','reference'):
                    for mode in ('experimental','zero'):
                        for metric,_ in METRICS:
                            v=vector(preds,stage,dataset,cfg,model,mode,metric,ids)
                            absolute.append({'stage':stage,'dataset':dataset,'cfg':cfg,'model':model,
                                             'mode':mode,'metric':metric,'n':len(ids),
                                             'mean':float(v.mean()),'value100':float(100*v.mean()),
                                             'optimizer_step':CHECKPOINTS[stage][model][1],
                                             'epoch':CHECKPOINTS[stage][model][0]})
                for metric,_ in METRICS:
                    a=vector(preds,stage,dataset,cfg,'augmented','experimental',metric,ids)
                    r=vector(preds,stage,dataset,cfg,'reference','experimental',metric,ids)
                    az=vector(preds,stage,dataset,cfg,'augmented','zero',metric,ids)
                    rz=vector(preds,stage,dataset,cfg,'reference','zero',metric,ids)
                    delta=a-r
                    lo,hi=boot_ci(delta,B,f'{stage}/{dataset}/{cfg}/{metric}/paired')
                    row={'stage':stage,'dataset':dataset,'cfg':cfg,'metric':metric,'n':len(ids),
                         'augmented':float(a.mean()),'reference':float(r.mean()),
                         'delta_pp':float(delta.mean()*100),'ci95_low':lo,'ci95_high':hi,
                         'bootstrap_resamples':B}
                    if metric in ('top1','oracle5','oracle10'):
                        gained,lost,p=exact_mcnemar(a,r)
                        row.update({'augmented_only':gained,'reference_only':lost,'mcnemar_exact_p':p})
                        discord.append({'stage':stage,'dataset':dataset,'cfg':cfg,'metric':metric,
                                        'augmented_only':gained,'reference_only':lost,'both_or_neither':len(ids)-gained-lost})
                    paired.append(row)
                    # Conditionally supplied NMR vs all-zero spectral input.
                    cond=delta-(az-rz)
                    cl,ch=boot_ci(cond,B,f'{stage}/{dataset}/{cfg}/{metric}/conditioning')
                    conditioning.append({'stage':stage,'dataset':dataset,'cfg':cfg,'metric':metric,'n':len(ids),
                                        'aug_minus_ref_with_spectra_pp':float(delta.mean()*100),
                                        'aug_minus_ref_zero_pp':float((az-rz).mean()*100),
                                        'conditioning_did_pp':float(cond.mean()*100),
                                        'ci95_low':cl,'ci95_high':ch})
        tests=[x for x in paired if x['stage']==stage and x['metric'] in ('top1','oracle10')]
        holm_adjust(tests)
    contrasts=[('C1','C2'),('C2','C3'),('C1','C3')]
    for before,after in contrasts:
        for ds in DATASETS:
            for cfg in (0,1,2):
                if (before,ds,cfg) not in RUNS or (after,ds,cfg) not in RUNS:continue
                ids=sorted(preds[before,ds,cfg,'augmented']['experimental'])
                for model in ('augmented','reference'):
                    for metric,_ in METRICS:
                        before_v=vector(preds,before,ds,cfg,model,'experimental',metric,ids)
                        after_v=vector(preds,after,ds,cfg,model,'experimental',metric,ids)
                        diff=after_v-before_v
                        lo,hi=boot_ci(diff,B,f'{before}/{after}/{ds}/{cfg}/{model}/{metric}/progress')
                        progression.append({'from':before,'to':after,'dataset':ds,'cfg':cfg,'model':model,
                                            'metric':metric,'n':len(ids),'change100':float(100*diff.mean()),
                                            'ci95_low':lo,'ci95_high':hi})
                for metric,_ in METRICS:
                    a0=vector(preds,before,ds,cfg,'augmented','experimental',metric,ids)
                    r0=vector(preds,before,ds,cfg,'reference','experimental',metric,ids)
                    a1=vector(preds,after,ds,cfg,'augmented','experimental',metric,ids)
                    r1=vector(preds,after,ds,cfg,'reference','experimental',metric,ids)
                    diff=(a1-r1)-(a0-r0)
                    lo,hi=boot_ci(diff,B,f'{before}/{after}/{ds}/{cfg}/{metric}/did')
                    did.append({'from':before,'to':after,'dataset':ds,'cfg':cfg,'metric':metric,'n':len(ids),
                                'advantage_before_pp':float(100*(a0-r0).mean()),
                                'advantage_after_pp':float(100*(a1-r1).mean()),
                                'did_pp':float(100*diff.mean()),'ci95_low':lo,'ci95_high':hi,
                                'bootstrap_resamples':B})
    # Family-wise-conservative intervals for *all* primary C1->C2,
    # C2->C3, C1->C3 tests, incl. both datasets and available CFGs.
    primary=[x for x in did if x['metric'] in ('top1','oracle10')]
    m=len(primary)
    q=100*(.05/m)/2
    for row in primary:
        before,after,ds,cfg,metric=row['from'],row['to'],row['dataset'],row['cfg'],row['metric']
        ids=sorted(preds[before,ds,cfg,'augmented']['experimental'])
        v=lambda s,model:vector(preds,s,ds,cfg,model,'experimental',metric,ids)
        d=(v(after,'augmented')-v(after,'reference'))-(v(before,'augmented')-v(before,'reference'))
        low,high=boot_ci(d,B,f'{before}/{after}/{ds}/{cfg}/{metric}/did', (q,100-q))
        row['bonferroni_n_tests']=m
        row['bonferroni_confidence_percent']=100*(1-.05/m)
        row['bonferroni_low']=low;row['bonferroni_high']=high
    return absolute,paired,conditioning,did,discord,progression


def plot_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.0,
                         'axes.titlesize':12,'axes.labelsize':10,
                         'pdf.fonttype':42,'ps.fonttype':42,
                         'axes.edgecolor':GRID,'axes.labelcolor':DARK,
                         'xtick.color':DARK,'ytick.color':DARK,
                         'text.color':DARK,'savefig.facecolor':'white'})
    return plt,Line2D


def savefig(fig,out,name):
    for ext in ('pdf','svg','png'):
        fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',pad_inches=.20,
                    dpi=240,facecolor='white')


def tidy(ax,grid_axis='x'):
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis=grid_axis,color=GRID,linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y',length=0,pad=7)


def get(rows,**kwargs):
    found=[r for r in rows if all(r.get(k)==v for k,v in kwargs.items())]
    if len(found)!=1:raise ValueError(f'Found {len(found)} rows for {kwargs}')
    return found[0]


def stage_accuracy(out,stage,absolute):
    plt,Line2D=plot_setup()
    avail=[(ds,cfg) for ds in DATASETS for cfg in (0,1,2) if (stage,ds,cfg) in RUNS]
    y=np.arange(len(avail))[::-1]
    fig,axes=plt.subplots(1,2,figsize=(14.2,5.8),sharey=True)
    for ax,metric,panel in zip(axes,('top1','oracle10'),('A','B')):
        for yi,(ds,cfg) in zip(y,avail):
            a=get(absolute,stage=stage,dataset=ds,cfg=cfg,model='augmented',mode='experimental',metric=metric)['value100']
            r=get(absolute,stage=stage,dataset=ds,cfg=cfg,model='reference',mode='experimental',metric=metric)['value100']
            ax.plot([r,a],[yi,yi],color='#ADB9BF',lw=2.4,zorder=2)
            ax.scatter([r],[yi],facecolors='white',edgecolors=DARK,s=75,linewidths=1.6,zorder=3)
            ax.scatter([a],[yi],c=TEAL,s=75,edgecolors='white',linewidths=.6,zorder=4)
            ax.annotate(f'{a-r:+.1f} pp',xy=(a,yi),xytext=(7,-4),textcoords='offset points',
                        weight='bold',color=TEAL,fontsize=8.9,clip_on=False)
        ax.set_xlim(0,112);ax.set_xticks(np.arange(0,101,20));ax.set_xlabel('Performance (%)',labelpad=8)
        ax.set_yticks(y,[('BMRB100' if ds=='bmrb100' else 'SpecTeach')+f'  ·  CFG {cfg}' for ds,cfg in avail])
        ax.set_ylim(-.6,len(avail)-.4);ax.set_title(f'{panel}   {SHORT[metric]}',loc='left',weight='bold',pad=12)
        tidy(ax)
    aep,astep=CHECKPOINTS[stage]['augmented']; rep,rstep=CHECKPOINTS[stage]['reference']
    fig.suptitle(f'{stage}  |  ChefNMR structure identification',fontsize=17,weight='bold',ha='left',x=.08,y=.99)
    fig.text(.08,.925,f'Augmented epoch {aep} ({astep:,} steps)  |  Reference-only epoch {rep} ({rstep:,} steps)',fontsize=10.4)
    fig.text(.08,.889,'Supplied NMR  |  BMRB100: experimental (n=79)  ·  SpecTeach: binned (n=213)',fontsize=9.5,color=MUTED)
    fig.legend(handles=[Line2D([0],[0],marker='o',linestyle='none',markerfacecolor='white',markeredgecolor=DARK,markeredgewidth=1.5,label='Reference-only'),
                        Line2D([0],[0],marker='o',linestyle='none',markerfacecolor=TEAL,markeredgecolor=TEAL,label='Augmented')],
               bbox_to_anchor=(.92,.969),loc='upper right',frameon=False,ncol=2)
    fig.text(.08,.015,'Top-1 = first sampled candidate; Oracle Top-10 = correct structure among 10. Signed annotations: augmented minus reference (pp).',fontsize=8.8,color=MUTED)
    fig.tight_layout(rect=[.04,.045,.99,.85]);savefig(fig,out,f'Fig01_{stage}_experimental_accuracy');plt.close(fig)


def progression_accuracy(out,metric,absolute):
    plt,_=plot_setup()
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.4),sharey=True)
    for ax,ds in zip(axes,DATASETS):
        for cfg in (0,1,2):
            for model in ('reference','augmented'):
                points=[]
                for i,stage in enumerate(STAGES):
                    if (stage,ds,cfg) not in RUNS:continue
                    x=get(absolute,stage=stage,dataset=ds,cfg=cfg,model=model,mode='experimental',metric=metric)['value100']
                    points.append((i,x))
                if not points:continue
                xx,yy=zip(*points)
                ax.plot(xx,yy,'-' if model=='augmented' else '--',lw=1.8,
                        color=(TEAL if model=='augmented' else DARK),alpha=1-.22*cfg,
                        marker=('o' if cfg==0 else ('D' if cfg==1 else 's')),
                        label=f'{model}  CFG {cfg}')
        ax.set_title(('BMRB100 · experimental' if ds=='bmrb100' else 'SpecTeach · binned')+f'  (n={EXPECTED_N[ds]})',loc='left',weight='bold')
        ax.set_xticks(range(3),STAGES)
        ax.set_xlabel('Training comparison (matched checkpoints)');ax.set_ylim(0,101)
        ax.set_yticks(np.arange(0,101,20));tidy(ax,grid_axis='y')
    axes[0].set_ylabel('Accuracy (%)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.015),fontsize=9)
    fig.suptitle(f'{SHORT[metric]}  |  C1–C3 training progression',x=.06,ha='left',weight='bold',fontsize=15)
    fig.text(.065,.885,'Solid teal: augmented; dashed dark: reference-only. Marker shape indicates CFG. Unavailable CFG 1 at C3/BMRB100 is not connected.',fontsize=9,color=MUTED)
    fig.tight_layout(rect=[0,.095,1,.83]);savefig(fig,out,f'Fig02_C1_C3_{metric}_progression');plt.close(fig)


def advantage_plot(out,paired,metric='top1'):
    plt,_=plot_setup()
    fig,axes=plt.subplots(1,2,figsize=(12.9,5.4),sharey=True)
    for ax,ds in zip(axes,DATASETS):
        for cfg in (0,1,2):
            points=[]
            for i,stage in enumerate(STAGES):
                rows=[x for x in paired if x['stage']==stage and x['dataset']==ds and x['cfg']==cfg and x['metric']==metric]
                if not rows:continue
                p=rows[0];points.append((i,p))
            if not points:continue
            xx=[x for x,_ in points];yy=[r['delta_pp'] for _,r in points]
            low=[r['delta_pp']-r['ci95_low'] for _,r in points];hi=[r['ci95_high']-r['delta_pp'] for _,r in points]
            ax.errorbar(xx,yy,yerr=[low,hi],linestyle='-',linewidth=1.3,
                        color=STAGE_COLORS['C1'] if cfg==0 else (TEAL if cfg==1 else THIRD),
                        marker=('o' if cfg==0 else ('D' if cfg==1 else 's')),
                        markersize=6,elinewidth=1,capsize=3,label=f'CFG {cfg}')
        ax.axhline(0,color=DARK,lw=.9)
        ax.set_title(('BMRB100 · experimental' if ds=='bmrb100' else 'SpecTeach · binned'),loc='left',weight='bold')
        ax.set_xticks(range(3),STAGES);ax.set_xlim(-.2,2.2)
        ax.set_xlabel('Training comparison');ax.set_ylabel('Augmented − reference (pp)')
        tidy(ax,grid_axis='y')
    axes[0].legend(loc='upper right',frameon=False,fontsize=9)
    fig.suptitle(f'Augmentation advantage  |  {SHORT[metric]}',x=.07,ha='left',weight='bold',fontsize=15)
    fig.text(.07,.90,'Molecule-paired 95% percentile bootstrap confidence intervals; one training trajectory per model.',fontsize=9,color=MUTED)
    fig.tight_layout(rect=[.03,.025,.98,.85]);savefig(fig,out,f'Fig03_C1_C3_{metric}_advantage_CI');plt.close(fig)


def six_panel(out,absolute,model):
    plt,_=plot_setup()
    fig,axes=plt.subplots(2,3,figsize=(14.9,8.8))
    for k,((metric,title),ax) in enumerate(zip(METRICS,axes.flat)):
        for ds in DATASETS:
            for cfg in (0,2):
                points=[]
                for i,stage in enumerate(STAGES):
                    if (stage,ds,cfg) not in RUNS:continue
                    r=get(absolute,stage=stage,dataset=ds,cfg=cfg,model=model,mode='experimental',metric=metric)
                    points.append((i,r['value100']))
                if not points:continue
                xx,yy=zip(*points)
                ax.plot(xx,yy,linestyle='-' if cfg==0 else '--',marker='o' if cfg==0 else 's',
                        color=TEAL if ds=='specteach' else BLUE,linewidth=1.8,
                        label=('SpecTeach' if ds=='specteach' else 'BMRB100')+f' · CFG {cfg}')
        ax.set_title(f'{chr(65+k)}  {title}',loc='left',weight='bold',fontsize=10.6)
        ax.set_xticks(range(3),STAGES);ax.set_xlim(-.14,2.14)
        ax.set_ylim(0,105 if metric in ('top1','oracle5','oracle10','valid_fraction') else 105)
        ax.set_ylabel('Rate (%)' if metric not in ('first_tanimoto','best_tanimoto') else 'Similarity ×100')
        tidy(ax,grid_axis='y')
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc='lower center',bbox_to_anchor=(.5,.01),frameon=False,fontsize=10)
    fig.suptitle(f'{model.capitalize()} training progression  |  six evaluation metrics',x=.07,y=.98,ha='left',fontsize=16,weight='bold')
    fig.text(.07,.936,'Supplied NMR; binned SpecTeach and existing BMRB100; CFG 0/2. Only common stage observations shown.',fontsize=9.5,color=MUTED)
    fig.tight_layout(rect=[.03,.09,.98,.90]);savefig(fig,out,f'Fig04_C1_C3_sixpanel_{model}');plt.close(fig)


def did_plot(out,did):
    plt,_=plot_setup()
    metrics=('top1','oracle10')
    fig,axes=plt.subplots(1,2,figsize=(14.1,7.2),sharey=False)
    for ax,metric in zip(axes,metrics):
        rows=[r for r in did if r['metric']==metric]
        # BMRB100 first then rebinned SpecTeach, distinct rows for CFG and transition.
        rows.sort(key=lambda r:(DATASETS.index(r['dataset']),int(r['cfg']),
                                [('C1','C2'),('C2','C3'),('C1','C3')].index((r['from'],r['to']))))
        y=np.arange(len(rows))[::-1]
        for yi,r in zip(y,rows):
            clr={'C1→C2':BLUE,'C2→C3':ORANGE,'C1→C3':THIRD}[r['from']+'→'+r['to']]
            x=r['did_pp']
            ax.errorbar(x,yi,xerr=[[x-r['ci95_low']],[r['ci95_high']-x]],fmt='o',color=clr,
                        elinewidth=1.6,capthick=1.4,capsize=2.5,markersize=5.7,zorder=3)
        ax.axvline(0,color=DARK,lw=.9)
        ax.set_yticks(y,[('BMRB100' if r['dataset']=='bmrb100' else 'SpecTeach')+f'  · CFG {r["cfg"]} · {r["from"]}→{r["to"]}' for r in rows],fontsize=8.4)
        ax.set_xlabel('Difference in augmentation advantage (pp)')
        ax.set_title(SHORT[metric],loc='left',weight='bold');tidy(ax)
    fig.suptitle('Training-stage difference-in-differences  |  C1–C3',x=.075,ha='left',fontsize=16,weight='bold')
    fig.text(.075,.914,'DiD = (augmented − reference) at later checkpoint minus earlier checkpoint.',fontsize=10)
    fig.text(.075,.885,'Bars: pointwise 95% molecule-paired bootstrap CIs. Family-wise Bonferroni intervals are in the CSV table.',fontsize=9,color=MUTED)
    fig.tight_layout(rect=[.045,.055,.99,.85]);savefig(fig,out,'Fig05_C1_C3_training_stage_DiD');plt.close(fig)


def conditioning_plot(out,rows):
    plt,_=plot_setup()
    fig,axes=plt.subplots(1,2,figsize=(13.8,7.2))
    for ax,metric in zip(axes,('top1','oracle10')):
        sub=[r for r in rows if r['metric']==metric and r['cfg'] in (0,2)]
        sub.sort(key=lambda r:(DATASETS.index(r['dataset']),r['cfg'],STAGES.index(r['stage'])))
        y=np.arange(len(sub))[::-1]
        for yi,r in zip(y,sub):
            x=r['conditioning_did_pp']
            ax.errorbar(x,yi,xerr=[[x-r['ci95_low']],[r['ci95_high']-x]],fmt='o',
                        color=STAGE_COLORS[r['stage']],elinewidth=1.5,capsize=2.8,markersize=6)
        ax.axvline(0,color=DARK,lw=.9)
        ax.set_yticks(y,[('BMRB100' if r['dataset']=='bmrb100' else 'SpecTeach')+f' · CFG {r["cfg"]} · {r["stage"]}' for r in sub],fontsize=8.6)
        ax.set_xlabel('Augmentation × spectral-conditioning interaction (pp)')
        ax.set_title(SHORT[metric],loc='left',weight='bold');tidy(ax)
    fig.suptitle('Conditioning difference-in-differences  |  C1–C3',x=.07,ha='left',fontsize=16,weight='bold')
    fig.text(.07,.914,'DiD = (augmented − reference) with supplied spectra − (augmented − reference) with all-zero spectra.',fontsize=9.4)
    fig.text(.07,.883,'Pointwise 95% molecule-paired bootstrap CIs. SpecTeach supplied spectra are synthetic; BMRB100 are experimental.',fontsize=9,color=MUTED)
    fig.tight_layout(rect=[.035,.055,.99,.85]);savefig(fig,out,'Fig06_C1_C3_conditioning_DiD');plt.close(fig)


def make_notes(out, source, absolute, paired, did, B):
    txt=[
        '# ChefNMR C1–C3 figures: rebinned SpecTeach and BMRB100','',
        '## Identity and data provenance','',
        'SpecTeach C1, C2 and C3 are exclusively the corrected 13C-rebinned evaluations.',
        'BMRB100 uses existing historical full-structure evaluation runs (not rebinned).',
        'BMRB100 C3 CFG1 is evaluated separately with the same archived checkpoints; no values are fabricated.',
        'BMRB100 was previously used in augmentation-error calibration and is not fully independent of all method development.',
        '',
        '## Inference protocol','',
        'All results come from existing files, seed 42, 50 diffusion steps, ten candidates, shuffled atom ordering.',
        "The evaluator's `experimental` condition means **supplied** spectra; SpecTeach spectra are synthetic.",
        'Top-1 is first generated candidate (not model-ranked). Oracle Top-5/10 are target-aware recall metrics.',
        'True atom inventory is supplied; exact molecule splitting does not establish scaffold disjointness.',
        '',
        '## Reproducibility checks','',
        'Every candidate row is verified against its aggregate `all_model_results.csv` for six metrics, both conditions.',
        'All molecule IDs and canonical targets are matched across epochs/models for each dataset.',
        'Input prediction file SHA256 values are in `input_manifest.csv`. Original inference files are not modified.',
        '',
        '## Bootstrap and multiplicity','',
        f'- {B:,} paired resamples of molecules (NOT training seeds), deterministic per contrast. Full four-cell outcome vectors stay together in training-stage DiD.',
        '- Pointwise 95% percentile intervals for descriptive panels.',
        '- Exact McNemar test with Holm adjustment within each training stage across all available dataset × CFG × primary (Top-1, Top-10) comparisons.',
        '- Training-stage DiD uses no McNemar p-value (it is a four-cell interaction).',
        '- Conservative Bonferroni simultaneous intervals across all recorded primary stage DiDs are in `training_did.csv`.',
        '- Confidence intervals do not include variability across independently trained model seeds.',
        '',
        '## Figures','',
        '- `Fig01_C[1-3]_experimental_accuracy`: two panels, Top-1 and Oracle Top-10 for each checkpoint.',
        '- `Fig02_C1_C3_top1/oracle10_progression`: checkpoint progression (C1–C3), model and CFG.',
        '- `Fig03_C1_C3_top1/oracle10_advantage_CI`: augmentation effects with paired CIs.',
        '- `Fig04_C1_C3_sixpanel_augmented/reference`: all six metrics across C1–C3.',
        '- `Fig05_C1_C3_training_stage_DiD`: contrasts C1→C2, C2→C3, C1→C3.',
        '- `Fig06_C1_C3_conditioning_DiD`: interaction of augmentation with supplied vs zero spectra.',
        '',
        '## Checkpoint identities','',
    ]
    for stage in STAGES:
        a=CHECKPOINTS[stage]['augmented'];r=CHECKPOINTS[stage]['reference']
        txt.append(f'- {stage}: augmented epoch {a[0]} step {a[1]:,}; reference epoch {r[0]} step {r[1]:,}.')
    txt+=['','## Primary statistics (Supplied spectra; Top-1)','',
          '| Stage | Dataset | CFG | Aug (%) | Reference (%) | Δ (pp) | 95% CI (pp) |',
          '|---|---|---:|---:|---:|---:|---|']
    for row in paired:
        if row['metric']!='top1':continue
        txt.append(f'| {row["stage"]} | {row["dataset"]} | {row["cfg"]} | {100*row["augmented"]:.2f} | {100*row["reference"]:.2f} | {row["delta_pp"]:+.2f} | [{row["ci95_low"]:+.2f}, {row["ci95_high"]:+.2f}] |')
    txt+=['','## Training-stage DiD (Top-1, Oracle Top-10)','',
          '| Contrast | Dataset | CFG | Metric | DiD (pp) | 95% CI | Bonferroni simultaneous CI |',
          '|---|---|---:|---|---:|---|---|']
    for row in did:
        if row['metric'] not in ('top1','oracle10'):continue
        txt.append(f'| {row["from"]}→{row["to"]} | {row["dataset"]} | {row["cfg"]} | {row["metric"]} | {row["did_pp"]:+.2f} | [{row["ci95_low"]:+.2f}, {row["ci95_high"]:+.2f}] | [{row["bonferroni_low"]:+.2f}, {row["bonferroni_high"]:+.2f}] |')
    (out/'RESULTS_and_methods.md').write_text('\n'.join(txt)+'\n',encoding='utf-8')
    latex=['% Auto-generated Overleaf figure inclusions. Place PDF files under figures/.',
           '% Preamble: \\usepackage{graphicx}', '']
    files=[
        *[(f'Fig01_{s}_experimental_accuracy',f'{s}: Top-1 and Oracle Top-10 on binned SpecTeach and experimental BMRB100 at available CFG values.') for s in STAGES],
        ('Fig02_C1_C3_top1_progression','Top-1 exact-match recovery across matched training comparisons C1–C3.'),
        ('Fig02_C1_C3_oracle10_progression','Oracle Top-10 coverage across matched training comparisons C1–C3.'),
        ('Fig03_C1_C3_top1_advantage_CI','Augmentation advantages in Top-1 accuracy; 95% molecule-paired percentile bootstrap intervals.'),
        ('Fig03_C1_C3_oracle10_advantage_CI','Augmentation advantages in Oracle Top-10 accuracy; 95% molecule-paired percentile bootstrap intervals.'),
        ('Fig04_C1_C3_sixpanel_augmented','Six performance metrics for the augmented model across training comparisons.'),
        ('Fig04_C1_C3_sixpanel_reference','Six performance metrics for the reference-only model across training comparisons.'),
        ('Fig05_C1_C3_training_stage_DiD','Molecule-paired training-stage difference-in-differences with pointwise 95% confidence intervals; multiplicity-aware intervals tabulated separately.'),
        ('Fig06_C1_C3_conditioning_DiD','Molecule-paired augmentation-by-conditioning interaction contrasting supplied versus zero-spectrum input.'),
    ]
    for filename,caption in files:
        latex.extend(['\\begin{figure}[htbp]', '    \\centering',
                      f'    \\includegraphics[width=\\textwidth]{{figures/{filename}.pdf}}',
                      f'    \\caption{{{caption}}}',
                      '    \\label{fig:'+filename.lower().replace('_','-')+'}',
                      '\\end{figure}',''])
    (out/'Overleaf_C1_C3_figures.tex').write_text('\n'.join(latex)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root',type=Path,default=Path('.'),help='ChefNMR repository/worktree root')
    parser.add_argument('--out',type=Path,default=Path('reports/experimental_C1_C3_rebinned_20261112'))
    parser.add_argument('--bootstrap',type=int,default=20000)
    parser.add_argument('--check-only',action='store_true',help='Validate source files only; do not write outputs')
    args=parser.parse_args()
    if args.bootstrap<1000:parser.error('--bootstrap must be >=1000')
    root=args.root.resolve();out=args.out.resolve()
    print('=== SOURCE VALIDATION: 13C-REBINNED SPECTEACH / EXISTING BMRB100 ===',flush=True)
    pred,source=load_all(root)
    print(f'PASS: {len(pred)} model/dataset/CFG predictions; all six aggregate metrics verified. ',flush=True)
    if args.check_only:
        print('CHECK ONLY PASS. No outputs written.');return
    if out==root or root in out.parents and str(out).startswith(str(root/'logs')):
        parser.error('Choose an output location outside the input logs tree')
    out.mkdir(parents=True,exist_ok=True)
    print('=== MOLECULE-PAIRED BOOTSTRAP STATISTICS ===',flush=True)
    absolute,paired,conditioning,did,discord,progress=analyses(pred,args.bootstrap)
    write_csv(out/'input_manifest.csv',source)
    for name,records in [('absolute_metrics.csv',absolute),('paired_effects.csv',paired),
                         ('conditioning_did.csv',conditioning),('training_did.csv',did),
                         ('molecule_discordances.csv',discord),('training_progression.csv',progress)]:
        write_csv(out/name,records)
    print('=== RENDERING PUBLICATION FIGURES ===',flush=True)
    for s in STAGES:stage_accuracy(out,s,absolute)
    for m in ('top1','oracle10'):
        progression_accuracy(out,m,absolute)
        advantage_plot(out,paired,m)
    for model in ('augmented','reference'):six_panel(out,absolute,model)
    did_plot(out,did);conditioning_plot(out,conditioning)
    make_notes(out,source,absolute,paired,did,args.bootstrap)
    print(f'PASS: wrote 11 figures × PDF/SVG/PNG, statistics CSVs, methods, Overleaf TeX to {out}',flush=True)
    print('No GPU inference, HTCondor, training, checkpoint, or source-file changes.',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'FAILED: {type(exc).__name__}: {exc}',file=sys.stderr)
        sys.exit(1)
