#!/usr/bin/env python3
"""Molecule-paired C1->C2 difference-in-differences (DiD) for ChefNMR.

Use on NMRBox indium, from ~/spec2mol-chefnmr:
    ./venv/bin/python reports/compute_chefnmr_did.py \\
      --root . --out reports/experimental_c1_c2_stats_20261110/difference_in_differences \\
      --bootstrap 20000

Requires the previously run, audited reports/chefnmr_c2_paired_and_c1c2.py
and original evaluation files. Does not modify inputs, checkpoints, or HTCondor.

DiD per molecule = (C2_aug - C2_ref) - (C1_aug - C1_ref).
All FOUR outcomes of an individual molecule stay together in every resample.
Primary family = 2 datasets x 2 guidance settings x 2 metrics = 8 DiDs.
For these, also report Bonferroni simultaneous percentile intervals at
100 * (1 - 0.05/8) = 99.375% individual nominal confidence.
No hypothesis-test p-values are claimed from the bootstrap CI alone.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

DATASETS = ('bmrb100', 'specteach')
CFGS = (0, 2)
METRICS = ('top1', 'oracle10', 'oracle5', 'first_tanimoto', 'best_tanimoto', 'valid_fraction')
PRIMARY = ('top1', 'oracle10')
LABELS = {
    'top1':'Top-1 exact', 'oracle10':'Oracle Top-10',
    'oracle5':'Oracle Top-5', 'first_tanimoto':'First-candidate Tanimoto',
    'best_tanimoto':'Best-of-10 Tanimoto', 'valid_fraction':'Valid candidates',
}
CSV_METRICS = {'top1':'top1_exact','oracle10':'oracle_top10','oracle5':'oracle_top5',
               'first_tanimoto':'first_tanimoto','best_tanimoto':'best_tanimoto',
               'valid_fraction':'valid_fraction'}


def load_audited_module(root:Path):
    path = root/'reports/chefnmr_c2_paired_and_c1c2.py'
    if not path.is_file():
        raise FileNotFoundError(
            'Missing '+str(path)+'\nCopy the previously used C1/C2 paired-analysis script to reports/ first.'
        )
    spec=importlib.util.spec_from_file_location('audited_chefnmr_c1_c2_for_did',path)
    if not spec or not spec.loader:
        raise RuntimeError('Cannot load the existing audited analysis module')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bootstrap_paired(d:np.ndarray, count:int, label:str, base_seed:int):
    """Resample molecule IDs, not independently sampled model outcomes."""
    seed=int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], 'little') ^ base_seed
    rng=np.random.default_rng(seed)
    n=len(d)
    reps=np.empty(count, dtype=np.float64)
    cursor=0
    while cursor<count:
        k=min(500,count-cursor)
        # One draw includes the linked (C1/C2)x(aug/ref) outcomes for each ID.
        ids=rng.integers(0,n,size=(k,n))
        reps[cursor:cursor+k]=d[ids].mean(axis=1)*100.0
        cursor+=k
    q=np.quantile(reps,[0.003125,0.025,0.975,0.996875])
    return tuple(float(v) for v in q), seed


def write_csv(path:Path, rows:list[dict]):
    if not rows:
        raise ValueError('No rows')
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def crosscheck_against_previous_stats(root:Path, rows:list[dict]):
    path=root/'reports/experimental_c1_c2_stats_20261110/ChefNMR_C1_C2_Statistics_COMPLETE.csv'
    if not path.is_file():
        return 'Previous COMPLETE.csv not found; independently checked against audited input counts only.'
    with path.open(newline='',encoding='utf-8') as f:
        source=list(csv.DictReader(f))
    x={
        (r['dataset'].lower(),int(r['guidance_cfg']),r['metric']):
        float(r['delta_A_minus_B_0to100'])
        for r in source if r['comparison_type']=='between_checkpoints_change_in_augmentation_advantage'
    }
    if len(x)!=24:
        raise ValueError(f'Expected 24 difference-in-advantage rows in COMPLETE.csv, found {len(x)}')
    for r in rows:
        key=(r['dataset_key'],r['cfg'],CSV_METRICS[r['metric_key']])
        if key not in x or not np.isclose(r['did_C2_minus_C1'],x[key],rtol=0,atol=1e-8):
            raise ValueError(f'DiD aggregate parity failed for {key}: '
                             f'{r["did_C2_minus_C1"]} versus {x.get(key)}')
    return 'PASS: all 24 molecule-derived DiD point estimates equal the COMPLETE.csv aggregates.'


def make_primary_plot(rows:list[dict],out:Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    teal='#087E8B'; dark='#29323C'; grey='#A7B1BA'
    fig, axes=plt.subplots(1,2,figsize=(13.6,5.0),sharey=True)
    labels=['BMRB100  ·  CFG 0','BMRB100  ·  CFG 2',
            'SpecTeach  ·  CFG 0','SpecTeach  ·  CFG 2']
    pos=[3,2,1,0]
    primary=[r for r in rows if r['analysis_family']=='primary']
    extent=max(max(abs(r['ci95_low']),abs(r['ci95_high'])) for r in primary)
    bound=max(9, np.ceil((extent+3)/5)*5)
    for ax,metric,panel in zip(axes,PRIMARY,'AB'):
        rr=[r for ds in DATASETS for cfg in CFGS
            for r in primary if r['dataset_key']==ds and r['cfg']==cfg and r['metric_key']==metric]
        for yi,r in zip(pos,rr):
            est=r['did_C2_minus_C1']; lo=r['ci95_low']; hi=r['ci95_high']
            ax.plot([lo,hi],[yi,yi],color=grey,lw=2.3,zorder=2,solid_capstyle='round')
            ax.plot([lo,lo],[yi-.075,yi+.075],color=grey,lw=1.3,zorder=2)
            ax.plot([hi,hi],[yi-.075,yi+.075],color=grey,lw=1.3,zorder=2)
            ax.scatter([est],[yi],s=94,facecolor=teal,edgecolor='white',lw=1,zorder=4)
            shift=8 if est<bound*.75 else -10
            align='left' if shift>0 else 'right'
            ax.annotate(f'{est:+.1f} pp',(est,yi),xytext=(shift,-17 if shift>0 else 9),
                        textcoords='offset points',color=teal,weight='bold',fontsize=9,
                        ha=align,va='center')
        ax.axvline(0,color=dark,lw=1.1,zorder=1)
        ax.axhline(1.5,color='#DBE0E4',lw=1)
        ax.grid(axis='x',color='#E6EBEF',lw=.85)
        ax.set_axisbelow(True)
        ax.set_xlim(-bound,bound)
        ax.set_ylim(-.65,3.65)
        ax.set_yticks(pos, labels=labels,fontsize=9.7)
        ax.set_title(f'{panel}   {LABELS[metric]}',loc='left',weight='bold',fontsize=12.5,pad=19)
        ax.set_xlabel('Change in augmentation advantage (pp)',fontsize=10,labelpad=12)
        ax.tick_params(axis='y',length=0,pad=8)
        for spine in ('top','right','left'):ax.spines[spine].set_visible(False)
        ax.spines['bottom'].set_color('#C6CFD6')
    fig.suptitle('Did augmentation\'s advantage change between C1 and C2?',
                 x=.052,y=.987,ha='left',fontweight='bold',fontsize=15)
    fig.subplots_adjust(left=.192,right=.976,top=.79,bottom=.28,wspace=.26)
    fig.text(.192,.148,
             'DiD = (C2 augmented − C2 reference) − (C1 augmented − C1 reference).  Dots: estimates; bars: 95% paired bootstrap CIs.',
             fontsize=9.1,color='#374151')
    fig.text(.192,.113,
             'BMRB100: experimental (n=79); SpecTeach: synthetic (n=213). Each bootstrap draw resamples matched molecules across all four predictions.',
             fontsize=8.6,color='#56616A')
    fig.text(.192,.078,
             'Pointwise intervals are exploratory; see CSV for family-wise 99.375% Bonferroni intervals across eight primary contrasts.',
             fontsize=8.4,color='#56616A')
    for ext in ('pdf','png','svg'):
        fig.savefig(out/f'Fig_C1_C2_DiD_Top1_Oracle10.{ext}',dpi=220,facecolor='white')
    plt.close(fig)


def compute(root:Path, out:Path, B:int, seed:int):
    mod=load_audited_module(root)
    runs={'C1':'aug723_ref728_experimental_full_v1',
          'C2':'aug1406_ref1423_experimental_full_v1'}
    logs=root/'logs/experimental_comparisons'
    for checkpoint,run in runs.items():
        mod.check_manifest(logs,run,checkpoint)
    data={}
    for checkpoint,run in runs.items():
        for ds in DATASETS:
            for cfg in CFGS:
                for model in ('augmented','reference'):
                    d=mod.read_candidates(logs,run,ds,cfg,model)['experimental']
                    data[checkpoint,ds,cfg,model]=d
                    # Exact count parity, as done in the previously audited analysis.
                    obs=(sum(v['top1'] for v in d.values()),
                         sum(v['oracle10'] for v in d.values()))
                    expected=mod.EXPECTED[checkpoint][ds,cfg,model]
                    if obs!=expected:
                        raise ValueError(f'Prediction count mismatch: {checkpoint}/{ds}/CFG{cfg}/{model}: '
                                         f'{obs} != {expected}')
                    print(f'VERIFIED {checkpoint} {ds} CFG{cfg} {model}: Top1={obs[0]}, Oracle10={obs[1]}',flush=True)
    output=[]
    for ds in DATASETS:
        for cfg in CFGS:
            four={ (phase,model):data[phase,ds,cfg,model]
                for phase in ('C1','C2') for model in ('augmented','reference') }
            ids=sorted(next(iter(four.values())))
            for k,d in four.items():
                if set(d)!=set(ids):
                    raise ValueError(f'Unmatched molecule IDs in {ds}/CFG{cfg}/{k}')
            for molecule_id in ids:
                targets={v[molecule_id]['target'] for v in four.values()}
                if len(targets)!=1:
                    raise ValueError(f'Four-way target mismatch: {ds} CFG{cfg} {molecule_id}')
            for metric in METRICS:
                vectors={k:np.array([d[i][metric] for i in ids],dtype=np.float64)
                    for k,d in four.items()}
                c1a=vectors['C1','augmented'];c1r=vectors['C1','reference']
                c2a=vectors['C2','augmented'];c2r=vectors['C2','reference']
                d=(c2a-c2r)-(c1a-c1r)
                estimates=float(d.mean()*100)
                qs,used_seed=bootstrap_paired(d,B,f'{ds}/{cfg}/{metric}/C1C2_DiD',seed)
                ci_bonf_lo,ci95_lo,ci95_hi,ci_bonf_hi=qs
                primary=metric in PRIMARY
                output.append({
                    'analysis_family':'primary' if primary else 'exploratory',
                    'dataset':'BMRB100' if ds=='bmrb100' else 'SpecTeach',
                    'dataset_key':ds,'spectra_origin':'experimental' if ds=='bmrb100' else 'synthetic',
                    'cfg':cfg,'n_molecules':len(ids),
                    'metric_key':metric,'metric':LABELS[metric],
                    'unit':'Tanimoto score points (x100)' if 'tanimoto' in metric else 'percentage points (pp)',
                    'c1_augmented':float(c1a.mean()*100),
                    'c1_reference':float(c1r.mean()*100),
                    'c2_augmented':float(c2a.mean()*100),
                    'c2_reference':float(c2r.mean()*100),
                    'advantage_C1_aug_minus_ref':float((c1a-c1r).mean()*100),
                    'advantage_C2_aug_minus_ref':float((c2a-c2r).mean()*100),
                    'did_C2_minus_C1':estimates,
                    'ci95_low':ci95_lo,'ci95_high':ci95_hi,
                    'ci99_375_bonferroni_low':ci_bonf_lo if primary else '',
                    'ci99_375_bonferroni_high':ci_bonf_hi if primary else '',
                    'ci95_excludes_zero':int(ci95_lo>0 or ci95_hi<0),
                    'bonferroni_interval_excludes_zero':int(ci_bonf_lo>0 or ci_bonf_hi<0) if primary else '',
                    'bootstrap_resamples':B,'bootstrap_seed':used_seed,
                    'source':'Primary C1 and primary C2 candidate-level predictions (supplied spectra)',
                })
    validation=crosscheck_against_previous_stats(root,output)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'C1_C2_difference_in_differences_ALL6.csv',output)
    write_csv(out/'C1_C2_difference_in_differences_PRIMARY.csv',
              [r for r in output if r['analysis_family']=='primary'])
    make_primary_plot(output,out)
    prim=[r for r in output if r['analysis_family']=='primary']
    lines=[
        '# ChefNMR C1->C2 molecule-paired difference-in-differences','',
        'Question: Does the *augmentation advantage* change as both models train longer?',
        'DiD = (C2 augmented - C2 reference) - (C1 augmented - C1 reference).',
        f'Supplied spectra; {B:,} molecule-paired bootstrap draws, same IDs across all four cells.',
        'BMRB100 is experimental NMR (79 molecules); SpecTeach is synthetic NMR (213 molecules).',
        'Pointwise 95% CIs are exploratory. Family-wise-conservative 99.375% Bonferroni',
        'intervals are included for the eight primary comparisons (Top1/Oracle10 only).',
        'These are bootstrap percentile CIs; there are no McNemar tests for this 4-way interaction.',
        '', '## Primary results','',
        '| Dataset | CFG | Metric | C1 advantage | C2 advantage | DiD | Paired 95% CI | 99.375% Bonferroni CI |',
        '|---|---:|---|---:|---:|---:|---|---|'
    ]
    for r in prim:
        lines.append(f"| {r['dataset']} | {r['cfg']} | {r['metric']} | "
                     f"{r['advantage_C1_aug_minus_ref']:+.1f} | {r['advantage_C2_aug_minus_ref']:+.1f} | "
                     f"{r['did_C2_minus_C1']:+.1f} | "
                     f"[{r['ci95_low']:+.1f}, {r['ci95_high']:+.1f}] | "
                     f"[{r['ci99_375_bonferroni_low']:+.1f}, {r['ci99_375_bonferroni_high']:+.1f}] |")
    lines += ['','## Validation','',validation,'','## Interpretive limits','',
              '- A DiD near zero or confidence interval containing zero is NOT proof of equivalence or convergence.',
              '- These intervals quantify variability across evaluation molecules, not independent training seeds.',
              '- Only one training trajectory per model; epochs are observational checkpoints, not randomized time effects.',
              '- Experimental BMRB100 partly informed error calibration; not a fully untouched external test.',
              '- Repeated CFG metrics and Oracle Top-k are related; do not read 8 unadjusted 95% intervals as joint 95% coverage.',
              '', 'Primary C2 = aug1406_ref1423_experimental_full_v1. Secondary duplicate C2 is excluded.',
              'No inference jobs or checkpoints were modified.']
    (out/'C1_C2_DiD_report.md').write_text('\n'.join(lines)+'\n')
    (out/'C1_C2_DiD_provenance.json').write_text(json.dumps({
        'C1':runs['C1'],'C2':runs['C2'],'bootstrap_draws':B,
        'bootstrap_base_seed':seed,'primary_metrics':list(PRIMARY),'secondary_metrics':list(METRICS[2:]),
        'primary_family_size':8,'validation':validation,
    },indent=2)+'\n')
    print(validation,flush=True)
    print('WROTE:',out.resolve(),flush=True)
    for r in prim:
        print(f"{r['dataset']:9} CFG{r['cfg']} {r['metric']:13}: "
              f"DiD={r['did_C2_minus_C1']:+.1f} pp 95%CI=[{r['ci95_low']:+.1f}, {r['ci95_high']:+.1f}] "
              f"99.375% family-wise CI=[{r['ci99_375_bonferroni_low']:+.1f}, {r['ci99_375_bonferroni_high']:+.1f}]",
              flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,default=Path('reports/experimental_c1_c2_stats_20261110/difference_in_differences'))
    p.add_argument('--bootstrap',type=int,default=20000)
    p.add_argument('--seed',type=int,default=20261110)
    args=p.parse_args()
    if args.bootstrap<2000: p.error('--bootstrap must be at least 2000')
    compute(args.root.resolve(),args.out.resolve(),args.bootstrap,args.seed)

if __name__=='__main__':main()
