#!/usr/bin/env python3
"""Consolidate ChefNMR C1 / C2 metrics and paired inference, without GPU work.

Indium command (from ~/spec2mol-chefnmr):
  ./venv/bin/python reports/export_chefnmr_c1_c2_statistics.py \
    --root . --out reports/experimental_c1_c2_stats_20261110/ChefNMR_C1_C2_Statistics_COMPLETE.csv

Input CSVs already produced by prior verified analyses:
  reports/experimental_c1_c2_stats_20261110/absolute_figures/figure_source_provenance.csv
  reports/experimental_c1_c2_stats_20261110/paired_c1_and_c2.csv
  reports/experimental_c1_c2_stats_20261110/within_model_c1_to_c2.csv (optional)

No predictions are regenerated and no original source files are modified.
"""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path

METRICS = ('top1_exact', 'oracle_top10', 'oracle_top5', 'first_tanimoto', 'best_tanimoto', 'valid_fraction')
LABEL = {'top1_exact':'Top-1 exact', 'oracle_top10':'Oracle Top-10',
         'oracle_top5':'Oracle Top-5', 'first_tanimoto':'First-candidate Tanimoto',
         'best_tanimoto':'Best-of-10 Tanimoto', 'valid_fraction':'Valid generated candidates'}
INFER_NAME = {'top1_exact':'top1','oracle_top10':'oracle10'}
DATASETS = {'bmrb100':('BMRB100','experimental',79), 'specteach':('SpecTeach','synthetic',213)}
# Discordant molecule counts independently documented in the C1 paired-results table.
# Used only as a fallback when the consolidated paired CSV omits counts/raw p-values.
C1_DISCORDANCE = {
    ('bmrb100',0,'top1_exact'):(14,5), ('bmrb100',0,'oracle_top10'):(17,3),
    ('bmrb100',2,'top1_exact'):(17,3), ('bmrb100',2,'oracle_top10'):(19,3),
    ('specteach',0,'top1_exact'):(50,17), ('specteach',0,'oracle_top10'):(37,5),
    ('specteach',2,'top1_exact'):(49,17), ('specteach',2,'oracle_top10'):(41,5),
}
CKPTS = {('C1','augmented'):(723,741888), ('C1','reference'):(728,725089),
         ('C2','augmented'):(1406,1422156), ('C2','reference'):(1423,1417756)}
FIELDS = [
    'comparison_type', 'checkpoint', 'dataset', 'spectra_origin', 'n_molecules',
    'guidance_cfg', 'metric', 'metric_label', 'metric_unit', 'value_A_label',
    'value_A_raw_0to1', 'value_A_0to100', 'value_B_label', 'value_B_raw_0to1',
    'value_B_0to100', 'delta_A_minus_B_0to100', 'delta_unit',
    'ci95_low_delta_0to100','ci95_high_delta_0to100','ci_method',
    'mcnemar_exact_p_unadjusted','mcnemar_p_holm_adjusted',
    'holm_family','holm_significant_at_0_05','paired_test_scope',
    'augmented_only_n','reference_only_n','c2_only_n','c1_only_n',
    'source_note'
]

def load(path: Path) -> list[dict]:
    with path.open(newline='',encoding='utf-8-sig') as f:
        items = list(csv.DictReader(f))
    if not items:
        raise ValueError(f'Empty file: {path}')
    return items

def num_or_blank(x):
    if x is None or str(x).strip()=='' or str(x).strip().lower()=='none':
        return ''
    return float(x)

def scalar(row, field):
    v = float(row[field]);
    if not math.isfinite(v) or not -1.000001 <= v <= 1.000001:
        raise ValueError(f'Invalid {field} {v}')
    return v

def build(provenance_path,paired_path,longitudinal_path,out_path):
    # Canonical model absolute means from original Stage A summary.csv audits
    records = {}
    provenance = load(provenance_path)
    for r in provenance:
        if r['condition']!='experimental':
            continue
        cp,ds,cfg,model = r['checkpoint'],r['dataset'],int(float(r['guidance'])),r['model']
        k=(cp,ds,cfg,model)
        if k in records: raise ValueError(f'Duplicate summary row {k}')
        if int(float(r['n_molecules']))!=DATASETS[ds][2]: raise ValueError(f'Wrong N {k}')
        records[k] = {m:scalar(r,m) for m in METRICS}
    expected={(cp,ds,cfg,model) for cp in ('C1','C2') for ds in DATASETS
              for cfg in (0,2) for model in ('augmented','reference')}
    if set(records)!=expected: raise ValueError(f'Summary coverage mismatch: {set(records)^expected}')

    paired = {}
    for r in load(paired_path):
        m={'top1':'top1_exact','oracle10':'oracle_top10'}.get(r['metric'])
        if not m: continue
        k=(r['checkpoint'],r['dataset'],int(float(r['cfg'])),m)
        if k in paired: raise ValueError(f'Duplicate primary statistics {k}')
        paired[k]=r
    expected_p={(cp,ds,cfg,m) for cp in ('C1','C2') for ds in DATASETS
                for cfg in (0,2) for m in ('top1_exact','oracle_top10')}
    if set(paired)!=expected_p:raise ValueError(f'Paired stats missing {expected_p-set(paired)}')

    longitudinal={}
    if longitudinal_path and longitudinal_path.is_file():
        for r in load(longitudinal_path):
            m={'top1':'top1_exact','oracle10':'oracle_top10'}.get(r['metric'])
            if m:
                k=(r['dataset'],int(float(r['cfg'])),r['model'],m)
                if k in longitudinal:raise ValueError(f'Duplicate longitudinal statistics {k}')
                longitudinal[k]=r

    def buildrow(analysis,checkpoint,ds,cfg,m,A,B,alabel,blabel,note):
        n=DATASETS[ds][2]
        unit='Tanimoto score points (×100)' if 'tanimoto' in m else 'percentage points (pp)'
        return dict(comparison_type=analysis,checkpoint=checkpoint,
                    dataset=DATASETS[ds][0], spectra_origin=DATASETS[ds][1],n_molecules=n,
                    guidance_cfg=cfg,metric=m,metric_label=LABEL[m],metric_unit=('Tanimoto similarity (0–1)' if 'tanimoto' in m else 'fraction (0–1)'),
                    value_A_label=alabel,value_A_raw_0to1=A,value_A_0to100=A*100,
                    value_B_label=blabel,value_B_raw_0to1=B,value_B_0to100=B*100,
                    delta_A_minus_B_0to100=(A-B)*100,delta_unit=unit,
                    ci95_low_delta_0to100='',ci95_high_delta_0to100='',ci_method='',
                    mcnemar_exact_p_unadjusted='',mcnemar_p_holm_adjusted='',holm_family='',
                    holm_significant_at_0_05='',paired_test_scope='',augmented_only_n='',reference_only_n='',
                    c2_only_n='',c1_only_n='',source_note=note)
    output=[]
    for cp in ('C1','C2'):
        for ds in DATASETS:
            for cfg in (0,2):
                for m in METRICS:
                    A=records[cp,ds,cfg,'augmented'][m]
                    B=records[cp,ds,cfg,'reference'][m]
                    row=buildrow('within_checkpoint_augmented_minus_reference',cp,ds,cfg,m,A,B,
                                 'augmented','reference-only','Source: verified original Stage A summary.csv.')
                    if m in INFER_NAME:
                        stat=paired[cp,ds,cfg,m]
                        if abs((A-B)*100-float(stat['delta_pp']))>0.11:
                            raise ValueError(f'Inconsistent paired contrast: {cp}, {ds}, CFG {cfg}, {m}')
                        row['ci95_low_delta_0to100']=num_or_blank(stat.get('ci95_low_pp'))
                        row['ci95_high_delta_0to100']=num_or_blank(stat.get('ci95_high_pp'))
                        row['ci_method']='20,000 paired molecule-bootstrap resamples; percentile 95% CI'
                        row['mcnemar_exact_p_unadjusted']=num_or_blank(stat.get('mcnemar_exact_p'))
                        row['mcnemar_p_holm_adjusted']=num_or_blank(stat.get('holm_adjusted_mcnemar_p'))
                        row['holm_family']=f'{cp}: 8 comparisons (2 datasets × 2 CFG × Top-1/Oracle-10)'
                        if row['mcnemar_p_holm_adjusted']!='':
                            row['holm_significant_at_0_05']=int(row['mcnemar_p_holm_adjusted']<.05)
                        row['paired_test_scope']='within checkpoint; exact two-sided McNemar'
                        row['augmented_only_n']=stat.get('augmented_only','')
                        row['reference_only_n']=stat.get('reference_only','')
                        if cp=='C1' and (row['mcnemar_exact_p_unadjusted']=='' or row['augmented_only_n']==''):
                            a_only, r_only = C1_DISCORDANCE[ds,cfg,m]
                            if row['augmented_only_n']=='' : row['augmented_only_n']=a_only
                            if row['reference_only_n']=='' : row['reference_only_n']=r_only
                            discordant=a_only+r_only
                            p_raw=min(1.,2*sum(math.comb(discordant,k) for k in range(min(a_only,r_only)+1))/(2**discordant))
                            if row['mcnemar_exact_p_unadjusted']=='':row['mcnemar_exact_p_unadjusted']=p_raw
                    output.append(row)

    for model in ('reference','augmented'):
        for ds in DATASETS:
            for cfg in (0,2):
                for m in METRICS:
                    A=records['C2',ds,cfg,model][m]
                    B=records['C1',ds,cfg,model][m]
                    row=buildrow('between_checkpoints_C2_minus_C1_within_model','C1_vs_C2',ds,cfg,m,A,B,
                                 f'C2_{model}',f'C1_{model}',
                                 'Training progression; same evaluation molecules, checkpoints from one training trajectory.')
                    if m in INFER_NAME:
                        stat=longitudinal.get((ds,cfg,model,m))
                        if stat:
                            if abs((A-B)*100-float(stat['c2_minus_c1_pp']))>1e-6:
                                raise ValueError(f'Inconsistent longitudinal contrast {ds},CFG{cfg},{model},{m}')
                            row['ci95_low_delta_0to100']=num_or_blank(stat.get('ci95_low_pp'))
                            row['ci95_high_delta_0to100']=num_or_blank(stat.get('ci95_high_pp'))
                            row['ci_method']='20,000 paired molecule-bootstrap resamples; percentile 95% CI'
                            row['mcnemar_exact_p_unadjusted']=num_or_blank(stat.get('exploratory_mcnemar_p_unadjusted'))
                            row['c2_only_n']=stat.get('c2_only','')
                            row['c1_only_n']=stat.get('c1_only','')
                            row['paired_test_scope']='between checkpoints; exploratory exact McNemar (not Holm-adjusted)'
                    output.append(row)

    for ds in DATASETS:
        for cfg in (0,2):
            for m in METRICS:
                c2=records['C2',ds,cfg,'augmented'][m]-records['C2',ds,cfg,'reference'][m]
                c1=records['C1',ds,cfg,'augmented'][m]-records['C1',ds,cfg,'reference'][m]
                row=buildrow('between_checkpoints_change_in_augmentation_advantage','C1_vs_C2',ds,cfg,m,c2,c1,
                             'C2_(augmented_minus_reference)','C1_(augmented_minus_reference)',
                             'Descriptive difference-in-differences; paired interaction CI/p not calculated.')
                output.append(row)

    assert len(output)==120,(len(output),)
    out_path.parent.mkdir(parents=True,exist_ok=True)
    with out_path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader();writer.writerows(output)
    print('WROTE',out_path)
    print('ROWS:',len(output),'C1/C2 within-checkpoint=48; C1 vs C2 model progression=48; advantage-change=24')
    print('Paired training-progress inference available:',len(longitudinal),'out of 16 Top-1/Oracle-10 comparisons')
    for cp in ('C1','C2'):
        v=[r for r in output if r['checkpoint']==cp and r['holm_significant_at_0_05']!='']
        print(cp,'Holm-significant primary tests:',sum(r['holm_significant_at_0_05'] for r in v),'/',len(v))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--provenance',type=Path)
    p.add_argument('--paired',type=Path)
    p.add_argument('--longitudinal',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    stats=a.root/'reports/experimental_c1_c2_stats_20261110'
    prov=a.provenance or stats/'absolute_figures/figure_source_provenance.csv'
    paired=a.paired or stats/'paired_c1_and_c2.csv'
    long=a.longitudinal or stats/'within_model_c1_to_c2.csv'
    out=a.out or stats/'ChefNMR_C1_C2_Statistics_COMPLETE.csv'
    build(prov,paired,long,out)
if __name__=='__main__': main()
