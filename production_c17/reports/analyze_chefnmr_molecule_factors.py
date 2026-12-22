#!/usr/bin/env python3
"""Read-only ChefNMR C1/C2 CFG=0/1/2 molecular-factors pilot analysis.

Inputs: original molecule-level candidates.csv, NOT aggregate comparison.md.
Outputs: long evaluation/descriptor table, per-molecule descriptors, stratified
accuracy, correlations, and clustered multivariable GEE estimates when
statsmodels is installed. No training or evaluation data are modified.

C1/C2 run names are pinned to the Nov 2026 experiments. All outcomes use
'condition=experimental' (the actual supplied NMR spectra, vs zero controls).
SpecTeach is a published experimental spectrum benchmark, even if some scripts
historically labeled it 'synthetic'.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog('rdApp.warning')

RUNS = {
    ('C1', 0): 'aug723_ref728_experimental_full_v1',
    ('C1', 1): 'aug723_ref728_cfg1_added_20261110',
    ('C1', 2): 'aug723_ref728_experimental_full_v1',
    ('C2', 0): 'aug1406_ref1423_experimental_full_v1',
    ('C2', 1): 'aug1406_ref1423_cfg1_added_20261110',
    ('C2', 2): 'aug1406_ref1423_experimental_full_v1',
}
DATASETS = {'bmrb100': 79, 'specteach': 213}
MODELS = ('augmented', 'reference')
CONDITION = 'experimental'

# Frozen Top-1 and Oracle-10 molecule counts from the validated C1/C2 reports.
# Guard against silently analyzing a different run, seed, or candidate set.
# Entries are (Top-1 correct, Oracle-10 correct). No values are computed from
# fabricated or aggregate-only molecule-level observations.
EXPECTED = {
    # BMRB100
    ('bmrb100','C1',0,'augmented'):(24,45),
    ('bmrb100','C1',0,'reference'):(15,31),
    ('bmrb100','C2',0,'augmented'):(27,46),
    ('bmrb100','C2',0,'reference'):(18,33),
    ('bmrb100','C1',1,'augmented'):(27,43),
    ('bmrb100','C1',1,'reference'):(14,30),
    ('bmrb100','C2',1,'augmented'):(30,43),
    ('bmrb100','C2',1,'reference'):(17,33),
    ('bmrb100','C1',2,'augmented'):(29,43),
    ('bmrb100','C1',2,'reference'):(15,27),
    ('bmrb100','C2',2,'augmented'):(29,41),
    ('bmrb100','C2',2,'reference'):(18,29),
    # SpecTeach
    ('specteach','C1',0,'augmented'):(135,185),
    ('specteach','C1',0,'reference'):(102,153),
    ('specteach','C2',0,'augmented'):(143,184),
    ('specteach','C2',0,'reference'):(103,151),
    ('specteach','C1',1,'augmented'):(149,185),
    ('specteach','C1',1,'reference'):(113,147),
    ('specteach','C2',1,'augmented'):(150,182),
    ('specteach','C2',1,'reference'):(113,146),
    ('specteach','C1',2,'augmented'):(147,182),
    ('specteach','C1',2,'reference'):(115,146),
    ('specteach','C2',2,'augmented'):(151,178),
    ('specteach','C2',2,'reference'):(121,154),
}


def asbool(x, where):
    text = str(x).strip().lower()
    if text in {'true', '1', 'yes'}:
        return True
    if text in {'false', '0', 'no'}:
        return False
    raise ValueError(f'{where}: unexpected boolean {x!r}')


def read_result_file(path, dataset, model, cfg):
    """Read original 10 candidates per molecule and compute two binary outcomes."""
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline='', encoding='utf-8') as f:
        rd = csv.DictReader(f)
        required = {'molecule_id','condition','candidate','exact_graph_match',
                    'target_canonical','dataset','guidance','model'}
        if not required.issubset(rd.fieldnames or []):
            raise ValueError(f'{path}: missing columns {required - set(rd.fieldnames or [])}')
        by_mol = defaultdict(list)
        for r in rd:
            if r['condition'] != CONDITION:
                continue
            if (r['dataset'] != dataset or float(r['guidance']) != cfg or
                    not r['model'].startswith(model + '_epoch')):
                raise ValueError(f'{path}: mismatch in dataset/guidance/model: {r}')
            mid = str(r['molecule_id']).strip()
            c = int(r['candidate'])
            if c not in range(1, 11):
                raise ValueError(f'{path}: invalid candidate {c}')
            by_mol[mid].append((c, asbool(r['exact_graph_match'],path), r['target_canonical'].strip()))
    if len(by_mol) != DATASETS[dataset]:
        raise ValueError(f'{path}: expected {DATASETS[dataset]} molecules; found {len(by_mol)}')
    result = {}
    for mid, items in by_mol.items():
        items.sort()
        if [x[0] for x in items] != list(range(1, 11)):
            raise ValueError(f'{path}: missing/duplicate candidates for {mid}')
        targets = {x[2] for x in items}
        if len(targets) != 1 or not next(iter(targets)):
            raise ValueError(f'{path}: inconsistent targets for {mid}')
        result[mid] = {
            'target_smiles':items[0][2],
            'top1':int(items[0][1]),
            'oracle10':int(any(item[1] for item in items)),
        }
    return result


def molecule_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f'Invalid target SMILES: {smiles!r}')
    full = Chem.AddHs(mol)
    atom_counts = Counter(atom.GetSymbol() for atom in full.GetAtoms())
    if not set(atom_counts).issubset({'C','H','N','O'}):
        raise ValueError(f'Out-of-domain elements in evaluated SMILES {smiles!r}: {dict(atom_counts)}')
    exchangeable_h = sum(1 for atom in full.GetAtoms() if atom.GetSymbol() == 'H'
                         and atom.GetNeighbors()[0].GetSymbol() in {'N', 'O'})
    return {
        'molecular_weight':float(Descriptors.MolWt(mol)),
        'heavy_atoms':int(mol.GetNumHeavyAtoms()),
        'total_atoms_with_h':int(full.GetNumAtoms()),
        'aromatic':int(rdMolDescriptors.CalcNumAromaticRings(mol)>0),
        'aromatic_rings':int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        'rotatable_bonds':int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        'fraction_csp3':float(rdMolDescriptors.CalcFractionCSP3(mol)),
        'hbond_donors':int(rdMolDescriptors.CalcNumHBD(mol)),
        'hbond_acceptors':int(rdMolDescriptors.CalcNumHBA(mol)),
        'exchangeable_NH_OH_h':int(exchangeable_h),
        'has_exchangeable_NH_OH':int(exchangeable_h > 0),
        'n_C':atom_counts['C'], 'n_H':atom_counts['H'],
        'n_N':atom_counts['N'], 'n_O':atom_counts['O'],
    }


def save_gee(data, outcome, out, use_gee):
    """Exploratory GEE logistic fits with clustering by molecule."""
    if not use_gee:
        return 'Skipped (--no-gee)'
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except ImportError:
        return 'Skipped: statsmodels is unavailable; descriptive files were generated'
    # Use only two main chemistry predictors in the primary model to limit collinearity;
    # all outcomes repeated by CFG/checkpoint/model and clustered by molecule.
    df = data.copy()
    df['chem_size_sd'] = (df['heavy_atoms'] - df['heavy_atoms'].mean()) / df['heavy_atoms'].std()
    df['model'] = pd.Categorical(df['model'], categories=['reference','augmented'])
    df['dataset'] = pd.Categorical(df['dataset'], categories=['specteach','bmrb100'])
    df['cfg'] = pd.Categorical(df['cfg'], categories=[0,1,2])
    df['checkpoint'] = pd.Categorical(df['checkpoint'], categories=['C1','C2'])
    specs = {
        'primary': (
            f'{outcome} ~ C(dataset) + C(model)*C(cfg) + C(checkpoint) + '
            'chem_size_sd + aromatic + C(model):chem_size_sd + C(model):aromatic'
        ),
        'dataset_sensitivity': (
            f'{outcome} ~ C(dataset)*C(cfg) + C(model) + C(checkpoint) + '
            'chem_size_sd + aromatic + C(dataset):chem_size_sd + C(dataset):aromatic'
        ),
    }
    rows = []
    logs = []
    for model_name, formula in specs.items():
        try:
            fitted = smf.gee(formula, groups='molecule_key', data=df,
                             family=sm.families.Binomial(),
                             cov_struct=sm.cov_struct.Exchangeable()).fit(maxiter=200)
            conf = fitted.conf_int()
            for label in fitted.params.index:
                coef = float(fitted.params[label])
                lo,hi = map(float,conf.loc[label])
                pval = float(fitted.pvalues[label])
                rows.append({'outcome':outcome, 'specification':model_name,
                             'term':label, 'coefficient_log_odds':coef,
                             'odds_ratio':math.exp(max(-700,min(700,coef))),
                             'odds_ratio_95ci_lower':math.exp(max(-700,min(700,lo))),
                             'odds_ratio_95ci_upper':math.exp(max(-700,min(700,hi))),
                             'p_value_exploratory':pval})
            logs.append(f'{outcome} {model_name}: fitted, converged={fitted.converged}')
        except Exception as exc:
            logs.append(f'{outcome} {model_name}: FAILED: {type(exc).__name__}: {exc}')
    if rows:
        pd.DataFrame(rows).to_csv(out/f'gee_{outcome}_exploratory.csv',index=False)
    return '\n'.join(logs)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.home()/'spec2mol-chefnmr')
    ap.add_argument('--out',type=Path,default=None)
    ap.add_argument('--no-gee',action='store_true',help='Generate descriptive analysis without statsmodels GEE')
    ap.add_argument('--no-aggregate-guard',action='store_true',help='Skip comparison to validated C1/C2 benchmark counts (for development only)')
    args=ap.parse_args()
    root=args.root.expanduser().resolve()
    out=(args.out or root/'reports'/'benchmark_factors_cfg012_c1c2_20261111').expanduser().resolve()
    results_root=root/'logs'/'experimental_comparisons'
    frames=[]
    reference_molecules={}
    sources=[]
    for (checkpoint,cfg),run in RUNS.items():
        for dataset in DATASETS:
            for model in MODELS:
                file=results_root/run/'results'/f'{dataset}_{model}_cfg{cfg}'/'candidates.csv'
                rows=read_result_file(file,dataset,model,cfg)
                sources.append(str(file))
                for molecule_id,values in rows.items():
                    key=(dataset,molecule_id)
                    old=reference_molecules.get(key)
                    if old is None:
                        reference_molecules[key]=values['target_smiles']
                    elif old != values['target_smiles']:
                        raise ValueError(f'Nonidentical target SMILES across runs: {key}: {old} / {values["target_smiles"]}')
                    frames.append({'checkpoint':checkpoint,'cfg':cfg,'dataset':dataset,
                                   'model':model, 'condition':CONDITION,
                                   'molecule_id':molecule_id,
                                   'molecule_key':f'{dataset}::{molecule_id}', **values})
    df=pd.DataFrame(frames)
    # All datasets/conditions/CFG/model/checkpoint combinations must have identical molecule IDs
    # and exactly one outcome per molecule. Using aggregate summary percentages is prohibited.
    if len(df) != (79+213)*3*2*2:
        raise ValueError(f'Unexpected total rows: {len(df)}')
    if df.duplicated(['dataset','molecule_id','checkpoint','cfg','model']).any():
        raise ValueError('Duplicate molecule/run combinations')
    desc=pd.DataFrame([
        {'dataset':k[0], 'molecule_id':k[1],
         'molecule_key':f'{k[0]}::{k[1]}', 'target_smiles':v,
         **molecule_descriptors(v)} for k,v in reference_molecules.items()
    ])
    data=df.merge(desc.drop(columns=['target_smiles']),how='left',
                  on=['dataset','molecule_id','molecule_key'],validate='many_to_one')
    if data['heavy_atoms'].isna().any():
        raise ValueError('Descriptor join failed')
    out.mkdir(parents=True,exist_ok=True)
    desc.sort_values(['dataset','molecule_id']).to_csv(out/'molecule_descriptors.csv',index=False)
    data.sort_values(['dataset','molecule_id','checkpoint','cfg','model']).to_csv(out/'molecule_level_results.csv',index=False)
    accuracy = data.groupby(['dataset','checkpoint','cfg','model'],observed=True).agg(
        n=('top1','size'),top1_fraction=('top1','mean'),oracle10_fraction=('oracle10','mean')
    ).reset_index()
    if not args.no_aggregate_guard:
        for item in accuracy.itertuples(index=False):
            key=(item.dataset,item.checkpoint,int(item.cfg),item.model)
            found=(round(item.top1_fraction*item.n),round(item.oracle10_fraction*item.n))
            if EXPECTED[key] != found:
                raise ValueError(f'AGGREGATE GUARD FAILED {key}: expected {EXPECTED[key]}, got {found}. '
                                 'Check candidate files/configuration before interpreting results.')
        print('AGGREGATE GUARD PASS: all 24 C1/C2 CFG=0/1/2 summaries match validated results')
    accuracy.to_csv(out/'accuracy_by_dataset_checkpoint_cfg_model.csv',index=False)
    # interpretable molecule-level size categories, defined within each dataset
    desc['size_group'] = desc.groupby('dataset')['heavy_atoms'].transform(
        lambda x: pd.cut(x, bins=[-np.inf,7,10,14,np.inf],
                         labels=['2-7','8-10','11-14','15+']))
    bygroup=data.merge(desc[['dataset','molecule_id','size_group']],on=['dataset','molecule_id'],validate='many_to_one')
    summary=bygroup.groupby(['dataset','checkpoint','cfg','model','size_group'],observed=True).agg(
        n=('top1','size'),top1_fraction=('top1','mean'),oracle10_fraction=('oracle10','mean')
    ).reset_index()
    summary.to_csv(out/'accuracy_by_size_group.csv',index=False)
    spec=bygroup.groupby(['dataset','checkpoint','cfg','model','aromatic'],observed=True).agg(
        n=('top1','size'),top1_fraction=('top1','mean'),oracle10_fraction=('oracle10','mean')
    ).reset_index()
    spec.to_csv(out/'accuracy_by_aromaticity.csv',index=False)
    corr=[]
    for dataset,group in desc.groupby('dataset'):
        keys=['heavy_atoms','aromatic','aromatic_rings','rotatable_bonds','fraction_csp3',
              'has_exchangeable_NH_OH','molecular_weight','n_O','n_N']
        mat=group[keys].corr(method='spearman')
        mat.to_csv(out/f'descriptor_correlations_{dataset}.csv')
        corr.append({'dataset':dataset,'n':len(group),'heavy_atoms_vs_aromatic_spearman':
                    mat.loc['heavy_atoms','aromatic'], 'heavy_atoms_vs_aromatic_rings_spearman':
                    mat.loc['heavy_atoms','aromatic_rings']})
    pd.DataFrame(corr).to_csv(out/'confounding_diagnostics.csv',index=False)
    notes=[]
    for metric in ('top1','oracle10'):
        notes.append(save_gee(data,metric,out,not args.no_gee))
    manifest={
        'script':'analyze_chefnmr_molecule_factors.py',
        'scope':'C1,C2; cfg=0,1,2; reference and augmented; BMRB100 n=79, SpecTeach n=213',
        'scope_note':'Actual supplied NMR conditions, named experimental in candidate files. Both datasets are originally experimental.',
        'number_of_molecules':len(desc),'number_of_molecule_run_outcomes':len(data),
        'input_candidate_files':sources,
        'limitations':[
            'Observational associations and exploratory GEE, not causal effects.',
            'Each molecule appears repeatedly; GEE accounts for within-molecule correlation.',
            'Aromaticity and molecular size can be correlated, reported together.',
            'No solvent-quality or OH/NH peak visibility labels inferred from SMILES.',
            'Only model-compatible CHON molecules; 79 BMRB100 and 213 SpecTeach.',
            'BMRB100 previously informed augmentation calibration: not an untouched holdout.',
            'C1/C2 are not independently trained replicates and share molecules.',
            'No multiple-testing correction; inferential p values are exploratory.',
        ],
        'gee_logs':notes,
    }
    (out/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print('PASS:',len(desc),'molecules,',len(data),'molecule/run rows')
    print('Outputs:',out)
    print(accuracy.to_string(index=False))
    print('GEE:', '\n'.join(notes))
    return 0

if __name__=='__main__':
    sys.exit(main())
