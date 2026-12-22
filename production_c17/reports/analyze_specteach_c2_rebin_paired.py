#!/usr/bin/env python3
"""Read-only molecule-paired C2 SpecTeach 13C rebinning analysis.

Run from ~/spec2mol-chefnmr on indium:
 ./venv/bin/python reports/analyze_specteach_c2_rebin_paired.py --root .

Reads original C2 CFG 0/2, original CFG 1, and rebinned C2 candidates.csv,
plus original/rebinned prepared c13_80.npy arrays. Only writes reports.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

OLD_02 = 'aug1406_ref1423_experimental_full_v1'
OLD_1 = 'aug1406_ref1423_cfg1_added_20261110'
REBIN = 'c2_specteach_c13_rebinned_20261111'
ORIGINAL_DATA = 'data/external_evaluation/specteach_chefnmr_graph_v1'
REBIN_DATA = 'data/external_evaluation/specteach_chefnmr_graph_rebinned_v1'
METRICS = ('top1', 'oracle10')
CONDITIONS = ('experimental', 'zero')
MODELS = ('augmented', 'reference')
N = 213


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline='') as fp:
        return list(csv.DictReader(fp))


def binary(value, path):
    val = str(value).strip()
    if val in ('1', '1.0', 'True'):
        return 1
    if val in ('0', '0.0', 'False'):
        return 0
    raise ValueError(f'{path}: unexpected exact match flag {value!r}')


def get_predictions(root, campaign, cfg, model):
    path = root/'logs/experimental_comparisons'/campaign/'results'/f'specteach_{model}_cfg{cfg}'/'candidates.csv'
    rows = read_csv(path)
    if len(rows) != N * 2 * 10:
        raise AssertionError(f'{path}: {len(rows)} candidates, expected {N*2*10}')
    required = {'molecule_id','condition','candidate','exact_graph_match','target_canonical',
                'guidance','steps','model','dataset','atom_order'}
    if not rows or not required <= set(rows[0]):
        raise AssertionError(f'{path}: missing {required - set(rows[0]) if rows else required}')
    grouped = defaultdict(list)
    for row in rows:
        if (row['dataset'] != 'specteach' or row['condition'] not in CONDITIONS
                or float(row['guidance']) != float(cfg) or int(row['steps']) != 50
                or row['atom_order'] != 'shuffled'
                or not row['model'].startswith(model+'_epoch')):
            raise AssertionError(f'{path}: inconsistent candidate settings: {row}')
        rank = int(row['candidate'])
        if not 1 <= rank <= 10:
            raise AssertionError(f'{path}: invalid candidate rank {rank}')
        grouped[row['condition'], row['molecule_id']].append((
            rank, binary(row['exact_graph_match'], path), row['target_canonical'],
            row.get('predicted_smiles','')))
    result = {}
    for condition in CONDITIONS:
        result[condition] = {}
        for (co, mid), entries in grouped.items():
            if co != condition:
                continue
            entries.sort(key=lambda t:t[0])
            if [x[0] for x in entries] != list(range(1,11)):
                raise AssertionError(f'{path}: missing or duplicate candidate indices: {co}/{mid}')
            if len({x[2] for x in entries}) != 1 or not entries[0][2]:
                raise AssertionError(f'{path}: inconsistent target: {co}/{mid}')
            result[condition][mid] = {
                'target':entries[0][2],
                'top1':entries[0][1],
                'oracle10':max(x[1] for x in entries),
                'predictions':tuple(x[3] for x in entries),
            }
        if len(result[condition]) != N:
            raise AssertionError(f'{path}: {len(result[condition])} molecules in {condition}, expected {N}')
    if set(result['experimental']) != set(result['zero']):
        raise AssertionError(f'{path}: different molecule IDs between modes')
    return result


def bootstrap_ci(arr, tag, iterations):
    if len(arr) == 0:
        raise ValueError('Cannot bootstrap empty set')
    seed = int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    values = np.empty(iterations, dtype=np.float64)
    pos = 0
    while pos < iterations:
        k = min(500, iterations-pos)
        idx = rng.integers(0, len(arr), size=(k,len(arr)))
        values[pos:pos+k] = 100*arr[idx].mean(axis=1)
        pos += k
    return tuple(float(x) for x in np.percentile(values, [2.5,97.5]))


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with path.open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, default=Path('reports/specteach_c13_rebin_c2_paired_20261112'))
    p.add_argument('--bootstrap', type=int, default=20000)
    a = p.parse_args()
    if a.bootstrap < 100:
        raise ValueError('--bootstrap must be >= 100')
    root = a.root.expanduser().resolve()
    out = (a.out if a.out.is_absolute() else root/a.out).resolve()
    orig_dir=root/ORIGINAL_DATA
    new_dir=root/REBIN_DATA
    ids_orig = [r['dataset_id'] for r in read_csv(orig_dir/'manifest.csv')]
    ids_new = [r['dataset_id'] for r in read_csv(new_dir/'manifest.csv')]
    if ids_orig != ids_new or len(ids_orig) != N or len(set(ids_orig)) != N:
        raise AssertionError('Original/rebinned manifest molecule ordering differs')
    c_old = np.load(orig_dir/'spectra/c13_80.npy', allow_pickle=False)
    c_new = np.load(new_dir/'spectra/c13_80.npy', allow_pickle=False)
    if c_old.shape != (N,80) or c_new.shape != (N,80):
        raise AssertionError(f'Unexpected carbon array dimensions {c_old.shape}, {c_new.shape}')
    is_changed = np.any(c_old != c_new, axis=1)
    changed = {m: bool(c) for m,c in zip(ids_orig, is_changed)}
    print(f'C13 vectors changed: {sum(changed.values())}/{N}; unchanged {N-sum(changed.values())}/{N}')
    assert sum(changed.values()) == 166, 'Expected 166 changed 13C vectors from audited reconstruction'

    logs = root/'logs/experimental_comparisons'
    old_runs = {0:OLD_02, 1:OLD_1, 2:OLD_02}
    old_data = {}
    new_data = {}
    for cfg in (0,1,2):
        old_manifest=json.loads((logs/old_runs[cfg]/'run_manifest.json').read_text())
        new_manifest=json.loads((logs/REBIN/'run_manifest.json').read_text())
        if old_manifest['script_hashes'] != new_manifest['script_hashes']:
            raise AssertionError(f'CFG {cfg}: inference code hashes changed')
        for model in MODELS:
            old_cp=old_manifest['checkpoints'][model]
            new_cp=new_manifest['checkpoints'][model]
            if (old_cp['path'],old_cp['epoch'],old_cp['global_step']) != (new_cp['path'],new_cp['epoch'],new_cp['global_step']):
                raise AssertionError(f'CFG {cfg} {model}: checkpoint differs')
        for k in ('seed','candidates','steps','atom_orders','modes'):
            if old_manifest['parameters'][k] != new_manifest['parameters'][k]:
                raise AssertionError(f'CFG {cfg}: inference setting {k} differs')
        for model in MODELS:
            old_data[cfg,model] = get_predictions(root, old_runs[cfg], cfg, model)
            new_data[cfg,model] = get_predictions(root, REBIN, cfg, model)
    print('PASS: checkpoints, code, parameters, 12 candidate files and molecule counts')

    # Index each observation by the exact original manifest order.
    per_molecule=[]
    summary=[]
    transitions={}
    for cfg in (0,1,2):
        for model in MODELS:
            for condition in CONDITIONS:
                old=old_data[cfg,model][condition]
                new=new_data[cfg,model][condition]
                if set(old)!=set(ids_orig) or set(new)!=set(ids_orig):
                    raise AssertionError(f'CFG{cfg}/{model}/{condition}: molecule IDs disagree')
                if any(old[mid]['target'] != new[mid]['target'] for mid in ids_orig):
                    raise AssertionError(f'CFG{cfg}/{model}/{condition}: structure target changed')
                if condition=='zero':
                    num_preds_changed=sum(old[mid]['predictions']!=new[mid]['predictions'] for mid in ids_orig)
                    print(f'ZERO prediction list differences CFG {cfg} {model}: {num_preds_changed}/213')
                for metric in METRICS:
                    left=np.array([old[mid][metric] for mid in ids_orig],dtype=np.int8)
                    right=np.array([new[mid][metric] for mid in ids_orig],dtype=np.int8)
                    transitions[cfg,model,condition,metric]=(left,right)
                    for i,mid in enumerate(ids_orig):
                        per_molecule.append({'molecule_id':mid,'c13_changed':int(changed[mid]),
                          'cfg':cfg,'model':model,'condition':condition,'metric':metric,
                          'original_correct':int(left[i]),'rebinned_correct':int(right[i]),
                          'change':int(right[i]-left[i])})
                    for subset in ('all','changed','unchanged'):
                        idx=np.array([True if subset=='all' else (changed[mid]==(subset=='changed'))
                                      for mid in ids_orig],dtype=bool)
                        l=left[idx];r=right[idx];diff=r.astype(int)-l.astype(int)
                        ci=bootstrap_ci(diff, f'{cfg}/{model}/{condition}/{metric}/{subset}',a.bootstrap)
                        summary.append({'cfg':cfg,'model':model,'condition':condition,
                          'metric':metric,'subset':subset,'n':len(diff),'original_correct':int(l.sum()),
                          'rebinned_correct':int(r.sum()),'gained':int(((l==0)&(r==1)).sum()),
                          'lost':int(((l==1)&(r==0)).sum()),'net_change':int(diff.sum()),
                          'delta_pp':100*float(diff.mean()),'ci95_low_pp':ci[0],'ci95_high_pp':ci[1]})
    did=[]
    for cfg in (0,1,2):
        for condition in CONDITIONS:
            for metric in METRICS:
                old_aug,new_aug=transitions[cfg,'augmented',condition,metric]
                old_ref,new_ref=transitions[cfg,'reference',condition,metric]
                interaction=(new_aug.astype(int)-old_aug.astype(int))-(new_ref.astype(int)-old_ref.astype(int))
                for subset in ('all','changed','unchanged'):
                    idx=np.array([True if subset=='all' else (changed[mid]==(subset=='changed'))
                                  for mid in ids_orig],dtype=bool)
                    vals=interaction[idx]
                    ci=bootstrap_ci(vals,f'DID/{cfg}/{condition}/{metric}/{subset}',a.bootstrap)
                    did.append({'cfg':cfg,'condition':condition,'metric':metric,'subset':subset,
                      'n':len(vals),'interaction_pp':100*float(vals.mean()),
                      'ci95_low_pp':ci[0],'ci95_high_pp':ci[1]})
    save_csv(out/'c2_rebin_paired_accuracy.csv', summary)
    save_csv(out/'c2_rebin_augmentation_interaction.csv',did)
    save_csv(out/'c2_rebin_per_molecule.csv',per_molecule)
    (out/'README.txt').write_text('C2 molecule-paired rebinning analysis; seed 42; 10 candidates; 50 steps; 213 SpecTeach molecules.\n'
     'CIs: unadjusted two-sided 95% percentile bootstrap over matched molecules, '
     f'{a.bootstrap} draws per contrast. Exploratory and not multiple-comparison corrected.\n')
    print('\nEXPERIMENTAL | ALL 213 | old -> rebinned; gains/losses and paired 95% CI')
    for r in summary:
        if r['subset']!='all' or r['condition']!='experimental':
            continue
        print(f"CFG{r['cfg']} {r['model']:9} {r['metric']:8} "
              f"{r['original_correct']:3}->{r['rebinned_correct']:3} "
              f"gained={r['gained']:2} lost={r['lost']:2} "
              f"delta={r['delta_pp']:+6.2f}pp CI=[{r['ci95_low_pp']:+6.2f},{r['ci95_high_pp']:+6.2f}]")
    print('\nEXPERIMENTAL | AUGMENTATION INTERACTION, paired 95% CI')
    for r in did:
        if r['subset']=='all' and r['condition']=='experimental':
            print(f"CFG{r['cfg']} {r['metric']:8} interaction={r['interaction_pp']:+6.2f}pp "
                  f"CI=[{r['ci95_low_pp']:+6.2f},{r['ci95_high_pp']:+6.2f}]")
    print('\nOUTPUT:',out)

if __name__=='__main__':
    main()
