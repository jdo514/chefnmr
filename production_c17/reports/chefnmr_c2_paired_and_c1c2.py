#!/usr/bin/env python3
"""Reproduce C1/C2 ChefNMR matched-molecule comparisons without GPU inference.

On indium, from ~/spec2mol-chefnmr:
  ./venv/bin/python reports/chefnmr_c2_paired_and_c1c2.py \
      --root . --out reports/experimental_c1_c2_stats_20261110

To create the supplied aggregate figure without indium's prediction files:
  python chefnmr_c2_paired_and_c1c2.py --figure-only --out /tmp/figures

Reads original candidates.csv per job (one row per molecular candidate), not
inferred or fabricated per-molecule measurements. Verifies reported C1 and C2
aggregate Top-1 and Oracle-10 counts before calculating paired intervals/tests.
The second C2 run is audited separately, never pooled with the primary run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import defaultdict
from typing import Any

import numpy as np

ROOT_C1 = 'aug723_ref728_experimental_full_v1'
ROOT_C2 = 'aug1406_ref1423_experimental_full_v1'
ROOT_DUP = 'aug1406_ref1423_step1417756_experimental_full_v1'
N = {'bmrb100': 79, 'specteach': 213}
LABEL = {'bmrb100': 'BMRB100 (experimental)', 'specteach': 'SpecTeach (synthetic)'}
# These audited aggregate values come from C1 figure_data.csv and the C2
# paired_metric_differences.csv supplied in the conversation. Each tuple is
# (Top-1 exact count, Oracle Top-10 exact count); order is augmented/reference.
EXPECTED = {
    'C1': {
        ('bmrb100', 0, 'augmented'): (24, 45),
        ('bmrb100', 0, 'reference'): (15, 31),
        ('bmrb100', 2, 'augmented'): (29, 43),
        ('bmrb100', 2, 'reference'): (15, 27),
        ('specteach', 0, 'augmented'): (135, 185),
        ('specteach', 0, 'reference'): (102, 153),
        ('specteach', 2, 'augmented'): (147, 182),
        ('specteach', 2, 'reference'): (115, 146),
    },
    'C2': {
        ('bmrb100', 0, 'augmented'): (27, 46),
        ('bmrb100', 0, 'reference'): (18, 33),
        ('bmrb100', 2, 'augmented'): (29, 41),
        ('bmrb100', 2, 'reference'): (18, 29),
        ('specteach', 0, 'augmented'): (143, 184),
        ('specteach', 0, 'reference'): (103, 151),
        ('specteach', 2, 'augmented'): (151, 178),
        ('specteach', 2, 'reference'): (121, 154),
    },
}
METRIC_KEYS = ['top1', 'oracle10']
METRIC_DISPLAY = {'top1': 'Top-1 exact', 'oracle10': 'Oracle Top-10'}
EXPECTED_PARAMS = {
    'atom_orders': 'shuffled', 'candidates': 10,
    'guidance': [0.0, 2.0], 'max_parallel': 1,
    'modes': ['experimental', 'zero'], 'retries': 2, 'seed': 42, 'steps': 50,
}
EXPECTED_CKPTS = {
    'C1': {'augmented': (723, 741888), 'reference': (728, 725089)},
    'C2': {'augmented': (1406, 1422156), 'reference': (1423, 1417756)},
}


def make_figure(out: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in ('bmrb100', 'specteach'):
        for cfg in (0, 2):
            for metric in METRIC_KEYS:
                j = METRIC_KEYS.index(metric)
                c1 = (EXPECTED['C1'][dataset, cfg, 'augmented'][j] -
                      EXPECTED['C1'][dataset, cfg, 'reference'][j]) * 100 / N[dataset]
                c2 = (EXPECTED['C2'][dataset, cfg, 'augmented'][j] -
                      EXPECTED['C2'][dataset, cfg, 'reference'][j]) * 100 / N[dataset]
                rows.append((f'{dataset.upper() if dataset == "bmrb100" else "SpecTeach"}  ·  CFG {cfg}  ·  {METRIC_DISPLAY[metric]}', c1, c2))
    fig, ax = plt.subplots(figsize=(11.3, 6.4), constrained_layout=False)
    y = np.arange(len(rows))[::-1]
    for yi, (_, v1, v2) in zip(y, rows):
        ax.plot([v1, v2], [yi, yi], color='0.72', linewidth=1.7, zorder=1)
    ax.scatter([r[1] for r in rows], y, s=70, marker='o', label='C1 (≈0.73M optimizer steps)', zorder=3)
    ax.scatter([r[2] for r in rows], y, s=70, marker='D', label='C2 (≈1.42M optimizer steps)', zorder=4)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=10.0)
    ax.set_xlabel('Improvement with augmentation (percentage points)', fontsize=11, labelpad=12)
    ax.set_title('Augmentation benefit persists at the second training checkpoint',
                 fontsize=13.3, loc='left', pad=19, weight='bold')
    ax.text(0, 1.012, 'Augmented − reference-only accuracy; supplied NMR-spectrum condition',
            transform=ax.transAxes, fontsize=10.0, va='bottom')
    ax.axvline(0, color='0.50', linewidth=1.0)
    ax.axhline(3.5, color='0.78', linewidth=1.0)
    ax.set_xlim(0, 25.0)
    ax.set_ylim(-0.7, len(rows)-0.3)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
    ax.grid(axis='x', linewidth=0.6, alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9.4)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=8)
    for yi, (_, v1, v2) in zip(y, rows):
        ax.annotate(f'{v2:.1f}', (v2, yi), xytext=(7, -11), textcoords='offset points', fontsize=8.3)
    fig.subplots_adjust(left=0.35, right=0.97, bottom=0.24, top=0.87)
    fig.text(0.35, 0.105,
             'C1: augmented epoch 723 vs reference epoch 728.  C2: augmented epoch 1406 vs reference epoch 1423.',
             fontsize=8.3)
    fig.text(0.35, 0.080,
             'BMRB100: measured experimental NMR (n=79).  SpecTeach: synthetic NMR (n=213).  CFG: guidance scale.',
             fontsize=8.3)
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(out / f'Fig_C1_C2_augmentation_advantage.{ext}', dpi=220, facecolor='white')
    plt.close(fig)


def make_ci_figure(out: Path, paired: list[dict]) -> None:
    """Additional plot with true paired-molecule 95% intervals, not aggregates."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    by_key = {(r['checkpoint'], r['dataset'],r['cfg'],r['metric']): r for r in paired}
    rows = [(ds, cfg, metric) for ds in ('bmrb100','specteach')
            for cfg in (0,2) for metric in METRIC_KEYS]
    fig, ax = plt.subplots(figsize=(11.3,6.6))
    y = np.arange(len(rows))[::-1]
    for checkpoint, marker, dy, cnum in (('C1','o',0.15,0),('C2','D',-0.15,1)):
        xs, ys, lo, hi = [],[],[],[]
        for yi,(ds,cfg,metric) in zip(y,rows):
            p = by_key[checkpoint,ds,cfg,metric]
            x = float(p['delta_pp'])
            xs.append(x); ys.append(yi+dy)
            lo.append(max(0,x-float(p['ci95_low_pp'])))
            hi.append(max(0,float(p['ci95_high_pp'])-x))
        ax.errorbar(xs,ys,xerr=[lo,hi],fmt=marker,markersize=5.9,
                    elinewidth=1.45,capsize=3.2,linestyle='none',
                    label=f'{checkpoint} (paired 95% CI)',zorder=2+cnum)
    ax.set_yticks(y,[f'{"BMRB100" if ds=="bmrb100" else "SpecTeach"}  ·  CFG {cfg}  ·  {METRIC_DISPLAY[metric]}'
                    for ds,cfg,metric in rows],fontsize=9.7)
    ax.axvline(0,color='0.45',linewidth=1.0)
    ax.axhline(3.5,color='0.78',linewidth=1.0)
    ax.set_xlabel('Augmentation advantage (percentage points; paired 95% CI)',fontsize=10.9,labelpad=12)
    ax.set_title('C1–C2 augmentation effects with molecule-paired uncertainty',fontsize=12.7,
                 loc='left',weight='bold',pad=20)
    ax.text(0,1.012,'Augmented − reference-only, correct supplied-spectrum conditioning',
            transform=ax.transAxes,fontsize=9.9,va='bottom')
    ax.set_xlim(-7,37)
    ax.set_ylim(-0.72,len(rows)-0.3)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
    ax.grid(axis='x',alpha=0.22,linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right',bbox_to_anchor=(1.0,1.0),frameon=False,fontsize=9)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=8)
    fig.subplots_adjust(left=0.35,right=0.97,bottom=0.23,top=0.87)
    fig.text(0.35,0.092,'Error bars: 20,000 molecule-level bootstrap resamples (or value in provenance.json).',fontsize=8.2)
    fig.text(0.35,0.067,'BMRB100: experimental, n=79.  SpecTeach: synthetic, n=213.  Single training trajectory per model.',fontsize=8.2)
    for ext in ('pdf','png','svg'):
        fig.savefig(out/f'Fig_C1_C2_augmentation_advantage_paired95CI.{ext}',
                    dpi=220,facecolor='white')
    plt.close(fig)


def rows_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f'Cannot find: {path}')
    with path.open(newline='') as f:
        rdr = csv.DictReader(f)
        if not rdr.fieldnames:
            raise ValueError(f'No CSV header: {path}')
        return list(rdr)


def valid_bool(v: Any, description: str) -> int:
    if str(v).strip() not in ('0', '1', '0.0', '1.0', 'False', 'True'):
        raise ValueError(f'Non-binary value {description}: {v!r}')
    return int(float(v)) if str(v).strip() not in ('False', 'True') else int(v == 'True')


def check_manifest(root: Path, run: str, phase: str) -> dict:
    config = json.loads((root / run / 'run_manifest.json').read_text())
    p = config['parameters']
    for k, v in EXPECTED_PARAMS.items():
        if p.get(k) != v:
            raise ValueError(f'{run}: parameter differs from C1: {k}={p.get(k)} (expected {v})')
    for ds, n in N.items():
        if int(config['datasets'][ds]['n_molecules']) != n:
            raise ValueError(f'{run}: {ds} count differs from {n}')
    for model, (epoch, step) in EXPECTED_CKPTS[phase].items():
        actual = config['checkpoints'][model]
        if int(actual['epoch']) != epoch or int(actual['global_step']) != step:
            raise ValueError(f'{run}: checkpoint mismatch for {model}')
    return config


def read_candidates(root: Path, run: str, dataset: str, cfg: int, model: str) -> dict:
    path = root / run / 'results' / f'{dataset}_{model}_cfg{cfg}' / 'candidates.csv'
    rows = rows_csv(path)
    need = {'molecule_id', 'condition', 'candidate', 'exact_graph_match',
            'tanimoto', 'valid_full', 'target_canonical', 'guidance',
            'steps', 'model', 'dataset', 'atom_order'}
    if not rows or not need <= set(rows[0]):
        raise ValueError(f'{path}: missing required columns: {need-set(rows[0]) if rows else need}')
    expected = N[dataset] * 2 * 10
    if len(rows) != expected:
        raise ValueError(f'{path}: {len(rows)} candidates; expected {expected}')
    per = defaultdict(list)
    for r in rows:
        if r['condition'] not in ('experimental', 'zero'):
            raise ValueError(f'{path}: invalid condition {r["condition"]}')
        if r['dataset'] != dataset or int(r['steps']) != 50 or float(r['guidance']) != cfg or r['atom_order'] != 'shuffled':
            raise ValueError(f'{path}: candidate settings/dataset differ: {r}')
        if not r['model'].startswith(model + '_epoch'):
            raise ValueError(f'{path}: unexpected checkpoint label {r["model"]}')
        idx = int(r['candidate'])
        if not 1 <= idx <= 10:
            raise ValueError(f'{path}: unexpected candidate number {idx}')
        match = valid_bool(r['exact_graph_match'], 'exact_graph_match')
        validity = valid_bool(r['valid_full'], 'valid_full')
        try:
            tanimoto = float(r['tanimoto'])
        except (ValueError, TypeError):
            tanimoto = float('nan')
        if not math.isfinite(tanimoto):
            tanimoto = 0.0  # Invalid predictions may lack a Tanimoto score.
        if not 0 <= tanimoto <= 1:
            raise ValueError(f'{path}: Tanimoto outside [0,1]')
        per[(r['condition'], r['molecule_id'])].append(
            (idx, match, validity, tanimoto, r['target_canonical'], r.get('predicted_smiles', ''))
        )
    out = {}
    all_ids = {}
    for mode in ('experimental', 'zero'):
        d = {}
        for (m, molecule_id), items in per.items():
            if m != mode:
                continue
            items.sort()
            if [x[0] for x in items] != list(range(1,11)):
                raise ValueError(f'{path}: missing or duplicate candidate index for {mode}/{molecule_id}')
            targets = {x[4] for x in items}
            if len(targets) != 1 or not next(iter(targets)):
                raise ValueError(f'{path}: inconsistent/missing target for {mode}/{molecule_id}')
            d[molecule_id] = {
                'target': items[0][4],
                'top1': items[0][1],
                'oracle5': max(x[1] for x in items[:5]),
                'oracle10': max(x[1] for x in items),
                'first_tanimoto': items[0][3],
                'best_tanimoto': max(x[3] for x in items),
                'valid_fraction': sum(x[2] for x in items)/10,
                'candidate_predictions': tuple(x[5] for x in items),
            }
        if len(d) != N[dataset]:
            raise ValueError(f'{path}: {mode} has {len(d)} molecules (expected {N[dataset]})')
        out[mode] = d
        all_ids[mode] = set(d)
    if all_ids['experimental'] != all_ids['zero']:
        raise ValueError(f'{path}: experimental/zero molecule IDs mismatch')
    # Cross-check generated per_molecule.csv's molecule coverage when available.
    per_path = path.with_name('per_molecule.csv')
    if per_path.is_file():
        per_rows = rows_csv(per_path)
        if len(per_rows) != N[dataset] * 2 or {
                (r.get('condition'), r.get('molecule_id')) for r in per_rows
            } != set(per):
            raise ValueError(f'{per_path}: per-molecule IDs/conditions differ from candidates.csv')
    return out


def common_vectors(a: dict, b: dict, metric: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if set(a) != set(b):
        raise ValueError(f'Molecule IDs not identical: {len(a)} versus {len(b)}')
    ids = sorted(a)
    for k in ids:
        if a[k]['target'] != b[k]['target']:
            raise ValueError(f'Target structure mismatch for molecule {k}')
    return (np.array([a[k][metric] for k in ids], dtype=np.float64),
            np.array([b[k][metric] for k in ids], dtype=np.float64), ids)


def p_mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    aa, bb = a.astype(int), b.astype(int)
    augment_only = int(np.sum((aa == 1) & (bb == 0)))
    reference_only = int(np.sum((aa == 0) & (bb == 1)))
    discordant = augment_only + reference_only
    if discordant == 0:
        return augment_only, reference_only, 1.0
    lower = min(augment_only, reference_only)
    p = 2 * sum(math.comb(discordant, k) for k in range(lower+1)) / 2**discordant
    return augment_only, reference_only, min(1.0, p)


def bootstrap_diff(diff: np.ndarray, iterations: int, seed_key: str) -> tuple[float, float]:
    rng_seed = int.from_bytes(hashlib.sha256(seed_key.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(rng_seed)
    n = len(diff)
    # Chunked to work on modest-RAM login nodes.
    boot = np.empty(iterations, dtype=np.float64)
    offset = 0
    while offset < iterations:
        k = min(iterations-offset, 1000)
        inds = rng.integers(0, n, size=(k, n))
        boot[offset:offset+k] = diff[inds].mean(axis=1) * 100
        offset += k
    return tuple(float(x) for x in np.percentile(boot, [2.5,97.5]))


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i:pvals[i])
    adj = [None]*m
    last = 0.0
    for rank, idx in enumerate(order):
        last = max(last, min(1.0, (m-rank)*pvals[idx]))
        adj[idx] = last
    return adj


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compute(root: Path, out: Path, iterations: int) -> None:
    logs = root / 'logs/experimental_comparisons'
    check_manifest(logs, ROOT_C1, 'C1')
    check_manifest(logs, ROOT_C2, 'C2')
    secondary = logs / ROOT_DUP
    if secondary.is_dir():
        check_manifest(logs, ROOT_DUP, 'C2')
    data = {}
    for phase, run in [('C1', ROOT_C1), ('C2', ROOT_C2)]:
        for dataset in N:
            for cfg in (0,2):
                for model in ('augmented','reference'):
                    data[phase, dataset, cfg, model] = read_candidates(logs, run, dataset, cfg, model)
                    v = data[phase, dataset, cfg, model]['experimental']
                    top1 = sum(x['top1'] for x in v.values())
                    oracle10 = sum(x['oracle10'] for x in v.values())
                    counts = (top1, oracle10)
                    expected = EXPECTED[phase][dataset, cfg, model]
                    if counts != expected:
                        raise ValueError(f'{phase}/{dataset}/CFG{cfg}/{model}: counts {counts} != verified aggregate {expected}')
                    print(f'VERIFIED {phase} {dataset} CFG{cfg} {model}: Top1={top1}, Oracle10={oracle10}', flush=True)
    print('PASS: 16 candidate files, matched molecule IDs, C1/C2 aggregate parity', flush=True)

    paired = []
    interaction = []
    trajectory = []
    for phase in ('C1', 'C2'):
        for dataset in N:
            for cfg in (0,2):
                aug = data[phase,dataset,cfg,'augmented']
                ref = data[phase,dataset,cfg,'reference']
                for metric in METRIC_KEYS:
                    a, r, ids = common_vectors(aug['experimental'], ref['experimental'], metric)
                    z_a, z_r, zero_ids = common_vectors(aug['zero'], ref['zero'], metric)
                    if ids != zero_ids:
                        raise ValueError('Condition/ID mismatch')
                    d = a-r
                    low, high = bootstrap_diff(d, iterations, f'{phase}/{dataset}/{cfg}/{metric}/paired')
                    only_a, only_r, p = p_mcnemar(a,r)
                    paired.append({
                        'checkpoint': phase, 'dataset': dataset, 'spectra_origin':
                        'experimental' if dataset == 'bmrb100' else 'synthetic',
                        'n_molecules': len(ids), 'cfg': cfg, 'metric':metric,
                        'augmented_count': int(a.sum()), 'reference_count': int(r.sum()),
                        'augmented_accuracy': float(a.mean()), 'reference_accuracy': float(r.mean()),
                        'delta_pp': float(d.mean()*100), 'ci95_low_pp':low,'ci95_high_pp':high,
                        'augmented_only': only_a, 'reference_only': only_r,
                        'mcnemar_exact_p':p, 'holm_adjusted_mcnemar_p':None,
                    })
                    ddi = (a-z_a)-(r-z_r)
                    lo_i, hi_i = bootstrap_diff(ddi, iterations, f'{phase}/{dataset}/{cfg}/{metric}/interaction')
                    interaction.append({
                        'checkpoint':phase,'dataset':dataset,'n_molecules':len(ids),
                        'cfg':cfg,'metric':metric,
                        'experimental_delta_pp': float(d.mean()*100),
                        'zero_delta_pp':float((z_a-z_r).mean()*100),
                        'conditioning_interaction_pp':float(ddi.mean()*100),
                        'ci95_low_pp':lo_i,'ci95_high_pp':hi_i,
                    })
        rows_idx = [i for i,row in enumerate(paired) if row['checkpoint'] == phase]
        adjusted = holm([paired[i]['mcnemar_exact_p'] for i in rows_idx])
        for i,pval in zip(rows_idx, adjusted):
            paired[i]['holm_adjusted_mcnemar_p'] = pval

    for dataset in N:
        for cfg in (0,2):
            for model in ('augmented','reference'):
                for metric in METRIC_KEYS:
                    c2, c1, ids = common_vectors(data['C2',dataset,cfg,model]['experimental'],
                                                  data['C1',dataset,cfg,model]['experimental'], metric)
                    lo, hi = bootstrap_diff(c2-c1, iterations, f'progress/{dataset}/{cfg}/{model}/{metric}')
                    gained, lost, p = p_mcnemar(c2,c1)
                    trajectory.append({'dataset':dataset,'n_molecules':len(ids),'cfg':cfg,
                                       'model':model,'metric':metric,'c1_accuracy':float(c1.mean()),
                                       'c2_accuracy':float(c2.mean()),'c2_minus_c1_pp':float((c2-c1).mean()*100),
                                       'ci95_low_pp':lo,'ci95_high_pp':hi,
                                       'c2_only':gained,'c1_only':lost,
                                       'exploratory_mcnemar_p_unadjusted':p})
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out/'paired_c1_and_c2.csv',paired)
    save_csv(out/'paired_c2_primary.csv',[r for r in paired if r['checkpoint']=='C2'])
    save_csv(out/'conditioning_interactions_c1_c2.csv',interaction)
    save_csv(out/'within_model_c1_to_c2.csv',trajectory)
    reproducibility = []
    if secondary.is_dir():
        for dataset in N:
            for cfg in (0,2):
                for model in ('augmented','reference'):
                    d1 = data['C2',dataset,cfg,model]
                    d2 = read_candidates(logs,ROOT_DUP,dataset,cfg,model)
                    for mode in ('experimental','zero'):
                        p1,p2 = d1[mode],d2[mode]
                        if set(p1)!=set(p2) or any(p1[m]['target']!=p2[m]['target'] for m in p1):
                            raise ValueError(f'Secondary C2 has incompatible target identities: {dataset}, cfg {cfg}, {model}')
                        differences = sum(p1[m]['candidate_predictions'] != p2[m]['candidate_predictions'] for m in p1)
                        n_top1 = sum(p1[m]['top1']!=p2[m]['top1'] for m in p1)
                        n_oracle = sum(p1[m]['oracle10']!=p2[m]['oracle10'] for m in p1)
                        reproducibility.append({'dataset':dataset,'cfg':cfg,'model':model,
                                                'condition':mode,'n_molecules':N[dataset],
                                                'molecules_with_any_prediction_difference':differences,
                                                'molecules_with_top1_difference':n_top1,
                                                'molecules_with_oracle10_difference':n_oracle,
                                                'primary_top1':sum(x['top1'] for x in p1.values()),
                                                'secondary_top1':sum(x['top1'] for x in p2.values()),
                                                'primary_oracle10':sum(x['oracle10'] for x in p1.values()),
                                                'secondary_oracle10':sum(x['oracle10'] for x in p2.values())})
        save_csv(out/'c2_duplicate_run_agreement.csv', reproducibility)
        print('C2 SECONDARY RUN AUDITED: see c2_duplicate_run_agreement.csv',flush=True)
    else:
        print('NOTE: no secondary C2 run found; skip duplicate output audit',flush=True)
    make_figure(out)
    make_ci_figure(out, paired)

    lines = [
        '# ChefNMR: C1 and C2 paired, molecule-level benchmark', '',
        'Source: original `candidates.csv` files; **no GPU inference rerun**.',
        'C1: augmented epoch 723 / 741,888 steps; reference epoch 728 / 725,089.',
        'C2: augmented epoch 1406 / 1,422,156 steps; reference epoch 1423 / 1,417,756.',
        'BMRB100 = measured experimental NMR (n=79); SpecTeach = synthetic NMR (n=213).',
        'The evaluator names the supplied-spectrum mode `experimental` for both datasets.',
        f'Uncertainty: {iterations:,} molecule-paired bootstrap resamples, percentile 95% CI.',
        'Two-sided exact McNemar tests, Holm correction **separately within C1 and C2**',
        '(8 primary contrasts per checkpoint = 2 datasets × 2 CFG × 2 recovery metrics).',
        'Within-model C1→C2 tests are exploratory and not corrected for multiplicity.',
        'This comparison contains one model trajectory per training condition; C1/C2 are not independent repeats.',
        '', '## C2 supplied-spectrum paired effects', '',
        '| Dataset | CFG | Metric | Augmented | Reference | Δ (pp) | Paired 95% CI (pp) | Only aug / only ref | Holm p |',
        '|---|---:|---|---:|---:|---:|---|---:|---:|',
    ]
    for p in paired:
        if p['checkpoint'] != 'C2': continue
        lines.append(f"| {p['dataset']} | {p['cfg']} | {METRIC_DISPLAY[p['metric']]} | "
                     f"{100*p['augmented_accuracy']:.1f}% | {100*p['reference_accuracy']:.1f}% | "
                     f"{p['delta_pp']:+.1f} | [{p['ci95_low_pp']:.1f}, {p['ci95_high_pp']:.1f}] | "
                     f"{p['augmented_only']} / {p['reference_only']} | {p['holm_adjusted_mcnemar_p']:.4g} |")
    lines += ['', '## Checkpoint progression and control', '',
              'See `within_model_c1_to_c2.csv` for paired longitudinal changes and ',
              '`conditioning_interactions_c1_c2.csv` for supplied-minus-zero interactions.',
              '', '## Duplicate-run audit', '',
              ('The independent C2 execution was audited, not pooled. See '
               '`c2_duplicate_run_agreement.csv` for whether the actual structures matched.'
               if reproducibility else 'No duplicate C2 prediction output available.'),
              '', '## Important limitations', '',
              '- Exact-molecule-disjoint, not scaffold-disjoint validation.',
              '- BMRB100 informed augmentation-error calibration; not wholly untouched.',
              '- C1/C2 share training trajectories, not independently retrained models.',
              '- Confidence intervals quantify molecule-sampling variability, not training-seed uncertainty.',
              '- Oracle Top-10 uses target knowledge and is not an independent ranking.',
              '- If duplicated runs disagree, inspect CUDA reproducibility and derived per-molecule seeds.',
              '', 'Outputs use **primary C2** (`aug1406_ref1423_experimental_full_v1`) only.',
    ]
    (out/'analysis_report.md').write_text('\n'.join(lines)+'\n')
    (out/'provenance.json').write_text(json.dumps({
        'primary_c1_run':ROOT_C1,'primary_c2_run':ROOT_C2,'audited_secondary_c2_run':
        ROOT_DUP if reproducibility else None,'n_bootstrap':iterations,
        'targets':N,'checkpoints':EXPECTED_CKPTS,
        'primary_contrasts_per_checkpoint':8,'stats_seed':'stable_SHA256_per_comparison',
    },indent=2)+'\n')
    print('STATISTICS COMPLETE:', out.resolve(), flush=True)
    for p in paired:
        if p['checkpoint']=='C2':
            print(f"C2 {p['dataset']:9} CFG {p['cfg']} {p['metric']:8} Δ={p['delta_pp']:+.1f} pp "
                  f"95%CI=[{p['ci95_low_pp']:+.1f},{p['ci95_high_pp']:+.1f}] "
                  f"Holm p={p['holm_adjusted_mcnemar_p']:.4g}",flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--out',type=Path,default=Path('reports/experimental_c1_c2_stats_20261110'))
    parser.add_argument('--bootstrap',type=int,default=20000)
    parser.add_argument('--figure-only',action='store_true')
    args = parser.parse_args()
    if args.bootstrap <= 0: parser.error('--bootstrap must be positive')
    if args.figure_only:
        make_figure(args.out)
        print('AGGREGATE FIGURE CREATED:', args.out.resolve())
        return
    compute(args.root.resolve(),args.out.resolve(),args.bootstrap)


if __name__=='__main__':
    main()
