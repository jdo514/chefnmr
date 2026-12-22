#!/usr/bin/env python3
"""Build the matched ChefNMR FINAL, PUBLICATION and DIVERSITY report sets.

Run on Indium from the ChefNMR repository, using the existing venv:
    ./venv/bin/python reports/analyze_chefnmr_checkpoints.py --root .

Add --require-stage C8 to insist on a completed C8 evaluation, or
--max-stage 7 to freeze C1–C7. Use --check-only to validate the inputs.
Dependencies: NumPy, pandas, SciPy, Matplotlib and RDKit.
The script reads existing evaluation outputs and writes a new report directory.
It does not open weights, run GPU inference or launch jobs.

Sources consolidated: make_chefnmr_c1_cn_figures_v3.py,
plot_chefnmr_publication_style.py and analyze_chefnmr_candidate_diversity.py.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from datetime import datetime, timezone
from pathlib import Path

# Avoid oversubscribing constrained compute/login-node environments.
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
# NumExpr can reject an inherited setting higher than its configured maximum.
if os.environ.get('NUMEXPR_NUM_THREADS', '').isdigit():
    limit = os.environ.get('NUMEXPR_MAX_THREADS', '64')
    if limit.isdigit():
        os.environ['NUMEXPR_NUM_THREADS'] = str(min(int(limit), int(os.environ['NUMEXPR_NUM_THREADS'])))

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, MaxNLocator
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

FORMATS = ('pdf', 'svg', 'png')

DATASETS = ('bmrb100', 'specteach')
CFG = (0, 1, 2)
ARMS = ('augmented', 'reference')
MODES = ('experimental', 'zero')
METRICS = ('top1', 'oracle10', 'oracle5', 'first_tanimoto', 'best_tanimoto', 'valid_fraction')
PRIMARY = ('top1', 'oracle10')
EXPECTED_N = {'bmrb100': 79, 'specteach': 213}
CANDIDATES = 10
STEPS = 50
LEGACY = {
    ('C1', 'specteach'): 'c1_specteach_c13_rebinned_20261111',
    ('C2', 'specteach'): 'c2_specteach_c13_rebinned_20261111',
    ('C1', 'bmrb100'): 'aug723_ref728_experimental_full_v1',
    ('C2', 'bmrb100'): 'aug1406_ref1423_experimental_full_v1',
    ('C3', 'specteach'): 'paired_c3_aug1984_ref2006_c13harmonized_cfg012_v2',
    ('C3', 'bmrb100'): 'aug1984_ref2006_step1998743_experimental_full_v1',
}
LEGACY_CFG1 = {
    ('C1', 'bmrb100'): 'aug723_ref728_cfg1_added_20261110',
    ('C2', 'bmrb100'): 'aug1406_ref1423_cfg1_added_20261110',
    ('C3', 'bmrb100'): 'c3_bmrb100_cfg1_completion_20261112',
}
# Pin the exact run and checkpoint identities for the published C1–C6 baseline.
LEGACY_CHECKPOINTS = {
    'C1': {'augmented': (723, 741888), 'reference': (728, 725089)},
    'C2': {'augmented': (1406, 1422156), 'reference': (1423, 1417756)},
    'C3': {'augmented': (1984, 1997844), 'reference': (2006, 1998743)},
    'C4': {'augmented': (2564, 2575524), 'reference': (2582, 2572001)},
    'C5': {'augmented': (3147, 3156192), 'reference': (3163, 3150616)},
    'C6': {'augmented': (3709, 3716716), 'reference': (3728, 3713291)},
}
RUN_RE = re.compile(r'^paired_c(\d+)_.*c13harmonized_cfg012_v\d+$')
STAGE_RE = re.compile(r'^C([1-9]\d*)$')
REQUIRED_COLUMNS = {'molecule_id', 'condition', 'candidate', 'exact_graph_match',
                    'valid_full', 'tanimoto', 'target_canonical', 'predicted_smiles',
                    'seed', 'dataset', 'guidance', 'steps', 'atom_order'}


def fail(message: str):
    raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


ARCHIVED_RUNS = {
    4: 'paired_c4_aug2564_ref2582_c13harmonized_cfg012_v2',
    5: 'paired_c5_aug3147_ref3163_c13harmonized_cfg012_v2',
    6: 'paired_c6_aug3709_ref3728_c13harmonized_cfg012_v2',
}


def read_json(path: Path) -> dict:
    with path.open(encoding='utf-8') as source:
        value = json.load(source)
    if not isinstance(value, dict):
        fail(f'Expected a JSON object in {path}')
    return value


def candidate_path(run, dataset, arm, cfg):
    return run / 'results' / f'{dataset}_{arm}_cfg{cfg}' / 'candidates.csv'


def later_run_issue(run: Path, stage: int) -> str | None:
    completion = run / 'comparison' / 'finished.json'
    if not completion.is_file():
        return 'completion marker is missing'
    finished = read_json(completion)
    if (finished.get('n_jobs'), finished.get('comparison_rows')) != (12, 72):
        return 'completion marker does not list 12 jobs and 72 metric contrasts'
    if not (run / 'comparison' / 'all_model_results.csv').is_file():
        return 'evaluator aggregate table is missing'
    if stage not in ARCHIVED_RUNS and not (run / 'run_manifest.json').is_file():
        return 'run manifest is missing'
    for dataset, arm, cfg in itertools.product(DATASETS, ARMS, CFG):
        p = candidate_path(run, dataset, arm, cfg)
        if not p.is_file() or not p.stat().st_size:
            return f'missing or empty {p.relative_to(run)}'
    return None


def discover(root: Path, max_stage: int | None, overrides: dict):
    logs = root / 'logs' / 'experimental_comparisons'
    candidates = defaultdict(list)
    for run in sorted(logs.iterdir()):
        match = RUN_RE.fullmatch(run.name)
        if run.is_dir() and match and int(match[1]) >= 7:
            candidates[int(match[1])].append(run)
    candidates.update({stage: [logs / name] for stage, name in ARCHIVED_RUNS.items()})
    candidates.update({stage: [run] for stage, run in overrides.items()})

    ceiling = max(candidates, default=3)
    if max_stage is not None:
        ceiling = min(max_stage, ceiling)
    stages, paths, omitted = [], {}, []
    for number in range(1, ceiling + 1):
        stage = f'C{number}'
        if number < 4:
            for dataset, cfg in itertools.product(DATASETS, CFG):
                name = (LEGACY_CFG1.get((stage, dataset)) if cfg == 1 else None) or LEGACY[(stage, dataset)]
                paths[(stage, dataset, cfg)] = logs / name
                for arm in ARMS:
                    p = candidate_path(logs / name, dataset, arm, cfg)
                    if not p.is_file():
                        fail(f'Missing pinned historical candidate export: {p}')
        else:
            matching = candidates.get(number, [])
            issues = [(run, later_run_issue(run, number)) for run in matching]
            ready = [run for run, issue in issues if issue is None]
            omitted.extend(f'{stage} {run.name}: {issue}' for run, issue in issues if issue)
            if len(ready) > 1:
                fail(f'{stage} has multiple completed runs. Select the intended run with --stage-run {stage}=PATH: {ready}')
            if not ready:
                if not matching:
                    omitted.append(f'{stage}: no matching evaluation directory was found')
                skipped = [f'C{i}' for i in sorted(candidates) if number < i <= ceiling]
                if skipped:
                    omitted.append(f'{", ".join(skipped)}: beyond the first incomplete checkpoint {stage}')
                break
            for dataset, cfg in itertools.product(DATASETS, CFG):
                paths[(stage, dataset, cfg)] = ready[0]
        stages.append(stage)
    if len(stages) < 2:
        fail('At least two complete matched evaluations are needed for training-stage DiD.')
    return stages, paths, omitted


def read_checkpoint_metadata(stages, paths, max_gap: int):
    records = {}
    for stage in stages:
        run = paths[(stage, DATASETS[0], 0)]
        manifest = run / 'run_manifest.json'
        # C1–C3 use split legacy evaluations. C4–C6 can be checked against
        # pinned identities and the independent aggregate if the archived
        # comparison lacks its run manifest.
        use_manifest = int(stage[1:]) >= 4 and manifest.is_file()
        info = read_json(manifest).get('checkpoints', {}) if use_manifest else {}
        checkpoints = {}
        for arm in ARMS:
            expected = LEGACY_CHECKPOINTS.get(stage, {}).get(arm)
            if use_manifest:
                record = info.get(arm, {})
                actual = (record.get('epoch'), record.get('global_step'))
                if any(type(value) is not int or value <= 0 for value in actual):
                    fail(f'{manifest}: {arm} needs a positive epoch and optimiser step')
                if expected and actual != expected:
                    fail(f'{manifest}: {arm} does not match the pinned {stage} checkpoint')
                checkpoints[arm] = {key: record.get(key) for key in ('epoch', 'global_step', 'path', 'size', 'sha256')}
                checkpoints[arm]['source'] = str(manifest)
            elif expected:
                checkpoints[arm] = dict(epoch=expected[0], global_step=expected[1], sha256=None,
                                        source='pinned historical identity and evaluator aggregate')
            else:
                fail(f'Missing checkpoint metadata: {manifest}')
            if records and checkpoints[arm]['global_step'] <= records[stages[len(records) - 1]][arm]['global_step']:
                fail(f'{stage}: {arm} global step does not advance from the previous checkpoint')
        gap = abs(checkpoints['augmented']['global_step'] - checkpoints['reference']['global_step'])
        if gap > max_gap:
            fail(f'{stage}: checkpoint step gap {gap:,} exceeds {max_gap:,}')
        records[stage] = checkpoints
    return records


def _check_numeric(series: pd.Series, what: str, min_v: float, max_v: float):
    arr = pd.to_numeric(series, errors='coerce').to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)) or not np.all((arr >= min_v) & (arr <= max_v)):
        fail(f'{what}: nonfinite or out-of-range values')
    return arr


def load_candidates(path: Path, stage: str, ds: str, cfg: int, arm: str,
                    allow_nonstandard_n: bool, seed_policy: str):
    # dtype=str preserves leading zeros in molecule IDs and prevents conversion
    # of missing/invalid strings into silently valid structural identifiers.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        fail(f'{path}: required columns missing: {sorted(missing)}')
    n = df['molecule_id'].nunique()
    if n != EXPECTED_N[ds] and not allow_nonstandard_n:
        fail(f'{stage} {ds} CFG{cfg} {arm}: {n} molecules; expected {EXPECTED_N[ds]}')
    if len(df) != n * CANDIDATES * len(MODES):
        fail(f'{path}: {len(df)} candidate rows; expected {n*CANDIDATES*len(MODES)}')
    if any(not x.strip() for x in df['molecule_id']):
        fail(f'{path}: empty molecule identifier')
    if set(df['condition']) != set(MODES):
        fail(f'{path}: expected conditions {MODES}, observed {set(df["condition"])}')
    if 'dataset' in df and set(df['dataset']) != {ds}:
        fail(f'{path}: dataset mismatch {df["dataset"].unique()}')
    if 'atom_order' in df and set(df['atom_order']) != {'shuffled'}:
        fail(f'{path}: atom_order changed from shuffled')
    if 'steps' in df and not np.all(_check_numeric(df['steps'], 'steps', STEPS, STEPS) == STEPS):
        fail(f'{path}: diffusion steps not {STEPS}')
    if 'guidance' in df and not np.allclose(_check_numeric(df['guidance'], 'guidance', cfg, cfg), cfg):
        fail(f'{path}: CFG mismatch')
    candidate_ids = _check_numeric(df['candidate'], 'candidate', 1, CANDIDATES)
    if not np.all(candidate_ids == np.round(candidate_ids)):
        fail(f'{path}: non-integer candidate identifier')
    df['candidate'] = candidate_ids.astype(int)
    if df.duplicated(['molecule_id', 'condition', 'candidate']).any():
        fail(f'{path}: duplicate candidate for same molecule and condition')
    exact = _check_numeric(df['exact_graph_match'], 'exact_graph_match', 0, 1)
    if not np.all((exact == 0) | (exact == 1)):
        fail(f'{path}: exact_graph_match not binary')
    valid = _check_numeric(df['valid_full'], 'valid_full', 0, 1)
    if not np.all((valid == 0) | (valid == 1)):
        fail(f'{path}: valid_full not binary')
    tan = _check_numeric(df['tanimoto'], 'tanimoto', 0, 1)
    df['exact_num'] = exact
    df['valid_num'] = valid
    df['tanimoto_num'] = tan
    target_by_id = {}
    seeds = {}
    outcomes = {}
    diversity_rows = []
    for mode, sub in df.groupby('condition', sort=False):
        ids = set(sub['molecule_id'])
        if len(ids) != n:
            fail(f'{path}: missing molecules in {mode}')
        for mid, g in sub.groupby('molecule_id', sort=False):
            g = g.sort_values('candidate')
            if tuple(g['candidate']) != tuple(range(1, CANDIDATES+1)):
                fail(f'{path}: molecule {mid} in mode {mode} missing candidate ranks 1--10')
            canon = set(g['target_canonical'])
            if len(canon) != 1 or not next(iter(canon)):
                fail(f'{path}: inconsistent/empty target identity for molecule {mid}')
            target = next(iter(canon))
            if mid in target_by_id and target_by_id[mid] != target:
                fail(f'{path}: target identity differs across conditions for {mid}')
            target_by_id[mid] = target
            sampling_seeds = set(g['seed'])
            if len(sampling_seeds) != 1 or '' in sampling_seeds:
                fail(f'{path}: inconsistent or empty seed within a candidate set for {mid}')
            seeds[(mode, mid)] = next(iter(sampling_seeds))
            m = g['exact_num'].to_numpy(dtype=float)
            t = g['tanimoto_num'].to_numpy(dtype=float)
            v = g['valid_num'].to_numpy(dtype=float)
            if np.any(m > v):
                fail(f'{path}: exact match flagged on an invalid candidate for {mid}')
            valid_smiles = g.loc[g['valid_num'].eq(1), 'predicted_smiles']
            try:
                diversity = candidate_set_diversity(valid_smiles, m)
            except ValueError as exc:
                fail(f'{path}: {mode} {mid}: {exc}')
            diversity_rows.append(dict(stage=stage, dataset=ds, cfg=cfg, model=arm,
                                       mode=mode, molecule_id=mid, **diversity))
            outcomes[(mode, mid)] = np.array(
                [m[0], max(m[:10]), max(m[:5]), t[0], max(t), v.mean()], dtype=np.float64
            )
    if seed_policy != 'off':
        diffs = [mid for mid in target_by_id if seeds.get(('experimental', mid)) != seeds.get(('zero', mid))]
        if diffs:
            msg = f'{path}: {len(diffs)} molecules have different/missing experimental-vs-zero seeds'
            if seed_policy == 'error':
                fail(msg)
            print('WARNING:', msg, file=sys.stderr)
    meta = {'sha256': sha256(path), 'bytes': path.stat().st_size,
            'rows': len(df), 'n_molecules': n, 'path': str(path),
            'stage': stage, 'dataset': ds, 'cfg': cfg, 'model': arm}
    return outcomes, target_by_id, seeds, meta, diversity_rows


def collect(stages, paths, allow_nonstandard_n, seed_policy):
    # Per-dataset: matrix (K,CFG,ARM,MODE,METRIC,N) and sorted molecule IDs.
    cubes, ids_by_ds, manifest = {}, {}, []
    identities = {}
    seed_reference = {}
    seed_mismatches = Counter()
    diversity_rows = []
    for ds in DATASETS:
        stage_outputs = {}
        for stage in stages:
            for cfg in CFG:
                for arm in ARMS:
                    p = paths[(stage, ds, cfg)] / 'results' / f'{ds}_{arm}_cfg{cfg}' / 'candidates.csv'
                    if not p.is_file():
                        fail(f'Missing candidate export: {p}')
                    outcomes, targets, seeds, meta, diversity = load_candidates(
                        p, stage, ds, cfg, arm, allow_nonstandard_n, seed_policy)
                    if ds in identities:
                        if identities[ds] != targets:
                            fail(f'{stage} {ds} CFG{cfg} {arm}: molecule set or canonical target changed')
                    else:
                        identities[ds] = targets
                    if seed_policy != 'off':
                        for key, value in seeds.items():
                            s_key = (stage, ds, cfg) + key
                            if s_key in seed_reference and seed_reference[s_key] != value:
                                msg = f'Seed mismatch across model arms {s_key}'
                                if seed_policy == 'error': fail(msg)
                                seed_mismatches[(stage, ds, cfg)] += 1
                            seed_reference.setdefault(s_key, value)
                    stage_outputs[(stage, cfg, arm)] = outcomes
                    manifest.append(meta)
                    diversity_rows.extend(diversity)
        ids = sorted(identities[ds])
        ids_by_ds[ds] = ids
        cube = np.empty((len(stages), len(CFG), len(ARMS), len(MODES), len(METRICS), len(ids)),
                        dtype=np.float64)
        for si, stage in enumerate(stages):
            for ci, cfg in enumerate(CFG):
                for ai, arm in enumerate(ARMS):
                    for mi, mode in enumerate(MODES):
                        vals = stage_outputs[(stage, cfg, arm)]
                        cube[si,ci,ai,mi] = np.stack([vals[(mode,k)] for k in ids],axis=1)
        cubes[ds] = cube
    for (stage, dataset, cfg), count in seed_mismatches.items():
        print(f'WARNING: {stage} {dataset} CFG {cfg}: {count} arm seed mismatches. '
              'Bootstrap remains paired by molecule.', file=sys.stderr)
    return cubes, ids_by_ds, manifest, pd.DataFrame(diversity_rows)


def verify_aggregates(stages, paths, cubes, checkpoints, atol=2e-6):
    """Verify against independent evaluator aggregates, per configuration.

    Historical C1--C3 CFG1 sometimes lives in a separate run directory;
    therefore never assume CFG0 and CFG1 share a comparison CSV.
    """
    cache = {}
    metric_alias = {'top1':'top1_exact','oracle10':'oracle_top10','oracle5':'oracle_top5',
                    'first_tanimoto':'first_tanimoto','best_tanimoto':'best_tanimoto',
                    'valid_fraction':'valid_fraction'}
    for ds in DATASETS:
        cube = cubes[ds]
        for i, stage in enumerate(stages):
            for ci, cfg in enumerate(CFG):
                run = paths[(stage, ds, cfg)]
                p = run / 'comparison' / 'all_model_results.csv'
                if not p.is_file():
                    fail(f'Missing independent evaluator aggregates: {p}')
                if p not in cache:
                    cache[p] = pd.read_csv(p)
                df = cache[p]
                cols = {'dataset','model','guidance','condition','n_molecules',
                        'top1_exact','oracle_top10','oracle_top5','first_tanimoto',
                        'epoch','optimizer_step','atom_order','seed',
                        'best_tanimoto','valid_fraction'}
                if not cols.issubset(df.columns):
                    fail(f'{p}: aggregate fields missing {sorted(cols-set(df.columns))}')
                for ai, arm in enumerate(ARMS):
                    for mi, mode in enumerate(MODES):
                        sel = df[(df['dataset']==ds)&(df['model']==arm)&
                                 (pd.to_numeric(df['guidance'])==cfg)&(df['condition']==mode)]
                        if len(sel)!=1:
                            fail(f'{p}: expected exactly one row for {stage} {ds} {arm} cfg{cfg} {mode}')
                        row=sel.iloc[0]
                        checkpoint = checkpoints[stage][arm]
                        if (int(row['epoch']), int(row['optimizer_step'])) != (
                            checkpoint['epoch'], checkpoint['global_step']
                        ):
                            fail(f'{p}: {stage} {arm} checkpoint metadata differs from the evaluator record')
                        if row['atom_order'] != 'shuffled' or int(row['seed']) != 42:
                            fail(f'{p}: comparison protocol differs from shuffled atom ordering and seed 42')
                        if int(row['n_molecules']) != cube.shape[-1]:
                            fail(f'{p}: n_molecules mismatch')
                        expected = cube[i,ci,ai,mi].mean(axis=-1)
                        for j,metric in enumerate(METRICS):
                            observed=float(row[metric_alias[metric]])
                            if not np.isclose(observed,expected[j],rtol=0,atol=atol):
                                fail(f'{p}: independent aggregate disagreement {stage} {ds} cfg{cfg} {arm} {mode} {metric}: {observed} vs {expected[j]}')


def ci(draws, alpha=.05):
    return [float(x) for x in np.quantile(np.asarray(draws),[alpha/2,1-alpha/2])]


def bootstrap_means(cube: np.ndarray, n_boot: int, seed: int, block=2000):
    # Common multinomial resampling weights across all arms/stages/conditions
    # and metrics preserve within-molecule covariance in every contrast.
    n=cube.shape[-1]
    matrix=np.moveaxis(cube,-1,0).reshape(n,-1)
    result=np.empty((n_boot, matrix.shape[-1]),dtype=np.float32)
    rng=np.random.default_rng(seed)
    p=np.full(n,1/n)
    for start in range(0,n_boot,block):
        stop=min(n_boot,start+block)
        counts=rng.multinomial(n,p,size=stop-start)
        result[start:stop]=((counts @ matrix)/n).astype(np.float32)
    return result.reshape((n_boot,)+cube.shape[:-1])


def _holm(values):
    # Holm step-down adjusted p-values; stable order of hypotheses.
    p=np.asarray(values,dtype=float)
    order=np.argsort(p,kind='stable')
    adjusted=np.empty(len(p),dtype=float)
    last=0.
    for rank,idx in enumerate(order):
        last=max(last, min(1., (len(p)-rank)*p[idx]))
        adjusted[idx]=last
    return adjusted


def statistics(stages, cubes, n_boot, seed):
    K=len(stages)
    primary_contrasts={(i,i+1) for i in range(K-1)} | {(0,K-1)}
    number_of_tests=len(primary_contrasts)*len(DATASETS)*len(CFG)*len(PRIMARY)
    absolute, effects, conds, dids, prog, discord=[] ,[],[],[],[],[]
    for di,ds in enumerate(DATASETS):
        cube=cubes[ds]
        n=cube.shape[-1]
        mean=cube.mean(axis=-1)
        boot=bootstrap_means(cube,n_boot,seed+di*1009)
        for si,stage in enumerate(stages):
            for ci,cfg in enumerate(CFG):
                for ai,arm in enumerate(ARMS):
                    for mi,mode in enumerate(MODES):
                        for ki,metric in enumerate(METRICS):
                            absolute.append(dict(stage=stage,dataset=ds,cfg=cfg,model=arm,mode=mode,
                                                 metric=metric,n=n,mean=mean[si,ci,ai,mi,ki],
                                                 value100=100*mean[si,ci,ai,mi,ki]))
                for ki,metric in enumerate(METRICS):
                    a,r=mean[si,ci,0,0,ki],mean[si,ci,1,0,ki]
                    diff=100*(boot[:,si,ci,0,0,ki]-boot[:,si,ci,1,0,ki])
                    lo,hi=ci_fn(diff)
                    d={'stage':stage,'dataset':ds,'cfg':cfg,'metric':metric,'n':n,
                       'augmented':a,'reference':r,'delta_pp':100*(a-r),
                       'ci95_low':lo,'ci95_high':hi,'bootstrap_resamples':n_boot,
                       'augmented_only':math.nan,'reference_only':math.nan,
                       'mcnemar_exact_p':math.nan,'holm_adjusted_p':math.nan}
                    if metric in ('top1','oracle5','oracle10'):
                        x=cube[si,ci,0,0,ki];y=cube[si,ci,1,0,ki]
                        n_a=int(np.sum((x==1)&(y==0)))
                        n_r=int(np.sum((x==0)&(y==1)))
                        d.update(augmented_only=n_a,reference_only=n_r,
                                 mcnemar_exact_p=float(binomtest(min(n_a,n_r),n_a+n_r,.5).pvalue)
                                 if n_a+n_r else 1.)
                        discord.append(dict(stage=stage,dataset=ds,cfg=cfg,metric=metric,
                                            augmented_only=n_a,reference_only=n_r,both_or_neither=n-n_a-n_r))
                    effects.append(d)
                    aspec=mean[si,ci,0,0,ki]-mean[si,ci,1,0,ki]
                    azero=mean[si,ci,0,1,ki]-mean[si,ci,1,1,ki]
                    sample=100*((boot[:,si,ci,0,0,ki]-boot[:,si,ci,1,0,ki])-
                                (boot[:,si,ci,0,1,ki]-boot[:,si,ci,1,1,ki]))
                    cl,ch=ci_fn(sample)
                    conds.append(dict(stage=stage,dataset=ds,cfg=cfg,metric=metric,n=n,
                                      aug_minus_ref_with_spectra_pp=100*aspec,
                                      aug_minus_ref_zero_pp=100*azero,
                                      conditioning_did_pp=100*(aspec-azero),
                                      ci95_low=cl,ci95_high=ch))
        for a,b in itertools.combinations(range(K),2):
            for ci,cfg in enumerate(CFG):
                for ki,metric in enumerate(METRICS):
                    adv0=mean[a,ci,0,0,ki]-mean[a,ci,1,0,ki]
                    adv1=mean[b,ci,0,0,ki]-mean[b,ci,1,0,ki]
                    diffs=100*((boot[:,b,ci,0,0,ki]-boot[:,b,ci,1,0,ki])-
                               (boot[:,a,ci,0,0,ki]-boot[:,a,ci,1,0,ki]))
                    l,h=ci_fn(diffs)
                    primary=(a,b) in primary_contrasts and metric in PRIMARY
                    if primary:
                        bl,bh=ci_fn(diffs,alpha=.05/number_of_tests)
                    else:
                        bl=bh=math.nan
                    dids.append(dict(**{'from':stages[a],'to':stages[b]},dataset=ds,cfg=cfg,
                                     metric=metric,n=n,advantage_before_pp=100*adv0,
                                     advantage_after_pp=100*adv1,did_pp=100*(adv1-adv0),
                                     ci95_low=l,ci95_high=h,bootstrap_resamples=n_boot,
                                     bonferroni_n_tests=number_of_tests if primary else math.nan,
                                     bonferroni_confidence_percent=100*(1-.05/number_of_tests) if primary else math.nan,
                                     bonferroni_low=bl,bonferroni_high=bh,
                                     primary=primary))
                    for ai,arm in enumerate(ARMS):
                        deltas=100*(boot[:,b,ci,ai,0,ki]-boot[:,a,ci,ai,0,ki])
                        ll,hh=ci_fn(deltas)
                        prog.append(dict(**{'from':stages[a],'to':stages[b]},dataset=ds,cfg=cfg,
                                         model=arm,metric=metric,n=n,
                                         change100=100*(mean[b,ci,ai,0,ki]-mean[a,ci,ai,0,ki]),
                                         ci95_low=ll,ci95_high=hh))
    eff=pd.DataFrame(effects)
    # Holm within each checkpoint, across datasets x guidance x two primary metrics.
    for stage in stages:
        mask=(eff['stage']==stage)&eff['metric'].isin(PRIMARY)
        eff.loc[mask,'holm_adjusted_p']=_holm(eff.loc[mask,'mcnemar_exact_p'].to_numpy())
    return {
        'absolute_metrics.csv':pd.DataFrame(absolute),
        'paired_effects.csv':eff,
        'conditioning_did.csv':pd.DataFrame(conds),
        'training_did.csv':pd.DataFrame(dids),
        'training_progression.csv':pd.DataFrame(prog),
        'molecule_discordances.csv':pd.DataFrame(discord),
    }, number_of_tests


def ci_fn(draws,alpha=.05):
    return ci(draws,alpha)


def regression_compare(output, baseline_dir:Path, stages, threshold=2e-6):
    """Fail closed on mismatched historical point estimates, never compare random bootstrap tails."""
    checked=[]
    specs={
        'absolute_metrics.csv': (['stage','dataset','cfg','model','mode','metric'],['mean','value100']),
        'paired_effects.csv': (['stage','dataset','cfg','metric'],['augmented','reference','delta_pp']),
        'training_did.csv': (['from','to','dataset','cfg','metric'],['advantage_before_pp','advantage_after_pp','did_pp']),
        'conditioning_did.csv': (['stage','dataset','cfg','metric'],['aug_minus_ref_with_spectra_pp','aug_minus_ref_zero_pp','conditioning_did_pp']),
        'training_progression.csv': (['from','to','dataset','cfg','model','metric'],['change100'])
    }
    for filename,(keys,values) in specs.items():
        path=baseline_dir/filename
        if not path.is_file():
            if filename == 'training_progression.csv':
                continue
            fail(f'Baseline missing {filename}: {path}')
        old=pd.read_csv(path)
        new=output[filename]
        if 'stage' in keys:
            old=old[old['stage'].isin(stages)]
        if 'from' in keys:
            old=old[old['from'].isin(stages)&old['to'].isin(stages)]
        merged=old.merge(new,on=keys,how='left',suffixes=('_old','_new'),indicator=True,validate='one_to_one')
        if not (merged['_merge']=='both').all():
            fail(f'{filename}: historical baseline row missing in new analysis')
        for metric in values:
            left=pd.to_numeric(merged[metric+'_old'],errors='coerce')
            right=pd.to_numeric(merged[metric+'_new'],errors='coerce')
            if not np.allclose(left,right,rtol=0,atol=threshold,equal_nan=True):
                bad=merged.loc[~np.isclose(left,right,rtol=0,atol=threshold,equal_nan=True)]
                fail(f'{filename}: historical point-estimate regression mismatch for {metric}:\n{bad.head(3).to_string(index=False)}')
        checked.append(dict(file=filename,baseline_rows_checked=len(old),max_abs_tolerance=threshold))
    return checked


def _save(fig,out,stem):
    for ext in FORMATS:
        fig.savefig(out / f'{stem}.{ext}', dpi=220, bbox_inches='tight')
    import matplotlib.pyplot as plt
    plt.close(fig)


def final_figures(stages, dfs, out):
    # No fixed C1--C6 title/legend or stage palette; layout adapts to K.
    A=dfs['absolute_metrics.csv']
    E=dfs['paired_effects.csv']
    D=dfs['training_did.csv']
    C=dfs['conditioning_did.csv']
    K=len(stages)
    x=np.arange(K)
    key='C1_'+stages[-1]
    for metric in PRIMARY:
        fig,axes=plt.subplots(2,1,figsize=(max(8,K*1.05),8),sharex=True)
        for ax,ds in zip(axes,DATASETS):
            for arm in ARMS:
                for cfg in CFG:
                    sub=A[(A.dataset==ds)&(A.metric==metric)&(A.model==arm)&
                          (A.cfg==cfg)&(A['mode']=='experimental')].set_index('stage').reindex(stages)
                    ax.plot(x,sub.value100.values,linestyle='-' if arm=='augmented' else '--',
                            marker=['o','s','^'][cfg],label=f'{arm}, CFG {cfg}')
            ax.set_ylabel(f'{ds} (%)');ax.set_ylim(0,100);ax.grid(alpha=.2)
        axes[-1].set_xticks(x,stages)
        axes[0].legend(ncol=3,fontsize=8)
        fig.suptitle(f'ChefNMR {metric} — C1–{stages[-1]} training progression')
        _save(fig,out,f'Fig02_{key}_{metric}_progression')
        fig,axes=plt.subplots(2,1,figsize=(max(8,K*1.05),7.2),sharex=True)
        for ax,ds in zip(axes,DATASETS):
            for cfg in CFG:
                sub=E[(E.dataset==ds)&(E.metric==metric)&(E.cfg==cfg)].set_index('stage').reindex(stages)
                vals=sub.delta_pp.to_numpy(dtype=float)
                ys=x+(cfg-1)*.17
                err=np.array([vals-sub.ci95_low.to_numpy(),sub.ci95_high.to_numpy()-vals])
                ax.errorbar(ys,vals,yerr=np.maximum(0,err),fmt=['o','s','^'][cfg],capsize=2,
                            label=f'CFG {cfg}')
            ax.axhline(0,linewidth=.9,linestyle='--');ax.grid(alpha=.2)
            ax.set_ylabel(f'{ds}: augmented − reference (pp)')
        axes[0].legend(ncol=3)
        axes[-1].set_xticks(x,stages)
        fig.suptitle(f'ChefNMR {metric}: molecule-paired 95% bootstrap CIs')
        _save(fig,out,f'Fig03_{key}_{metric}_advantage_CI')
    for arm in ARMS:
        fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True)
        for ki,metric in enumerate(METRICS):
            ax=axes.flat[ki]
            for ds in DATASETS:
                for cfg in CFG:
                    sub=A[(A.metric==metric)&(A.model==arm)&(A.dataset==ds)&
                          (A.cfg==cfg)&(A['mode']=='experimental')].set_index('stage').reindex(stages)
                    ax.plot(x,sub.value100.values,marker=['o','s','^'][cfg],
                            linestyle='-' if ds=='specteach' else '--',
                            label=f'{ds} CFG{cfg}')
            ax.set_title(metric);ax.set_ylim(0,100);ax.grid(alpha=.2)
            ax.set_xticks(x,stages)
        axes.flat[0].legend(fontsize=6,ncol=2)
        fig.suptitle(f'{arm}: six structure-identification metrics, C1–{stages[-1]}')
        _save(fig,out,f'Fig04_{key}_sixpanel_{arm}')
    adj = list(dict.fromkeys(list(zip(stages[:-1], stages[1:])) + [(stages[0], stages[-1])]))
    fig,axes=plt.subplots(2,2,figsize=(max(12,K*1.55),10),sharex=True)
    for row,ds in enumerate(DATASETS):
        for col,metric in enumerate(PRIMARY):
            ax=axes[row,col]
            for cfg in CFG:
                sub=D[(D.dataset==ds)&(D.metric==metric)&(D.cfg==cfg)]
                lookup={(r['from'],r['to']):r for _,r in sub.iterrows()}
                vals=np.array([lookup[k]['did_pp'] for k in adj])
                lo=np.array([lookup[k]['ci95_low'] for k in adj]);hi=np.array([lookup[k]['ci95_high'] for k in adj])
                xx=np.arange(len(adj))+(cfg-1)*.18
                ax.errorbar(xx,vals,yerr=np.maximum(0,[vals-lo,hi-vals]),fmt=['o','s','^'][cfg],
                            capsize=2,label=f'CFG {cfg}')
            ax.axhline(0,color='0.4',linewidth=.8,linestyle='--');ax.set_title(f'{ds} · {metric}')
            ax.grid(alpha=.2);ax.set_xticks(range(len(adj)),[f'{a}→{b}' for a,b in adj],rotation=40)
            ax.set_ylabel('Change in augmentation advantage (pp)')
    axes[0,0].legend(ncol=3,fontsize=8)
    fig.suptitle(f'Training-stage difference-in-differences — {len(adj)*12} primary tests; pointwise 95% intervals')
    _save(fig,out,f'Fig05_{key}_training_stage_DiD')
    fig,axes=plt.subplots(2,2,figsize=(max(11,K*1.15),9),sharex=True)
    for row,ds in enumerate(DATASETS):
        for col,metric in enumerate(PRIMARY):
            ax=axes[row,col]
            for cfg in CFG:
                sub=C[(C.dataset==ds)&(C.metric==metric)&(C.cfg==cfg)].set_index('stage').reindex(stages)
                vals=sub.conditioning_did_pp.to_numpy(dtype=float)
                er=np.maximum(0,[vals-sub.ci95_low.to_numpy(),sub.ci95_high.to_numpy()-vals])
                ax.errorbar(x+(cfg-1)*.16,vals,yerr=er,fmt=['o','s','^'][cfg],capsize=2,label=f'CFG {cfg}')
            ax.axhline(0,color='0.4',linewidth=.8,linestyle='--');ax.set_title(f'{ds} · {metric}')
            ax.grid(alpha=.2);ax.set_ylabel('Supplied-vs-zero interaction (pp)')
    axes[0,0].legend(ncol=3,fontsize=8)
    axes[-1,0].set_xticks(x,stages);axes[-1,1].set_xticks(x,stages)
    fig.suptitle(f'Conditioning difference-in-differences — C1–{stages[-1]}; pointwise 95% intervals')
    _save(fig,out,f'Fig06_{key}_conditioning_DiD')
    # Individual checkpoint comparisons, same 2 x 2 grid for each stage.
    for stage in stages:
        fig,axes=plt.subplots(2,2,figsize=(10,8))
        for row,ds in enumerate(DATASETS):
            for col,metric in enumerate(PRIMARY):
                ax=axes[row,col]
                vals=[]
                for arm in ARMS:
                    vals.append([float(A[(A.stage==stage)&(A.dataset==ds)&(A.metric==metric)&
                                         (A.model==arm)&(A.cfg==cfg)&(A['mode']=='experimental')].value100.iloc[0])
                                 for cfg in CFG])
                xs=np.arange(3)
                ax.bar(xs-.18,vals[0],width=.36,label='augmented')
                ax.bar(xs+.18,vals[1],width=.36,label='reference')
                ax.set_xticks(xs,['CFG0','CFG1','CFG2']);ax.set_ylim(0,100)
                ax.set_title(f'{ds} · {metric}')
                ax.set_ylabel('Accuracy (%)')
        axes[0,0].legend()
        fig.suptitle(f'{stage}: supplied-spectrum structure identification')
        _save(fig,out,f'Fig01_{stage}_experimental_accuracy')



TEAL='#087E8B'; DARK='#29323C'; GREY='#A5AFB8'; GRID='#E3E7E9'; MUTED='#59636E'
MARKS=['o','D','s']; TONES=['#087E8B','#285C65','#54A5AC']; STYLES=['-','--',':']
DS=['bmrb100','specteach']; LABEL={'bmrb100':'BMRB100','specteach':'SpecTeach'}
MET=['top1','oracle10']; ML=['Top-1 exact','Oracle Top-10']; CFG=[0,1,2]
PUBLICATION_STYLE = {'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':GREY,'axes.labelcolor':DARK,'xtick.color':DARK,'ytick.color':DARK,'text.color':DARK,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white','axes.facecolor':'white'}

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
    _save(fig,out,name)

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
    _save(fig,out,f'Accuracy_{stage}')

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
    _save(fig,out,name)

def publication_figures(tables, final, out):
    plt.rcParams.update(PUBLICATION_STYLE)
    e0 = tables['paired_effects.csv']
    d0 = tables['training_did.csv']
    c0 = tables['conditioning_did.csv']
    stages=sorted(e0.stage.unique(),key=lambda s:int(s[1:])); K=len(stages)
    if K<2 or stages!=[f'C{i}' for i in range(1,K+1)]:raise ValueError('Expected consecutive C1–Cn')
    keys={(s,d,c,m) for s in stages for d in DS for c in CFG for m in MET}
    E=validate(e0,['stage','dataset','cfg','metric'],'delta_pp',keys);C=validate(c0,['stage','dataset','cfg','metric'],'conditioning_did_pp',keys)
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
    foot='Dots: estimates; grey bars: pointwise 95% molecule-paired bootstrap CIs.'
    seednote='Uncertainty is conditional on the two evaluated training trajectories, not independent model seeds.'
    for s in stages:
        ee=E[E.stage==s];cc=C[C.stage==s]
        forest(ee,'delta_pp',f'{s} | Augmentation advantage',cohort+' · supplied experimental spectra','Augmented − reference (pp)',[foot,'Positive values favour augmented training. Exact McNemar / Holm results remain in the source CSV.',seednote],limits(E,'delta_pp'),out,f'Advantage_{s}')
        forest(cc,'conditioning_did_pp',f'{s} | Dependence of augmentation advantage on spectral conditioning',cohort,'Conditioning interaction (pp)',[foot,'DiD = (augmented − reference) with supplied spectra − (augmented − reference) with both-zero spectra.',seednote],limits(C,'conditioning_did_pp'),out,f'Conditioning_DiD_{s}')
        accuracy(ee,s,out)
    for s,t in primary:
        sub=D[(D['from']==s)&(D['to']==t)];sig=int(((sub.bonferroni_low>0)|(sub.bonferroni_high<0)).sum())
        forest(sub,'did_pp',f'Did augmentation’s advantage change between {s} and {t}?',cohort,'Change in augmentation advantage (pp)',[foot,f'DiD = ({t} augmented − {t} reference) − ({s} augmented − {s} reference).',f'Bonferroni family: {num} primary contrasts; {sig}/12 adjusted intervals exclude zero for this transition.'],limits(prim,'did_pp',True),out,f'Training_DiD_{s}_{t}')
    E['plot_stage']=E.stage;C['plot_stage']=C.stage;prim['plot_stage']=prim['from']+'→'+prim['to']
    evolution(E,'delta_pp',f'Augmentation advantage across C1–{stages[-1]}',cohort,'Augmented − reference (pp)',[foot,seednote],stages,out,'Overview_augmentation_advantage')
    evolution(C,'conditioning_did_pp',f'Spectral-conditioning interaction across C1–{stages[-1]}',cohort,'Conditioning DiD (pp)',[foot,'Supplied-spectrum augmentation advantage minus both-zero-spectrum augmentation advantage.'],stages,out,'Overview_conditioning_DiD')
    evolution(prim,'did_pp',f'Training-stage difference-in-differences | C1–{stages[-1]}',cohort,'Training-stage DiD (pp)',[foot,f'{nsign}/{num} primary Bonferroni-adjusted intervals exclude zero; adjusted intervals are retained in the source CSV.'],[s+'→'+t for s,t in primary],out,'Overview_training_DiD',True)
    meta={'stages':stages,'primary_training_did_tests':num,'adjusted_intervals_excluding_zero':nsign,'source_csv_sha256':{f:sha256(final / f) for f in ('paired_effects.csv','training_did.csv','conditioning_did.csv')},'plot_intervals':'existing pointwise 95% CIs; no recalculation','benchmark_n':{k:int(v) for k,v in ns.items()}}
    (out/'plot_provenance.json').write_text(json.dumps(meta,indent=2)+'\n');print(f'PASS: {K} stages, {num} primary training DiDs, {nsign} adjusted intervals exclude zero; {out}')


DIVERSITY_METRICS = (
    'unique_valid', 'valid_count', 'duplicate_fraction_valid', 'pairwise_tanimoto',
    'effective_unique_valid', 'target_hits', 'top1', 'oracle10',
    'additional_recovery', 'valid_fraction',
)
DIVERSITY_UNITS = {
    'unique_valid': 'count', 'valid_count': 'count', 'duplicate_fraction_valid': 'fraction',
    'pairwise_tanimoto': 'similarity', 'effective_unique_valid': 'count', 'target_hits': 'count',
    'top1': 'fraction', 'oracle10': 'fraction', 'additional_recovery': 'fraction',
    'valid_fraction': 'fraction',
}
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)


@lru_cache(maxsize=100000)
def candidate_structure(smiles):
    structure = Chem.MolFromSmiles(smiles)
    if structure is None or not structure.GetNumAtoms():
        fail(f'Valid-full candidate cannot be parsed: {smiles!r}')
    Chem.RemoveStereochemistry(structure)
    return Chem.MolToSmiles(structure, canonical=True, isomericSmiles=False), FINGERPRINT.GetFingerprint(structure)


def candidate_set_diversity(valid_smiles, hits):
    entries = [candidate_structure(smiles) for smiles in valid_smiles]
    occurrences = Counter(smiles for smiles, fingerprint in entries)
    valid = len(entries)
    distinct = len(occurrences)
    # Include pairs of repeated draws and compare candidates to one another.
    similarities = [DataStructs.TanimotoSimilarity(a[1], b[1]) for a, b in itertools.combinations(entries, 2)]
    probs = np.array(list(occurrences.values()), dtype=float) / valid if valid else np.array([])
    top1 = int(hits[0])
    oracle10 = int(hits.max())
    return dict(
        unique_valid=distinct, valid_count=valid,
        duplicate_fraction_valid=(valid - distinct) / valid if valid else np.nan,
        pairwise_tanimoto=float(np.mean(similarities)) if similarities else np.nan,
        effective_unique_valid=float(np.exp(-np.sum(probs * np.log(probs)))) if valid else 0.,
        target_hits=int(hits.sum()), top1=top1, oracle10=oracle10,
        additional_recovery=oracle10 - top1, valid_fraction=valid / CANDIDATES,
        oracle5=int(hits[:5].max()),
    )


def diversity_intervals(tasks, repetitions, seed):
    """Batch tests of the same size while preserving the earlier seeded bootstrap."""
    by_size = defaultdict(list)
    for record, values, alpha in tasks:
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        by_size[len(finite)].append((record, finite, alpha))
    for n, batch in by_size.items():
        for record, finite, _ in batch:
            record.update(n_defined=n, mean=finite.mean() if n else np.nan,
                          ci95_low=np.nan, ci95_high=np.nan, adjusted_low=np.nan, adjusted_high=np.nan)
        if not n:
            continue
        weights = np.zeros((repetitions, n), dtype=np.float64)
        rng = np.random.default_rng(seed)
        for start in range(0, repetitions, 1000):
            block = weights[start:start + 1000]
            indices = rng.integers(n, size=block.shape)
            np.add.at(block, (np.arange(len(block))[:, None], indices), 1)
        for start in range(0, len(batch), 32):
            chunk = batch[start:start + 32]
            samples = weights @ np.column_stack([values for _, values, _ in chunk]) / n
            lows, highs = np.quantile(samples, [.025, .975], axis=0)
            for j, (record, _, alpha) in enumerate(chunk):
                record.update(ci95_low=lows[j], ci95_high=highs[j])
                if alpha < .05:
                    record['adjusted_low'], record['adjusted_high'] = ci(samples[:, j], alpha)


def diversity_statistics(data, stages, repetitions, seed):
    group = ['stage', 'dataset', 'model', 'mode', 'cfg']
    summary, contrasts, interactions, tasks = [], [], [], []
    family = len(stages) * len(DATASETS) * len(ARMS)
    cfg_pairs = list(itertools.combinations(CFG, 2))

    for key, partition in data.groupby(group, sort=True):
        base = dict(zip(group, key), n_total=len(partition))
        partition = partition.sort_values('molecule_id')
        for metric in DIVERSITY_METRICS:
            record = dict(base, metric=metric, unit=DIVERSITY_UNITS[metric])
            summary.append(record)
            tasks.append((record, partition[metric], .05))

    for key, partition in data.groupby(group[:-1], sort=True):
        base = dict(zip(group[:-1], key))
        wide = partition.pivot(index='molecule_id', columns='cfg', values=list(DIVERSITY_METRICS)).sort_index()
        for metric in DIVERSITY_METRICS:
            values = wide[metric]
            for first, last in cfg_pairs:
                designated = metric == 'unique_valid' and base['mode'] == 'experimental' and (first, last) == (0, 2)
                record = dict(base, metric=metric, unit=DIVERSITY_UNITS[metric], n_total=len(values),
                              cfg_from=first, cfg_to=last, designated_family=designated)
                contrasts.append(record)
                tasks.append((record, values[last] - values[first], .05 / family if designated else .05))

    interaction_keys = ['stage', 'dataset', 'mode']
    for key, partition in data.groupby(interaction_keys, sort=True):
        base = dict(zip(interaction_keys, key))
        wide = partition.pivot(index='molecule_id', columns=['model', 'cfg'],
                               values=list(DIVERSITY_METRICS)).sort_index()
        for metric in DIVERSITY_METRICS:
            values = wide[metric]
            for first, last in cfg_pairs:
                aug = values['augmented', last] - values['augmented', first]
                ref = values['reference', last] - values['reference', first]
                record = dict(base, metric=metric, unit=DIVERSITY_UNITS[metric],
                              n_total=len(values), cfg_from=first, cfg_to=last)
                interactions.append(record)
                tasks.append((record, aug - ref, .05))

    diversity_intervals(tasks, repetitions, seed)
    summary = pd.DataFrame(summary).drop(columns=['adjusted_low', 'adjusted_high'])
    contrasts = pd.DataFrame(contrasts).rename(columns={
        'n_defined': 'n_paired', 'mean': 'delta',
        'adjusted_low': 'bonferroni_low', 'adjusted_high': 'bonferroni_high',
    })
    interactions = pd.DataFrame(interactions).drop(columns=['adjusted_low', 'adjusted_high']).rename(
        columns={'n_defined': 'n_paired', 'mean': 'delta'})
    return summary, contrasts, interactions


def verify_diversity_recovery(data, absolute):
    keys = ['stage', 'dataset', 'cfg', 'model', 'mode']
    metrics = ['top1', 'oracle10', 'oracle5', 'valid_fraction']
    derived = data.groupby(keys)[metrics].mean().stack()
    original = absolute.loc[absolute.metric.isin(metrics)].set_index(keys + ['metric'])['mean']
    if set(derived.index) != set(original.index) or not np.allclose(
        derived.sort_index(), original.sort_index(), atol=2e-6, rtol=0,
    ):
        fail('Diversity and recovery metrics disagree for at least one benchmark configuration.')


DIVERSITY_PLOT_LABELS = {
    'unique_valid': 'Distinct valid connectivities',
    'pairwise_tanimoto': 'Mean valid-pair Tanimoto',
    'duplicate_fraction_valid': 'Duplicate fraction among valid draws',
    'top1': 'First-candidate recovery',
    'oracle10': 'Oracle Top-10 recovery',
    'valid_fraction': 'Valid candidate fraction',
    'additional_recovery': 'Additional recovery from draws 2–10',
}


def arm_style(arm):
    return dict(color=TEAL if arm == 'augmented' else DARK,
                marker='o' if arm == 'augmented' else 's',
                label='Augmented' if arm == 'augmented' else 'Reference-only')


def diversity_figures(summary, contrasts, stages, out):
    latest = stages[-1]
    metrics_by_figure = {
        'diversity': ['unique_valid', 'pairwise_tanimoto', 'duplicate_fraction_valid'],
        'recovery': ['top1', 'oracle10', 'valid_fraction'],
    }
    for mode in MODES:
        for name, metrics in metrics_by_figure.items():
            fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, constrained_layout=True)
            for row, dataset in enumerate(DATASETS):
                for col, metric in enumerate(metrics):
                    ax = axes[row, col]
                    for model in ARMS:
                        z = summary[(summary.stage == latest) & (summary['mode'] == mode) &
                                    (summary.dataset == dataset) & (summary.model == model) &
                                    (summary.metric == metric)].sort_values('cfg')
                        err = np.maximum(0, [z['mean'] - z.ci95_low, z.ci95_high - z['mean']])
                        ax.errorbar(z.cfg, z['mean'], yerr=err, capsize=2.5, **arm_style(model))
                    ax.set_title(f'{LABEL[dataset]} · {DIVERSITY_PLOT_LABELS[metric]}', fontsize=10)
                    ax.set_xticks(CFG, [f'CFG {cfg}' for cfg in CFG])
                    ax.set_ylim(0, 10 if metric == 'unique_valid' else 1)
                    ax.grid(axis='y', alpha=.25)
            axes[0, 0].legend(fontsize=8)
            condition = 'Supplied experimental spectra' if mode == 'experimental' else 'Both-zero control'
            fig.suptitle(f'{latest} · {condition} · Pointwise 95% intervals')
            _save(fig, out, f'{name}_{latest}_{mode}')

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, constrained_layout=True)
    for row, dataset in enumerate(DATASETS):
        for col, metric in enumerate(('unique_valid', 'pairwise_tanimoto')):
            ax = axes[row, col]
            for model in ARMS:
                z = contrasts[(contrasts.dataset == dataset) & (contrasts.model == model) &
                              (contrasts['mode'] == 'experimental') & (contrasts.metric == metric) &
                              (contrasts.cfg_from == 0) & (contrasts.cfg_to == 2)].set_index('stage').loc[stages]
                err = np.maximum(0, [z.delta - z.ci95_low, z.ci95_high - z.delta])
                offset = .14 if model == 'augmented' else -.14
                ax.errorbar(np.arange(len(stages)) + offset, z.delta, yerr=err, fmt='none',
                            capsize=2.5, ecolor=arm_style(model)['color'])
                ax.plot(np.arange(len(stages)) + offset, z.delta, linestyle='none', **arm_style(model))
            ax.set_title(f'{LABEL[dataset]} · {DIVERSITY_PLOT_LABELS[metric]}', fontsize=10)
            ax.axhline(0, color=GREY)
            ax.set_xticks(range(len(stages)), stages, rotation=30 if len(stages) > 9 else 0)
            ax.set_ylabel('CFG 2 minus CFG 0')
            ax.grid(axis='y', alpha=.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Guidance and candidate diversity across checkpoints · Pointwise 95% intervals')
    _save(fig, out, 'diversity_guidance_progression')


def thesis_guidance_figure(summary, contrasts, stages, out):
    """Combine the corrected diversity effects with the Cn recovery trade-off."""
    latest = stages[-1]
    primary = contrasts.loc[contrasts.designated_family]
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.6), sharey='col', constrained_layout=True)
    for row, dataset in enumerate(DATASETS):
        effect, recovery = axes[row]
        for model in ARMS:
            z = primary.loc[primary.dataset.eq(dataset) & primary.model.eq(model)].set_index('stage').loc[stages]
            err = np.maximum(0, [z.delta - z.bonferroni_low, z.bonferroni_high - z.delta])
            offset = .14 if model == 'augmented' else -.14
            effect.errorbar(np.arange(len(stages)) + offset, z.delta, yerr=err, linestyle='none',
                            capsize=2.5, **arm_style(model))
            c = summary.loc[summary.stage.eq(latest) & summary.dataset.eq(dataset) & summary.model.eq(model) &
                            summary['mode'].eq('experimental') & summary.metric.eq('additional_recovery')].sort_values('cfg')
            recovery.plot(c.cfg, c['mean'] * 100, **arm_style(model))
        effect.axhline(0, color=GREY)
        effect.set_title(f'{LABEL[dataset]} · Distinct valid connectivities', fontsize=10)
        effect.set_ylabel('CFG 2 minus CFG 0')
        effect.set_xticks(range(len(stages)), stages, rotation=30 if len(stages) > 9 else 0)
        recovery.set_title(f'{LABEL[dataset]} · Additional recovery at {latest}', fontsize=10)
        recovery.set_ylabel('Draws 2–10 recovery (%)')
        recovery.set_xticks(CFG, [f'CFG {cfg}' for cfg in CFG])
        recovery.set_ylim(bottom=0)
        for ax in (effect, recovery):
            ax.grid(axis='y', alpha=.25)
    axes[0, 1].legend(fontsize=8)
    fig.suptitle('Candidate diversity and additional recovery')
    fig.supxlabel(f'Left panels show Bonferroni-adjusted intervals across {len(primary)} diversity contrasts', fontsize=9)
    _save(fig, out, f'Guidance_tradeoff_C1_{latest}')


def thesis_recovery_figures(absolute, stages, out):
    latest = stages[-1]
    titles = {'top1': 'First-candidate recovery', 'oracle10': 'Oracle Top-10 recovery'}
    headline = absolute.loc[absolute.metric.isin(PRIMARY)]
    markers = ('o', 's', '^')
    style = ('-', '--', ':')
    for mode in ('progression', 'conditioning'):
        fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6))
        fig.subplots_adjust(left=.11, right=.97, top=.87, bottom=.19, wspace=.24, hspace=.42)
        for row, dataset in enumerate(DATASETS):
            for col, metric in enumerate(PRIMARY):
                ax = axes[row, col]
                sub = headline.loc[headline.dataset.eq(dataset) & headline.metric.eq(metric)]
                for arm in ARMS:
                    values = sub.loc[sub.model.eq(arm)]
                    color = arm_style(arm)['color']
                    if mode == 'progression':
                        for cfg in CFG:
                            z = values.loc[values['mode'].eq('experimental') & values.cfg.eq(cfg)].sort_values('optimizer_step')
                            ax.plot(z.optimizer_step / 1e6, z.value100, color=color, marker=markers[cfg],
                                    linestyle=style[cfg], markersize=4.5)
                        if row == 1:
                            ax.set_xlabel('Recorded optimiser steps (millions)')
                    else:
                        for condition, linestyle in (('experimental', '-'), ('zero', '--')):
                            z = values.loc[values.stage.eq(latest) & values['mode'].eq(condition)].sort_values('cfg')
                            ax.plot(z.cfg, z.value100, color=color, marker='o', linestyle=linestyle,
                                    markerfacecolor=color if condition == 'experimental' else 'white', markersize=4.5)
                        ax.set_xticks(CFG, [f'CFG {cfg}' for cfg in CFG])
                letter = 'ABCD'[row * 2 + col]
                ax.set_title(f'{letter}  {LABEL[dataset]} · {titles[metric]}', loc='left', fontsize=10)
                ax.set_ylim(0, 100)
                ax.grid(axis='y', alpha=.25)
        handles = [Line2D([], [], **arm_style(arm)) for arm in ARMS]
        if mode == 'progression':
            handles.extend(Line2D([], [], color=MUTED, marker=markers[cfg],
                                  linestyle=style[cfg], label=f'CFG {cfg}') for cfg in CFG)
            title = f'Recovery across matched checkpoints C1–{latest}'
            filename = f'01_checkpoint_progression_C1_{latest}'
        else:
            handles.extend(Line2D([], [], color=MUTED, linestyle=linestyle, label=label)
                           for linestyle, label in (('-', 'Supplied spectra'), ('--', 'Both-zero control')))
            title = f'Spectral conditioning at {latest}'
            filename = f'02_spectral_conditioning_{latest}'
        fig.suptitle(title, fontsize=13, fontweight='bold')
        fig.text(.02, .53, 'Exact connectivity recovery (%)', ha='center', va='center',
                 rotation='vertical', fontsize=10)
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .02),
                   ncol=len(handles), frameon=False, fontsize=8)
        _save(fig, out, filename)


def excludes_zero(frame, lower, upper):
    return (frame[lower] > 0) | (frame[upper] < 0)


def write_thesis_shortlist(root, names, stages, output, guidance, checkpoints, omitted, plotted):
    latest = stages[-1]
    publication, final, diversity = (names[k] for k in ('PUBLICATION', 'FINAL', 'DIVERSITY'))
    rank = output['paired_effects.csv'].loc[lambda x: x.metric.isin(PRIMARY)].copy()
    rank['stage_order'] = rank.stage.str[1:].astype(int)
    rank['latest'] = rank.stage.eq(latest)
    # Round only the sort key to treat equivalent integer count differences as ties.
    rank['order_by_gap'] = rank.delta_pp.round(8)
    rank = rank.sort_values(['metric', 'order_by_gap', 'stage_order', 'dataset', 'cfg'],
                            ascending=[True, False, False, True, True]).drop(columns=['stage_order', 'order_by_gap'])
    rank['rank_within_endpoint'] = rank.groupby('metric').delta_pp.transform(
        lambda values: values.round(8).rank(method='min', ascending=False)).astype(int)
    rank['rank_within_endpoint_and_benchmark'] = rank.groupby(['metric', 'dataset']).delta_pp.transform(
        lambda values: values.round(8).rank(method='min', ascending=False)).astype(int)
    rank['figure_stem'] = rank.stage.map(lambda stage: f'{publication}/Advantage_{stage}') if plotted else ''
    rank.to_csv(root / 'thesis_figure_rankings.csv', index=False, float_format='%.12g')

    def figure(folder, stem):
        return f'{folder}/{stem}.{FORMATS[0]}' if plotted else stem

    names_by_metric = {'top1': 'Top-1', 'oracle10': 'Oracle Top-10'}
    primary_training = output['training_did.csv'].loc[lambda x: x.primary]
    primary_guidance = guidance.loc[guidance.designated_family]
    adjusted_training = int(excludes_zero(primary_training, 'bonferroni_low', 'bonferroni_high').sum())
    adjusted_guidance = int(excludes_zero(primary_guidance, 'bonferroni_low', 'bonferroni_high').sum())
    lines = [
        f'ChefNMR thesis figure shortlist — C1 to {latest}',
        '',
        f'Latest fully matched evaluation: {latest} '
        f'(augmented step {checkpoints[latest]["augmented"]["global_step"]:,}, '
        f'reference-only step {checkpoints[latest]["reference"]["global_step"]:,}).',
        'Top-1 uses the first sampled draw. Oracle Top-10 counts recovery by any of ten draws.',
        'Recovery differences are in percentage points (pp). Confidence intervals are molecule-level.',
        '',
        'MAIN TEXT',
        f'1. {figure(publication, f"01_checkpoint_progression_C1_{latest}")}',
        '   It shows both arms, all CFG settings and both benchmarks across recorded optimiser steps.',
        f'2. {figure(publication, f"Accuracy_{latest}")} and {figure(publication, f"Advantage_{latest}")}',
        '   Use Accuracy for the latest absolute results and Advantage when paired uncertainty is central.',
        f'3. {figure(publication, f"02_spectral_conditioning_{latest}")}',
        f'   Both-zero control at {latest}. For the paired interaction use {figure(publication, f"Conditioning_DiD_{latest}")}.',
        f'4. {figure(diversity, f"Guidance_tradeoff_C1_{latest}")}',
        f'   {adjusted_guidance}/{len(primary_guidance)} adjusted intervals exclude zero for distinct valid connectivities.',
        '',
        'LARGEST OBSERVED AUGMENTED MINUS REFERENCE-ONLY GAPS',
        'These are descriptive rankings across checkpoints. Holm p-values are adjusted within each checkpoint.',
    ]
    for metric in PRIMARY:
        endpoint = rank.loc[rank.metric.eq(metric)]
        lines.append(f'\n{names_by_metric[metric]}')
        for dataset in DATASETS:
            rows = endpoint.loc[endpoint.dataset.eq(dataset)]
            for label, row in (
                ('Largest gap', rows.iloc[0]),
                (f'Largest gap at {latest}', rows.loc[rows.latest].iloc[0]),
                ('Smallest gap', rows.iloc[-1]),
            ):
                lines.append(
                    f'  {LABEL[dataset]} · {label} · {row.stage}, CFG {row.cfg}: '
                    f'{row.delta_pp:+.2f} pp ({100 * row.augmented:.2f}% vs {100 * row.reference:.2f}%), '
                    f'pointwise 95% CI [{row.ci95_low:+.2f}, {row.ci95_high:+.2f}] pp, '
                    f'Holm p={row.holm_adjusted_p:.4g}. '
                    f'{figure(publication, f"Advantage_{row.stage}")}'
                )
    lines.extend(['', 'LARGEST INTERACTION ESTIMATES'])
    condition = output['conditioning_did.csv']
    for metric in PRIMARY:
        candidates = condition.loc[condition.metric.eq(metric)]
        row = candidates.loc[candidates.conditioning_did_pp.abs().idxmax()]
        lines.append(
            f'  {names_by_metric[metric]} · Largest absolute conditioning DiD · {LABEL[row.dataset]}, '
            f'{row.stage}, CFG {row.cfg}: {row.conditioning_did_pp:+.2f} pp, '
            f'pointwise 95% CI [{row.ci95_low:+.2f}, {row.ci95_high:+.2f}] pp. '
            f'{figure(publication, f"Conditioning_DiD_{row.stage}")}'
        )
        training = primary_training.loc[primary_training.metric.eq(metric)]
        row = training.loc[training.did_pp.abs().idxmax()]
        start, end = row['from'], row['to']
        lines.append(
            f'  {names_by_metric[metric]} · Largest absolute primary training DiD · {LABEL[row.dataset]}, '
            f'{start} to {end}, CFG {row.cfg}: {row.did_pp:+.2f} pp, '
            f'adjusted CI [{row.bonferroni_low:+.2f}, {row.bonferroni_high:+.2f}] pp. '
            f'{figure(publication, f"Training_DiD_{start}_{end}")}'
        )
    lines.extend([
        '',
        'APPENDIX AND SENSITIVITY RESULTS',
        f'- {figure(publication, "Overview_augmentation_advantage")} shows the paired gap at every checkpoint.',
        f'- {figure(publication, "Overview_training_DiD")} shows adjacent changes and C1 to {latest}. '
        f'{adjusted_training}/{len(primary_training)} primary training-stage adjusted intervals exclude zero.',
        f'- {figure(publication, f"Training_DiD_C1_{latest}")} shows the first-to-last contrast as a forest plot.',
        f'- {figure(publication, "Overview_conditioning_DiD")} shows the supplied-minus-zero interaction across training.',
        f'- {figure(diversity, f"diversity_{latest}_experimental")} and '
        f'{figure(diversity, "diversity_guidance_progression")} show the individual diversity metrics.',
        f'- {figure(final, f"Fig04_C1_{latest}_sixpanel_augmented")} and its reference-only counterpart show secondary outcomes.',
        '',
        'RELEASE NOTES',
        'The training-stage interaction is a change in the augmented-minus-reference gap over time. '
        'It answers a separate question from the largest observed gap above.',
    ])
    if omitted:
        lines.extend(['', 'Evaluations outside this release', *[f'- {msg}' for msg in omitted]])
    if not plotted:
        lines.extend(['', 'Statistics-only run. Figure names refer to the outputs of a full run.'])
    (root / 'THESIS_FIGURE_SHORTLIST.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def stage_overrides(arguments, root, parser):
    runs = {}
    for argument in arguments:
        stage, separator, path = argument.partition('=')
        match = STAGE_RE.fullmatch(stage)
        if not separator or not match or int(match[1]) < 7 or not path:
            parser.error('--stage-run expects a post-baseline stage and a run directory, e.g. C8=logs/experimental_comparisons/paired_c8_...')
        number = int(match[1])
        run = (root / Path(path).expanduser()).resolve()
        if number in runs or not run.is_dir():
            parser.error(f'Duplicate stage or missing run directory for --stage-run {argument}')
        runs[number] = run
    return runs


def verify_baseline_hashes(manifest, baseline):
    old = baseline / 'input_manifest.csv'
    if not old.is_file():
        return 0
    keys = ['stage', 'dataset', 'cfg', 'model']
    saved = pd.read_csv(old).set_index(keys)['sha256']
    current = pd.DataFrame(manifest).set_index(keys)['sha256']
    shared = saved.index.intersection(current.index)
    if not saved.loc[shared].eq(current.loc[shared]).all():
        fail(f'Candidate CSV hash mismatch against {old}')
    return len(shared)


def write_report_metadata(final, diversity, stages, ids, checkpoints, omitted, args,
                          manifest, baseline_checks, hashes, training_family, guidance):
    sources = pd.DataFrame(manifest)
    sources.to_csv(final / 'input_manifest.csv', index=False)
    sources.to_csv(diversity / 'input_manifest.csv', index=False)
    latest = stages[-1]
    transitions = list(dict.fromkeys(list(zip(stages[:-1], stages[1:])) + [(stages[0], latest)]))
    identity = {
        'stages': stages, 'checkpoints': checkpoints,
        'dataset_molecule_counts': {ds: len(ids[ds]) for ds in DATASETS},
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'analysis_script_sha256': sha256(Path(__file__).resolve()),
        'source_manifest_sha256': sha256(final / 'input_manifest.csv'),
        'bootstrap_resamples': args.bootstrap,
        'excluded_incomplete_runs': omitted,
    }
    recovery = dict(identity, bootstrap_seed=args.seed, primary_training_did_family_size=training_family,
                    primary_did_contrasts=transitions, primary_metrics=list(PRIMARY),
                    baseline_parity_checks=baseline_checks, baseline_candidate_hashes_checked=hashes,
                    interval_method='Molecule-paired percentile bootstrap; Bonferroni across primary training DiD.')
    diversity_info = dict(identity, bootstrap_seed=args.diversity_seed, rdkit_version=rdBase.rdkitVersion,
                          designated_family_size=int(guidance.designated_family.sum()),
                          source_absolute_metrics_sha256=sha256(final / 'absolute_metrics.csv'),
                          fingerprint='Binary Morgan, radius 2, 2048 bits, chirality excluded',
                          candidate_pairwise_similarity='All valid candidate pairs within target, including repeats.',
                          primary_family='CFG 2 minus CFG 0 distinct valid count, supplied spectra, all stages, datasets and arms.',
                          undefined_values='Duplicate fraction requires one valid draw. Similarity requires two valid draws.')
    for folder, metadata in ((final, recovery), (diversity, diversity_info)):
        (folder / 'analysis_manifest.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    (final / 'RESULTS_and_methods.md').write_text(
        f'# ChefNMR evaluation C1–{latest}\n\n'
        f'- {args.bootstrap:,} molecule-paired resamples. Training-stage and conditioning DiD retain distinct definitions.\n'
        f'- {training_family} primary training DiD contrasts cover adjacent transitions and C1 to {latest}.\n'
        '- Top-1 and Oracle Top-10 paired recovery tests use exact McNemar with Holm within checkpoint.\n'
        '- The both-zero control replaces both spectral inputs during inference.\n'
        '- The diversity Bonferroni family is documented in the DIVERSITY manifest.\n'
        '- Confidence intervals do not estimate uncertainty across independent training seeds.\n'
        '- The adjacent shortlist identifies recommended figures and their numerical support.\n',
        encoding='utf-8',
    )


def main():
    global FORMATS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=Path('.'), help='ChefNMR repository on Indium')
    parser.add_argument('--out', type=Path, help='New report parent directory; defaults to reports/ChefNMR_C1_Cn_reports')
    parser.add_argument('--bootstrap', type=int, default=20000, help='Paired bootstrap draws per analysis, default 20000')
    parser.add_argument('--seed', type=int, default=20261126, help='Seed for recovery analyses')
    parser.add_argument('--diversity-seed', type=int, default=20261201, help='Seed for the diversity analysis')
    parser.add_argument('--max-stage', type=int, help='Cap the report, e.g. --max-stage 7')
    parser.add_argument('--require-stage', help='Require a complete evaluation at this stage, e.g. C8')
    parser.add_argument('--stage-run', action='append', default=[], metavar='Cn=PATH',
                        help='Select an explicit C7+ run if more than one valid run exists or its name differs')
    parser.add_argument('--max-step-gap', type=int, default=25000, help='Maximum optimiser-step difference for a matched pair')
    parser.add_argument('--baseline-dir', type=Path, help='Compare historical point estimates and available input hashes')
    parser.add_argument('--check-only', action='store_true', help='Validate input completeness and data, write nothing')
    parser.add_argument('--no-figures', action='store_true', help='Generate tables, provenance and shortlist only')
    parser.add_argument('--formats', nargs='+', choices=('pdf', 'svg', 'png'), default=FORMATS,
                        help='Figure file formats, e.g. --formats pdf')
    parser.add_argument('--seed-policy', choices=('warn', 'error'), default='warn',
                        help='How to treat mismatched seeds across paired outcomes')
    args = parser.parse_args()
    if args.bootstrap < 2000 or (args.max_stage is not None and args.max_stage < 2):
        parser.error('Use at least 2000 bootstrap draws and a maximum stage of C2 or later.')
    if args.max_step_gap < 0:
        parser.error('--max-step-gap must be nonnegative')
    if args.require_stage and not STAGE_RE.fullmatch(args.require_stage):
        parser.error('--require-stage expects a stage such as C8')
    FORMATS = tuple(dict.fromkeys(args.formats))
    root = args.root.expanduser().resolve()
    if not (root / 'logs' / 'experimental_comparisons').is_dir():
        parser.error(f'Missing logs/experimental_comparisons/ under {root}')
    stages, paths, omitted = discover(root, args.max_stage, stage_overrides(args.stage_run, root, parser))
    for message in omitted:
        print(f'EXCLUDED: {message}', flush=True)
    if args.require_stage and args.require_stage not in stages:
        fail(f'{args.require_stage} is not part of the completed sequence C1–{stages[-1]}.')
    latest = stages[-1]
    out = (args.out or root / 'reports' / f'ChefNMR_C1_{latest}_reports').expanduser().resolve()
    if not args.check_only and out.exists():
        fail(f'Output directory already exists; give a new --out path: {out}')
    print(f'Detected completed matched evaluations C1–{latest}. Verifying candidates…', flush=True)

    checkpoints = read_checkpoint_metadata(stages, paths, args.max_step_gap)
    cubes, ids, manifest, target_diversity = collect(stages, paths, False, args.seed_policy)
    verify_aggregates(stages, paths, cubes, checkpoints)
    baseline = args.baseline_dir.expanduser().resolve() if args.baseline_dir else None
    default_baseline = root / 'reports' / 'experimental_C1_C6_FINAL_20261126'
    if baseline is None and (default_baseline / 'input_manifest.csv').is_file():
        baseline = default_baseline
    hashes = verify_baseline_hashes(manifest, baseline) if baseline else 0
    if args.check_only:
        if baseline:
            quick, _ = statistics(stages, cubes, 64, args.seed)
            regression_compare(quick, baseline, stages)
        print(f'PASS C1–{latest}; {len(manifest)} candidate files, {hashes} archived hash checks; no outputs written.')
        return 0

    print('Calculating paired recovery and diversity intervals…', flush=True)
    output, training_family = statistics(stages, cubes, args.bootstrap, args.seed)
    baseline_checks = regression_compare(output, baseline, stages) if baseline else []
    absolute = output['absolute_metrics.csv']
    for field, column in (('global_step', 'optimizer_step'), ('epoch', 'epoch')):
        absolute[column] = [checkpoints[stage][arm][field] for stage, arm in zip(absolute.stage, absolute.model)]
    verify_diversity_recovery(target_diversity, absolute)
    summary, guidance, interactions = diversity_statistics(target_diversity, stages, args.bootstrap, args.diversity_seed)
    names = {kind: f'ChefNMR_C1_{latest}_{kind}' for kind in ('FINAL', 'PUBLICATION', 'DIVERSITY')}

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{out.name}-', dir=out.parent) as work:
        release = Path(work) / 'release'
        folders = {kind: release / name for kind, name in names.items()}
        for folder in folders.values():
            folder.mkdir(parents=True)
        final, publication, diversity = (folders[k] for k in ('FINAL', 'PUBLICATION', 'DIVERSITY'))
        for name, table in output.items():
            table.to_csv(final / name, index=False, float_format='%.12g')
        for name, table in {
            'per_molecule_diversity': target_diversity, 'diversity_summary': summary,
            'guidance_contrasts': guidance, 'augmentation_guidance_interactions': interactions,
        }.items():
            table.to_csv(diversity / f'{name}.csv', index=False, float_format='%.12g')
        write_report_metadata(final, diversity, stages, ids, checkpoints, omitted, args,
                              manifest, baseline_checks, hashes, training_family, guidance)
        if not args.no_figures:
            print(f'Rendering {", ".join(FORMATS)} figures…', flush=True)
            final_figures(stages, output, final)
            publication_figures(output, final, publication)
            thesis_recovery_figures(absolute, stages, publication)
            diversity_figures(summary, guidance, stages, diversity)
            thesis_guidance_figure(summary, guidance, stages, diversity)
        write_thesis_shortlist(release, names, stages, output, guidance, checkpoints, omitted, not args.no_figures)
        if out.exists():
            fail(f'Another run created the destination: {out}')
        release.rename(out)
    print(f'PASS C1–{latest}. Start with {out / "THESIS_FIGURE_SHORTLIST.txt"}')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        sys.exit(2)
