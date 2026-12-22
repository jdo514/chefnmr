#!/usr/bin/env python3
"""Expandable ChefNMR paired-checkpoint analysis: C1--Cn (2026-11-30).

A SOURCE-PRESERVING successor to the documented C1--C6 analysis contract.
It does not train, run inference, open large .ckpt files or submit HTCondor jobs.
It ingests *candidate-level* outputs, checks source completeness, keeps the
same molecule IDs together across checkpoints/arms/conditions in bootstrap
resamples, and calculates both training-stage and conditioning DiD.

The original Indium make_chefnmr_c1_c6_figures_v2.py source was not available
when this file was authored; this is an independent implementation of its
recorded statistical definitions, NOT a line-for-line patch. Use
--baseline-dir to REQUIRE numerical parity of C1--C6 point estimates before
accepting any extended outputs. See the companion README.

Run on Indium:
  ./venv/bin/python reports/make_chefnmr_c1_cn_figures_v3.py --root . \\
      --check-only --require-stage C7 \\
      --baseline-dir reports/experimental_C1_C6_FINAL_20261126
  ./venv/bin/python reports/make_chefnmr_c1_cn_figures_v3.py --root . \\
      --require-stage C7 --bootstrap 20000 \\
      --baseline-dir reports/experimental_C1_C6_FINAL_20261126 \\
      --out reports/experimental_C1_C7_FINAL_20261130

The --bootstrap 100000 option improves Bonferroni-tail Monte Carlo resolution.
Requires numpy, pandas, scipy and matplotlib in the existing ChefNMR venv.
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
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Avoid oversubscribing constrained compute/login-node environments.
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    if _v not in os.environ or _v == '':
        os.environ[_v] = '4'

import numpy as np
import pandas as pd
from scipy.stats import binomtest

DATASETS = ('bmrb100', 'specteach')
CFG = (0, 1, 2)
ARMS = ('augmented', 'reference')
MODES = ('experimental', 'zero')
METRICS = ('top1', 'oracle10', 'oracle5', 'first_tanimoto', 'best_tanimoto', 'valid_fraction')
PRIMARY = ('top1', 'oracle10')
EXPECTED_N = {'bmrb100': 79, 'specteach': 213}
CANDIDATES = 10
STEPS = 50
LEGACY_RUNS = {('C1', 'bmrb100', 0): 'aug723_ref728_experimental_full_v1',
 ('C1', 'bmrb100', 1): 'aug723_ref728_cfg1_added_20261110',
 ('C1', 'bmrb100', 2): 'aug723_ref728_experimental_full_v1',
 ('C1', 'specteach', 0): 'c1_specteach_c13_rebinned_20261111',
 ('C1', 'specteach', 1): 'c1_specteach_c13_rebinned_20261111',
 ('C1', 'specteach', 2): 'c1_specteach_c13_rebinned_20261111',
 ('C2', 'bmrb100', 0): 'aug1406_ref1423_experimental_full_v1',
 ('C2', 'bmrb100', 1): 'aug1406_ref1423_cfg1_added_20261110',
 ('C2', 'bmrb100', 2): 'aug1406_ref1423_experimental_full_v1',
 ('C2', 'specteach', 0): 'c2_specteach_c13_rebinned_20261111',
 ('C2', 'specteach', 1): 'c2_specteach_c13_rebinned_20261111',
 ('C2', 'specteach', 2): 'c2_specteach_c13_rebinned_20261111',
 ('C3', 'bmrb100', 0): 'aug1984_ref2006_step1998743_experimental_full_v1',
 ('C3', 'bmrb100', 1): 'c3_bmrb100_cfg1_completion_20261112',
 ('C3', 'bmrb100', 2): 'aug1984_ref2006_step1998743_experimental_full_v1',
 ('C3', 'specteach', 0): 'paired_c3_aug1984_ref2006_c13harmonized_cfg012_v2',
 ('C3', 'specteach', 1): 'paired_c3_aug1984_ref2006_c13harmonized_cfg012_v2',
 ('C3', 'specteach', 2): 'paired_c3_aug1984_ref2006_c13harmonized_cfg012_v2'}

# Historical names are not sufficient provenance for future stages. From C4
# onward, checkpoint identity must be established from run_manifest.json.
LEGACY_CHECKPOINTS = {
    'C1': {'augmented': (723, 741888), 'reference': (728, 725089)},
    'C2': {'augmented': (1406, 1422156), 'reference': (1423, 1417756)},
    'C3': {'augmented': (1984, 1997844), 'reference': (2006, 1998743)},
}
RUN_RE = re.compile(r'^paired_c(\d+)_.*c13harmonized_cfg012_v\d+$')
STAGE_RE = re.compile(r'^C([1-9]\d*)$')
REQUIRED_COLUMNS = {'molecule_id', 'condition', 'candidate', 'exact_graph_match',
                    'valid_full', 'tanimoto', 'target_canonical'}


def fail(message: str):
    raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def done(run: Path) -> bool:
    p = run / 'comparison' / 'finished.json'
    if not p.is_file():
        return False
    try:
        data = json.loads(p.read_text())
        return isinstance(data, dict) and bool(data)
    except (ValueError, OSError):
        return False


def select_automatic_runs(root: Path):
    runs = defaultdict(list)
    for p in sorted((root / 'logs' / 'experimental_comparisons').glob('paired_c*')):
        m = RUN_RE.match(p.name)
        if m and int(m.group(1)) >= 4:
            runs[int(m.group(1))].append(p)
    result = {}
    omitted = []
    for k, paths in sorted(runs.items()):
        valid = [p for p in paths if done(p) and (p / 'run_manifest.json').is_file()]
        if len(valid) > 1:
            fail(f'C{k} has multiple completed harmonized runs; choose an unambiguous source: {valid}')
        if valid:
            result[k] = valid[0]
        else:
            omitted.append(f'C{k}: no completed 12-job harmonized comparison/manifest')
    return result, omitted


def discover(root: Path, max_stage: int | None):
    new, omitted = select_automatic_runs(root)
    stages = []
    for i in range(1, max(max(new, default=3), 3) + 1):
        if max_stage is not None and i > max_stage:
            break
        stage = f'C{i}'
        if i < 4:
            needed = []
            for ds in DATASETS:
                for cfg in CFG:
                    source = LEGACY_RUNS[(stage, ds, cfg)]
                    for arm in ARMS:
                        p = root / 'logs' / 'experimental_comparisons' / source / 'results' / f'{ds}_{arm}_cfg{cfg}' / 'candidates.csv'
                        if not p.is_file():
                            needed.append(str(p))
            if needed:
                fail(f'Missing historical C{i} candidates; cannot form the complete series. First: {needed[0]}')
        elif i not in new:
            if any(n > i for n in new):
                fail(f'C{i} missing/incomplete but later stages exist: refusing non-contiguous primary analysis')
            break
        stages.append(stage)
    if len(stages) < 3:
        fail('Need at least C1--C3 complete stages for adjacent and first-to-last DiD')
    paths = {}
    for stage in stages:
        n = int(stage[1:])
        for ds in DATASETS:
            for cfg in CFG:
                if n < 4:
                    name = LEGACY_RUNS[(stage, ds, cfg)]
                    run = root / 'logs' / 'experimental_comparisons' / name
                else:
                    run = new[n]
                paths[(stage, ds, cfg)] = run
    return stages, paths, omitted


def read_checkpoint_metadata(stages, paths, max_gap: int):
    records = {}
    for stage in stages:
        if stage in LEGACY_CHECKPOINTS:
            records[stage] = {
                arm: {'epoch': int(ep), 'global_step': int(step), 'sha256': None}
                for arm, (ep, step) in LEGACY_CHECKPOINTS[stage].items()
            }
            continue
        run = paths[(stage, DATASETS[0], 0)]
        info = json.loads((run / 'run_manifest.json').read_text())
        if 'checkpoints' not in info:
            fail(f'{stage} run manifest missing checkpoints: {run}')
        cp = {}
        for arm in ARMS:
            c = info['checkpoints'].get(arm, {})
            if not isinstance(c.get('epoch'), int) or not isinstance(c.get('global_step'), int):
                fail(f'{stage} {arm}: missing epoch/global_step in run manifest')
            if int(c.get('size', 0)) < 100000000:
                fail(f'{stage} {arm}: suspicious archived checkpoint size')
            cp[arm] = {'epoch': c['epoch'], 'global_step': c['global_step'],
                       'path': c.get('path'), 'size': c.get('size'),
                       'sha256': c.get('sha256')}
        gap = abs(cp['augmented']['global_step'] - cp['reference']['global_step'])
        if gap > max_gap:
            fail(f'{stage}: checkpoint step gap {gap:,} exceeds tolerance {max_gap:,}')
        info_done = json.loads((run / 'comparison' / 'finished.json').read_text())
        if info_done.get('n_jobs') != 12 or info_done.get('comparison_rows') != 72:
            fail(f'{stage}: expected 12 completed jobs and 72 comparison rows: {info_done}')
        records[stage] = cp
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
            if 'seed' in g:
                s = set(g['seed'])
                if len(s) == 1 and next(iter(s)):
                    seeds[(mode, mid)] = next(iter(s))
                elif seed_policy == 'error':
                    fail(f'{path}: inconsistent seeds for molecule {mid}')
            m = g['exact_num'].to_numpy(dtype=float)
            t = g['tanimoto_num'].to_numpy(dtype=float)
            v = g['valid_num'].to_numpy(dtype=float)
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
    return outcomes, target_by_id, seeds, meta


def collect(stages, paths, allow_nonstandard_n, seed_policy):
    # Per-dataset: matrix (K,CFG,ARM,MODE,METRIC,N) and sorted molecule IDs.
    cubes, ids_by_ds, manifest = {}, {}, []
    identities = {}
    seed_reference = {}
    for ds in DATASETS:
        stage_outputs = {}
        for stage in stages:
            for cfg in CFG:
                for arm in ARMS:
                    p = paths[(stage, ds, cfg)] / 'results' / f'{ds}_{arm}_cfg{cfg}' / 'candidates.csv'
                    if not p.is_file():
                        fail(f'Missing candidate export: {p}')
                    outcomes, targets, seeds, meta = load_candidates(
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
                                print('WARNING:', msg, file=sys.stderr)
                            seed_reference.setdefault(s_key, value)
                    stage_outputs[(stage, cfg, arm)] = outcomes
                    manifest.append(meta)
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
    return cubes, ids_by_ds, manifest


def _read_aggregates_if_any(stages, paths, cubes, atol=2e-6):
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
                    continue  # Legacy snapshots may not have aggregate tables.
                if p not in cache:
                    cache[p] = pd.read_csv(p)
                df = cache[p]
                cols = {'dataset','model','guidance','condition','n_molecules',
                        'top1_exact','oracle_top10','oracle_top5','first_tanimoto',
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
            fail(f'Baseline missing {filename}: {path}')
        old=pd.read_csv(path)
        new=output[filename]
        overlap=set(old.get('stage',pd.Series(dtype=str)).dropna()) & set(stages) if 'stage' in keys else set(stages)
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
    for ext in ('.pdf','.svg','.png'):
        fig.savefig(out/(stem+ext),dpi=170,bbox_inches='tight')
    import matplotlib.pyplot as plt
    plt.close(fig)


def figures(stages, dfs, out):
    # No fixed C1--C6 title/legend or stage palette; layout adapts to K.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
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
    adj=[(stages[i],stages[i+1]) for i in range(K-1)]+[(stages[0],stages[-1])]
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


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,default=None)
    p.add_argument('--bootstrap',type=int,default=20000)
    p.add_argument('--seed',type=int,default=20261126)
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--no-figures',action='store_true',help='Write statistics only (useful for quick verification)')
    p.add_argument('--max-stage',type=int,default=None,help='Cap included stages, e.g. 7')
    p.add_argument('--require-stage',default=None,help='Fail if stage absent, e.g. C7')
    p.add_argument('--baseline-dir',type=Path,default=None,help='Archived C1--C6 output for numerical regression testing')
    p.add_argument('--seed-policy',choices=('warn','error','off'),default='warn')
    p.add_argument('--allow-nonstandard-n',action='store_true',help='ONLY FOR TESTING; do not use for thesis')
    p.add_argument('--max-step-gap',type=int,default=25000)
    args=p.parse_args()
    if args.bootstrap<2000: p.error('--bootstrap must be >=2000')
    root=args.root.expanduser().resolve()
    if not (root/'logs'/'experimental_comparisons').is_dir():
        p.error('Expected ChefNMR repository root with logs/experimental_comparisons/')
    stages,paths,omitted=discover(root,args.max_stage)
    if args.require_stage and args.require_stage not in stages:
        p.error(f'Required {args.require_stage} is not a completed/verified stage: discovered {stages}')
    print('DISCOVERED:',', '.join(stages))
    for msg in omitted: print('OMITTED:',msg)
    cps=read_checkpoint_metadata(stages,paths,args.max_step_gap)
    cubes,ids,source_manifest=collect(stages,paths,args.allow_nonstandard_n,args.seed_policy)
    _read_aggregates_if_any(stages,paths,cubes)
    for stage in stages:
        print(f'{stage}: augmented step={cps[stage]["augmented"]["global_step"]:,}; '
              f'reference step={cps[stage]["reference"]["global_step"]:,}')
    print('DATA INTEGRITY PASS: complete candidate ranks; paired molecule sets; targets; six independently reconstructed metrics')
    if args.check_only:
        if args.baseline_dir:
            # Tiny internal resampling is used only to populate the schema for
            # regression. Its confidence intervals have no inferential meaning;
            # only deterministic molecule-level point estimates are compared.
            quick,_=statistics(stages,cubes,64,args.seed)
            checks=regression_compare(quick,args.baseline_dir.expanduser().resolve(),stages)
            print('BASELINE POINT ESTIMATE PARITY PASS:',json.dumps(checks))
        print('CHECK_ONLY — no outputs written; production bootstrap and figures not run')
        return 0
    if args.out is None:
        p.error('--out is required unless --check-only')
    out=args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        fail(f'Output directory is nonempty; refusing to overwrite: {out}')
    output,n_tests=statistics(stages,cubes,args.bootstrap,args.seed)
    baseline_checks=[]
    if args.baseline_dir:
        baseline_checks=regression_compare(output,args.baseline_dir.expanduser().resolve(),stages)
        print('BASELINE POINT ESTIMATE PARITY PASS:',json.dumps(baseline_checks))
    out.mkdir(parents=True,exist_ok=True)
    for filename,df in output.items():
        df.to_csv(out/filename,index=False,float_format='%.12g')
    pd.DataFrame(source_manifest).to_csv(out/'input_manifest.csv',index=False)
    metadata={
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'analysis_script_sha256':sha256(Path(__file__).resolve()),
        'stages':stages,'dataset_molecule_counts':{ds:len(ids[ds]) for ds in DATASETS},
        'checkpoints':cps,'bootstrap_resamples':args.bootstrap,'bootstrap_seed':args.seed,
        'bootstrap_unit':'molecule_id; resample matched outcomes across arms, conditions and checkpoints',
        'confidence_intervals':'percentile 95% molecule-paired; primary training-stage DiD Bonferroni',
        'primary_training_did_family_size':n_tests,
        'primary_did_contrasts':[[stages[i],stages[i+1]] for i in range(len(stages)-1)]+[[stages[0],stages[-1]]],
        'primary_metrics':list(PRIMARY),'all_metrics':list(METRICS),
        'zero_mode':'both spectral inputs zero; not a naturally missing spectrum condition',
        'arm_history':'one observed training trajectory per arm; checkpoint differences do not establish causal training-time effects',
        'source_manifest_sha256':sha256(out/'input_manifest.csv'),
        'baseline_parity_checks':baseline_checks,
        'note':'Independent reimplementation of documented C1--C6 methodology, not a source-level modification of v2.',
        'excluded_incomplete_runs':omitted
    }
    (out/'analysis_manifest.json').write_text(json.dumps(metadata,indent=2,default=str)+'\n')
    if not args.no_figures:
        figures(stages,output,out)
    txt=[f'# ChefNMR paired evaluation C1–{stages[-1]}', '',
         f'Included {len(stages)} checkpoints; paired candidate-level input verified on '+
         ', '.join(f'{ds} (n={len(ids[ds])})' for ds in DATASETS)+'.',
         f'{args.bootstrap:,} molecule-paired bootstrap resamples, shared across every arm, condition and stage.',
         f'{n_tests} primary training-stage DiD tests: adjacent transitions and C1→{stages[-1]}; '
         'Top-1 and Oracle Top-10, both datasets, CFG0/1/2.',
         'Bonferroni 1−0.05/M intervals belong to this dated analysis family, not previous snapshots.',
         'Training-stage DiD = (augmented − reference) at later stage minus earlier stage.',
         'Conditioning DiD = (augmented − reference) with supplied spectra minus (augmented − reference) with zero spectra.',
         'Confidence intervals estimate variability across benchmark molecules, not independent model trainings.',
         'In "experimental" evaluator mode, SpecTeach and BMRB100 input provenance must be documented independently.',
         'Top-1 means first sampled candidate; Oracle Top-10 is ground-truth-aware inclusion among 10 candidates.',
         'Molecule-level matches ignore stereochemistry, as in the historical evaluator.',
         'Source/epoch/step metadata and SHA-256 of each candidate CSV in input_manifest.csv and analysis_manifest.json.',
         'No training, inference, checkpoint, or archived result files modified.',
         '', '## Figure inventory',
         'Fig01: per-stage supplied-spectrum accuracy; Fig02: Top-1/Top-10 progression;',
         'Fig03: augmentation effect with paired CI; Fig04: six metrics per arm;',
         'Fig05: training-stage DiD; Fig06: conditioning DiD.',
         '',f'Historical baseline numerical parity: {len(baseline_checks)} tables checked.' if baseline_checks else
         'WARNING: No historical baseline regression was performed; require --baseline-dir before thesis publication.']
    (out/'RESULTS_and_methods.md').write_text('\n'.join(txt)+'\n')
    print(f'PASS: {len(stages)} stages; {n_tests} primary training DiDs; both conditioning and training-stage DiDs')
    print('OUTPUT:',out)
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,RuntimeError,OSError,KeyError) as e:
        print('FAIL:',e,file=sys.stderr)
        sys.exit(2)
