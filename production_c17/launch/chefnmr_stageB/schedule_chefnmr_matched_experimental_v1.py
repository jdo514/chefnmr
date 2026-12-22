#!/usr/bin/env python3
"""Conditionally submit matched ChefNMR experimental benchmark DAGs.

Install at: ~/spec2mol-chefnmr/launch/chefnmr_stageB/
Uses the existing checkpoint watcher; does not edit/train the models.

Read-only check:
  ./venv/bin/python launch/chefnmr_stageB/schedule_chefnmr_matched_experimental_v1.py --once

Start automatic scheduling in a tmux session with --watch --submit (example in guide).
Each target is submitted at most once, only AFTER watcher has locked its reference
counterpart and the preceding benchmark has a verified finished.json marker.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / 'venv/bin/python'
LAUNCHER = ROOT / 'launch/chefnmr_stageB/chefnmr_experimental_benchmark_sequential.py'
MANIFEST = ROOT / 'logs/comparison_checkpoints/comparison_manifest.json'
RUNS = ROOT / 'logs/experimental_comparisons'
SCHED = ROOT / 'logs/comparison_checkpoints/experimental_scheduler'
C1_RUN = RUNS / 'aug723_ref728_experimental_full_v1'
EXCLUDED_NODE = 'compute-1.bmrb.io'
TARGETS = (
    ('segment_02', 1406, 1_422_156, ROOT / 'logs/extended_augmented_disjoint_staged_v34_20261030/segment_02/last.ckpt'),
    ('segment_03', 1984, 1_997_844, ROOT / 'logs/extended_augmented_disjoint_staged_v34_20261030/segment_03/last.ckpt'),
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def emit(message: str) -> None:
    print(f'[{now()}] {message}', flush=True)


def require_file(path: Path) -> None:
    if not path.is_file() or not path.stat().st_size:
        raise RuntimeError(f'Required file missing or empty: {path}')


def read_plan() -> dict:
    require_file(MANIFEST)
    d = json.loads(MANIFEST.read_text())
    if not isinstance(d.get('targets'), dict):
        raise RuntimeError('Watcher manifest missing targets mapping; refusing to guess schema')
    return d


def get_ready_target(target: tuple, manifest: dict) -> tuple[dict | None, str]:
    segment, aug_epoch, expected_step, aug_path = target
    item = manifest['targets'].get(segment)
    if not isinstance(item, dict):
        return None, f'{segment}: watcher target not yet registered'
    observed_target = int(item.get('target_optimizer_step', -1))
    if observed_target != expected_step:
        raise RuntimeError(f'{segment}: watcher target step changed: {observed_target} != {expected_step}')
    if not item.get('locked'):
        ref = item.get('reference') or {}
        return None, f'{segment}: waiting for locked reference checkpoint; saved_gap={ref.get("gap_steps", "none")}'
    ref = item.get('reference')
    if not isinstance(ref, dict):
        raise RuntimeError(f'{segment}: locked target has no reference record')
    for key in ('checkpoint', 'step', 'epoch'):
        if key not in ref:
            raise RuntimeError(f'{segment}: locked reference missing {key!r}')
    step, epoch = int(ref['step']), int(ref['epoch'])
    gap = abs(step - expected_step)
    if ref.get('gap_steps') is not None and int(ref['gap_steps']) != gap:
        raise RuntimeError(f'{segment}: watcher recorded gap inconsistent with steps')
    if gap > 30_000:
        raise RuntimeError(f'{segment}: matched reference gap={gap} exceeds 30,000 steps; manual review required')
    ref_path = Path(ref['checkpoint']).expanduser()
    if not ref_path.is_absolute():
        ref_path = ROOT / ref_path
    ref_path = ref_path.resolve()
    aug_path = aug_path.resolve()
    # Use the finalized augmented segment and lockfile-managed reference snapshot.
    for path in (ref_path, aug_path):
        require_file(path)
        if path.stat().st_size < 100_000_000:
            raise RuntimeError(f'Checkpoint unexpectedly small: {path}')
        if time.time() - path.stat().st_mtime < 180:
            return None, f'{segment}: waiting 3 minutes for checkpoint file stability'
    label = f'aug{aug_epoch}_ref{epoch}_step{step}_experimental_full_v1'
    return dict(segment=segment, aug_epoch=aug_epoch, target_step=expected_step,
                aug_path=str(aug_path), reference_epoch=epoch, reference_step=step,
                gap=gap, reference_path=str(ref_path), label=label,
                run_dir=RUNS / label), f'{segment}: LOCKED reference epoch={epoch} step={step} gap={gap}'


def is_complete(run: Path) -> bool:
    return (run / 'comparison/finished.json').is_file()


def verify_launcher_and_data() -> None:
    require_file(PYTHON)
    require_file(LAUNCHER)
    source = LAUNCHER.read_text()
    # Recovery from November 7 adapted the real evaluator output schema.
    if "rglob('summary.csv')" not in source or "'valid_candidate_fraction'" not in source:
        raise RuntimeError('Benchmark launcher is missing the verified summary.csv / '
                           'valid_candidate_fraction adapter; fix before generating new campaigns')
    for path in (
        ROOT / 'data/external_evaluation/specteach_chefnmr_graph_rebinned_v1/manifest.csv',
        ROOT / 'data/external_evaluation/bmrb100_chefnmr_full_v1/manifest.csv',
        ROOT / 'selections/benchmark_molecule_disjoint_v1/manifest.json',
    ):
        require_file(path)


def verify_prepared_run(run: Path, plan: dict) -> None:
    config_path = run / 'run_manifest.json'
    require_file(config_path)
    c = json.loads(config_path.read_text())
    if c.get('label') != plan['label']:
        raise RuntimeError(f'Unexpected campaign label in {config_path}')
    for model, ckpt in (('augmented', plan['aug_path']), ('reference', plan['reference_path'])):
        actual = str(Path(c['checkpoints'][model]['path']).resolve())
        if actual != ckpt:
            raise RuntimeError(f'{run}: wrong {model} checkpoint: {actual} != {ckpt}')
        expected_epoch = plan['aug_epoch'] if model == 'augmented' else plan['reference_epoch']
        expected_step = plan['target_step'] if model == 'augmented' else plan['reference_step']
        actual_epoch = int(c['checkpoints'][model]['epoch'])
        actual_step = int(c['checkpoints'][model]['global_step'])
        if (actual_epoch, actual_step) != (expected_epoch, expected_step):
            raise RuntimeError(f'{run}: {model} checkpoint epoch/step metadata mismatch: '
                               f'{(actual_epoch, actual_step)} != {(expected_epoch, expected_step)}')
    params = c.get('parameters', {})
    if (int(params.get('seed', -1)) != 42 or int(params.get('candidates', -1)) != 10 or
            int(params.get('steps', -1)) != 50 or
            sorted(params.get('modes', [])) != ['experimental', 'zero'] or
            sorted(float(x) for x in params.get('guidance', [])) != [0.0, 2.0] or
            int(params.get('max_parallel', -1)) != 1):
        raise RuntimeError(f'{run}: benchmark parameters do not match frozen plan')
    if set(c.get('datasets', {})) != {'bmrb100', 'specteach'} or len(c.get('jobs', [])) != 8:
        raise RuntimeError(f'{run}: expected exactly eight jobs covering both datasets')
    if int(c['datasets']['bmrb100']['n_molecules']) != 79 or int(c['datasets']['specteach']['n_molecules']) != 213:
        raise RuntimeError(f'{run}: unexpected prepared dataset molecule counts')
    if c['script_hashes']['launcher_sha256'] != checksum(LAUNCHER):
        raise RuntimeError(f'{run}: launcher SHA256 differs from run manifest; refusing to submit')


def checksum(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2 ** 20), b''):
            h.update(chunk)
    return h.hexdigest()


def exclude_bad_gpu_node(run: Path) -> None:
    jobs_dir = run / 'jobs'
    jobs = sorted(jobs_dir.glob('*.sub'))
    gpu_jobs = [p for p in jobs if re.search(r'(?mi)^\s*request_gpus\s*=\s*1\s*$', p.read_text())]
    if len(gpu_jobs) != 8:
        raise RuntimeError(f'{run}: expected exactly 8 single-GPU .sub files, found {len(gpu_jobs)}')
    rule = f'requirements = (TARGET.Machine =!= "{EXCLUDED_NODE}")'
    # Validate all files before altering any.
    replacements = {}
    for p in gpu_jobs:
        src = p.read_text()
        if rule in src:
            continue
        if re.search(r'(?mi)^\s*requirements\s*=', src):
            raise RuntimeError(f'{p}: preexisting requirements; manual review required')
        matches = list(re.finditer(r'(?mi)^queue\s+1\s*$', src))
        if len(matches) != 1:
            raise RuntimeError(f'{p}: expected exactly one queue 1 directive')
        m = matches[0]
        replacements[p] = src[:m.start()] + rule + '\n' + src[m.start():]
    for path, new_src in replacements.items():
        path.write_text(new_src)
    for p in gpu_jobs:
        if rule not in p.read_text():
            raise RuntimeError(f'Node exclusion not confirmed in {p}')
    emit(f'{run.name}: all eight GPU job files exclude {EXCLUDED_NODE}')


def execute(cmd: list[str]) -> None:
    emit('RUN ' + ' '.join(str(s) for s in cmd))
    proc = subprocess.run(cmd, cwd=ROOT, check=False)
    if proc.returncode:
        raise RuntimeError(f'Command failed with exit code {proc.returncode}')


def submit_plan(plan: dict) -> None:
    verify_launcher_and_data()
    run = plan['run_dir']
    if (run / 'submitted.json').exists():
        emit(f'{plan["label"]}: ALREADY_SUBMITTED; will not submit twice')
        return
    if (run / 'campaign.dag.dagman.log').exists():
        raise RuntimeError(f'{run}: DAG history exists but no submitted marker; manual review required')
    if not run.exists():
        cmd = [str(PYTHON), str(LAUNCHER), 'run',
               '--label', plan['label'], '--datasets', 'specteach,bmrb100',
               '--augmented', plan['aug_path'], '--reference', plan['reference_path'],
               '--specteach', 'data/external_evaluation/specteach_chefnmr_graph_rebinned_v1',
               '--bmrb', 'data/external_evaluation/bmrb100_chefnmr_full_v1',
               '--seed', '42', '--guidance', '0,2',
               '--candidates', '10', '--steps', '50',
               '--modes', 'experimental,zero', '--max-parallel', '1',
               '--prepare-only']
        execute(cmd)
    verify_prepared_run(run, plan)
    exclude_bad_gpu_node(run)
    provenance = {
        'schema': 'matched-experimental-schedule-v1',
        'scheduled_at_utc': now(),
        'watcher_manifest': str(MANIFEST),
        'watcher_manifest_sha256_at_submission': checksum(MANIFEST),
        'augmented_epoch': plan['aug_epoch'],
        'augmented_global_step': plan['target_step'],
        'augmented_checkpoint': plan['aug_path'],
        'reference_epoch': plan['reference_epoch'],
        'reference_global_step': plan['reference_step'],
        'reference_checkpoint': plan['reference_path'],
        'optimizer_step_gap': plan['gap'],
        'inference': {'datasets': ['specteach', 'bmrb100'], 'n_molecules': [213, 79],
                      'seed': 42, 'guidance': [0, 2], 'modes': ['experimental', 'zero'],
                      'candidates': 10, 'diffusion_steps': 50, 'atom_orders': 'shuffled'},
        'excluded_compute_node': EXCLUDED_NODE,
        'launcher_sha256': checksum(LAUNCHER),
        'submission': 'requires preceding comparison/finished.json',
    }
    sidecar = run / 'matched_schedule_provenance.json'
    temporary = run / '.matched_schedule_provenance.tmp'
    temporary.write_text(json.dumps(provenance, indent=2, sort_keys=True) + '\n')
    temporary.replace(sidecar)
    # Submit using the launcher's original auditable submission/marker routine.
    execute([str(PYTHON), str(LAUNCHER), 'submit', '--run-dir', str(run)])
    require_file(run / 'submitted.json')
    emit(f'{plan["label"]}: SUBMITTED SUCCESSFULLY; watch HTCondor and campaign.dag.dagman.out')


@contextmanager
def single_submit_lock():
    SCHED.mkdir(parents=True, exist_ok=True)
    with (SCHED / 'submit.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def tick(submit: bool) -> None:
    manifest = read_plan()
    ready = {}
    for t in TARGETS:
        k = t[0]
        plan, message = get_ready_target(t, manifest)
        emit(message)
        if plan:
            ready[k] = plan

    previous_run = C1_RUN
    for target in ('segment_02', 'segment_03'):
        plan = ready.get(target)
        if plan is None:
            emit(f'{target}: NOT READY, no submission')
            # C3 cannot progress until C2 checkpoint is both locked and compared.
            if target == 'segment_02':
                previous_run = None
            continue
        run = plan['run_dir']
        if (run / 'submitted.json').exists():
            emit(f'{target}: ALREADY SUBMITTED: {run.name}; '
                 f'comparison_complete={is_complete(run)}')
            previous_run = run
            continue
        if previous_run is None or not is_complete(previous_run):
            prior = str(previous_run) if previous_run else 'C2 pair / campaign'
            emit(f'{target}: READY but WAITING for prior completed benchmark: {prior}')
            if target == 'segment_02':
                previous_run = run
            continue
        if not submit:
            emit(f'{target}: READY TO SUBMIT, dry run only: {run.name}')
        else:
            submit_plan(plan)
        previous_run = run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--once', action='store_true', help='Check once (default)')
    group.add_argument('--watch', action='store_true', help='Poll indefinitely; run in tmux')
    ap.add_argument('--submit', action='store_true', help='Permit real DAG preparation/submission when ready')
    ap.add_argument('--interval', type=int, default=300, help='Watch poll interval in seconds (default 300)')
    args = ap.parse_args()
    if args.interval < 60:
        ap.error('--interval must be at least 60 seconds')
    emit(f'SCHEDULER START root={ROOT} mode={"submit" if args.submit else "dry-run"} '
         f'watch={args.watch}; C2 waits for C1 completion; C3 waits for C2 completion')
    while True:
        try:
            if args.submit:
                with single_submit_lock():
                    tick(submit=True)
            else:
                tick(submit=False)
        except Exception as exc:
            emit(f'SCHEDULER ERROR: {type(exc).__name__}: {exc}; no unchecked submission')
            if not args.watch:
                return 1
        if not args.watch:
            return 0
        time.sleep(args.interval)


if __name__ == '__main__':
    raise SystemExit(main())
