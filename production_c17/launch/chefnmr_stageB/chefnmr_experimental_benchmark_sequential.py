#!/usr/bin/env python3
r"""Reproducible ChefNMR experimental comparison, managed end-to-end by HTCondor.

Requires the existing repository evaluator and seeded adapter; no new model or
spectrum-conversion implementation is introduced.

Examples (run on indium from ~/spec2mol-chefnmr):

  # Both full benchmarks (requires a separately prepared full BMRB100 directory):
  ./venv/bin/python launch/chefnmr_stageB/chefnmr_experimental_benchmark.py run \
    --label aug0723_vs_ref0728 \
    --augmented logs/extended_augmented_disjoint_staged_v34_20261030/segment_01/last.ckpt \
    --reference logs/stageA_matched_comparison_v1/checkpoints/reference_epoch0728_step725089.ckpt \
    --bmrb data/external_evaluation/bmrb100_chefnmr_full_v1

  # SpecTeach can run immediately, without falsely claiming full BMRB100:
  ./venv/bin/python launch/chefnmr_stageB/chefnmr_experimental_benchmark.py run \
    --label aug0723_vs_ref0728_specteach \
    --datasets specteach \
    --augmented logs/extended_augmented_disjoint_staged_v34_20261030/segment_01/last.ckpt \
    --reference logs/stageA_matched_comparison_v1/checkpoints/reference_epoch0728_step725089.ckpt

  ./venv/bin/python launch/chefnmr_stageB/chefnmr_experimental_benchmark.py status \
    --run-dir logs/experimental_comparisons/aug0723_vs_ref0728_specteach

By default, all augmented-model evaluations must complete successfully before
any reference-only evaluation starts. A DAG final CPU job aggregates
stageA_summary.csv after every GPU node succeeds.
Permanent job failures leave DAGMan rescue files and do not generate a misleading
comparison. Default CUDA preflight failures alone are retryable (exit status 86).

Important scientific scope: benchmark_molecule_disjoint_v1 excludes exact
molecular identities from training (not scaffolds). It is already confirmed
that earlier training IDs are a subset of this selection. This tool checks
that its frozen overlap-audit metadata still reports zero exact overlaps.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import traceback

SCHEMA_VERSION = 1
METRICS = (
    'top1_exact', 'oracle_top5', 'oracle_top10',
    'valid_fraction', 'first_tanimoto', 'best_tanimoto',
)
SOURCE_FILES = ('manifest.csv', 'spectra/h1_10000.npy',
                'spectra/c13_80.npy', 'spectra/condition_10080.npy')
DEFAULT_SCHEdd = 'condor-ap-lts.nmrbox.org'


def absolute(base: Path, filename: str | Path) -> Path:
    p = Path(filename).expanduser()
    return (p if p.is_absolute() else base / p).resolve()


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix='.tmp_',
                                     suffix='.json', delete=False) as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write('\n')
        tmp = Path(f.name)
    tmp.replace(path)


def checksum(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def quick_fingerprint(path: Path) -> dict:
    st = path.stat()
    return {'path': str(path), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f'Missing or empty file: {path}')


def verify_split(base: Path) -> dict:
    directory = base / 'selections/benchmark_molecule_disjoint_v1'
    audit_path = directory / 'audit.json'
    manifest_path = directory / 'manifest.json'
    require_file(audit_path)
    require_file(manifest_path)
    audit = json.loads(audit_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('selection_name') != 'benchmark_molecule_disjoint_v1':
        raise RuntimeError('Unexpected benchmark selection')
    if 'scaffold-overlap-allowed' not in manifest.get('definition', ''):
        raise RuntimeError('Selection is not the expected molecule-disjoint/scaffold-allowed split')
    for key in ('benchmark_exact_structure_overlap_train',
                'benchmark_exact_structure_overlap_val',
                'previously_trained_validation_overlap'):
        if audit.get('audit', {}).get(key) != 0 or manifest.get('audit', {}).get(key) != 0:
            raise RuntimeError(f'Split audit does not prove {key}=0')
    if manifest.get('previous_training_molecules') != 95202:
        raise RuntimeError('Unexpected historical training selection; verify provenance')
    if manifest.get('train_molecules') != 127481:
        raise RuntimeError('Unexpected benchmark training selection')
    for key in ('train', 'val'):
        file_path = directory / (key + '.npy')
        expected_sha = manifest.get('split_file_sha256', {}).get(key)
        if not expected_sha or checksum(file_path) != expected_sha:
            raise RuntimeError(f'Selection hash differs from frozen manifest: {key}')
    if manifest.get('benchmarks', {}).get('BMRB100', {}).get('rows') != 100:
        raise RuntimeError('Original BMRB100 benchmark audit not for full 100')
    if manifest.get('benchmarks', {}).get('SpecTeach', {}).get('rows') != 238:
        raise RuntimeError('Original SpecTeach benchmark audit not for full 238')
    return {'manifest': str(manifest_path), 'manifest_sha256': checksum(manifest_path),
            'audit_sha256': checksum(audit_path), 'identity_rule': manifest.get('identity_rule'),
            'train_molecules': manifest['train_molecules'],
            'validation_molecules': manifest['validation_molecules'],
            'exact_overlap_train': 0, 'exact_overlap_val': 0}


def validate_dataset(name: str, directory: Path) -> dict:
    import numpy as np
    if not directory.is_dir():
        raise RuntimeError(f'{name}: prepared dataset missing: {directory}')
    for file in SOURCE_FILES:
        require_file(directory / file)
    with (directory / 'manifest.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows or 'dataset_id' not in (reader.fieldnames or []):
        raise RuntimeError(f'{name}: missing dataset_id column/rows')
    n = len(rows)
    if len({r['dataset_id'] for r in rows}) != n:
        raise RuntimeError(f'{name}: duplicated dataset_id')
    min_n = 200 if name == 'specteach' else 70
    if n < min_n:
        raise RuntimeError(
            f'{name}: only {n} molecules; expected >= {min_n} compatible '
            f'molecules for a FULL benchmark. The 20-molecule BMRB pilot '
            f'must not be mislabeled as full. Specify --datasets specteach '
            f'to run SpecTeach independently while full BMRB100 is prepared.')
    if name == 'specteach' and n != 213:
        raise RuntimeError(f'SpecTeach prepared manifest has {n}, expected 213; audit before proceeding')
    for row in rows:
        rel = row.get('reference_structure') or row.get('structure_file')
        if not rel:
            raise RuntimeError(f'{name}: missing reference structure path for {row["dataset_id"]}')
        structure = (directory / rel).resolve()
        if not structure.is_relative_to(directory):
            raise RuntimeError(f'{name}: reference structure points outside prepared dataset: {rel}')
        require_file(structure)
    shapes = {'h1_10000.npy': 10000, 'c13_80.npy': 80,
              'condition_10080.npy': 10080}
    for filename, width in shapes.items():
        array = np.load(directory / 'spectra' / filename, mmap_mode='r', allow_pickle=False)
        if array.shape != (n, width) or array.dtype.kind not in 'f':
            raise RuntimeError(f'{name}: incorrect {filename}: {array.shape}, {array.dtype}')
    fingerprints = {}
    for fn in SOURCE_FILES:
        fingerprints[fn] = checksum(directory / fn)
    for row in rows:
        rel = row.get('reference_structure') or row.get('structure_file')
        fingerprints[rel] = checksum(directory / rel)
    return {'name': name, 'directory': str(directory), 'n_molecules': n,
            'file_sha256': fingerprints, 'ids_first': rows[0]['dataset_id'],
            'ids_last': rows[-1]['dataset_id']}


def inspect_ckpt(path: Path, include_sha256: bool) -> dict:
    require_file(path)
    if path.stat().st_size < 100_000_000:
        raise RuntimeError(f'Checkpoint unexpectedly small: {path}')
    import torch
    # No full weight allocation; use only own/trusted PyTorch Lightning checkpoints.
    c = torch.load(path, map_location='meta', mmap=True, weights_only=False)
    if 'epoch' not in c or 'global_step' not in c:
        raise RuntimeError(f'Checkpoint lacks epoch/global_step: {path}')
    info = quick_fingerprint(path)
    info['epoch'] = int(c['epoch'])
    info['global_step'] = int(c['global_step'])
    if include_sha256:
        info['sha256'] = checksum(path)
    del c
    return info


def check_fingerprint(info: dict, strong: bool = False) -> None:
    path = Path(info['path'])
    require_file(path)
    now = quick_fingerprint(path)
    if now['size'] != info['size'] or now['mtime_ns'] != info['mtime_ns']:
        raise RuntimeError(f'Frozen checkpoint changed since run preparation: {path}')
    if strong and info.get('sha256') and checksum(path) != info['sha256']:
        raise RuntimeError(f'Frozen checkpoint SHA256 mismatch: {path}')


def write_executable(path: Path, command: list[str]) -> None:
    path.write_text('#!/usr/bin/env bash\nset -euo pipefail\nexec ' +
                    ' '.join(shlex.quote(s) for s in command) + '\n')
    path.chmod(0o750)


def sub_file(path: Path, sh_script: Path, root: Path, gpu: bool,
             max_runtime: int = 172800) -> None:
    settings = [
        'universe = vanilla',
        'executable = /bin/bash',
        f'arguments = {sh_script}',
        f'initialdir = {root}',
        'request_cpus = 4' if gpu else 'request_cpus = 1',
        'request_memory = 16GB' if gpu else 'request_memory = 2GB',
        'request_disk = 8GB' if gpu else 'request_disk = 2GB',
    ]
    if gpu:
        settings.extend(['request_gpus = 1', 'gpus_minimum_memory = 38000'])
    settings.extend([
        '+Production = True',
        f'+MaxRuntime = {max_runtime}',
        'should_transfer_files = NO',
        'transfer_executable = FALSE',
        f'log = {path.with_suffix(".log")}',
        f'output = {path.with_suffix(".out")}',
        f'error = {path.with_suffix(".err")}',
        'queue 1',
    ])
    path.write_text('\n'.join(settings) + '\n')


def build(args) -> Path:
    base = absolute(Path.cwd(), args.base)
    if not (base / 'launch/chefnmr_stageA/run_structure_identification_stageA.py').is_file():
        raise RuntimeError(f'Not the ChefNMR project base: {base}; use --base')
    py = base / 'venv/bin/python'
    evaluator = base / 'launch/chefnmr_stageA/run_structure_identification_stageA.py'
    wrapper = base / 'launch/chefnmr_shared_monitor_v1/run_seeded_stageA.py'
    require_file(py)
    require_file(evaluator)
    require_file(wrapper)
    split_info = verify_split(base)
    datasets = {}
    use = [s.strip() for s in args.datasets.split(',') if s.strip()]
    if not use or len(set(use)) != len(use) or not set(use) <= {'specteach','bmrb100'}:
        raise RuntimeError('--datasets must be bmrb100,specteach, specteach, or bmrb100')
    dirs = {'specteach': args.specteach, 'bmrb100': args.bmrb}
    for name in use:
        datasets[name] = validate_dataset(name, absolute(base, dirs[name]))
    ckpt = {
        'augmented': inspect_ckpt(absolute(base, args.augmented), args.hash_checkpoints),
        'reference': inspect_ckpt(absolute(base, args.reference), args.hash_checkpoints),
    }
    if ckpt['augmented']['path'] == ckpt['reference']['path']:
        raise RuntimeError('Both checkpoints point to the same file')
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    if not modes or set(modes) - {'experimental', 'zero'} or len(set(modes)) != len(modes):
        raise RuntimeError('--modes must be experimental,zero or a subset')
    if 'experimental' not in modes:
        raise RuntimeError('Experimental conditioning is required for this comparison')
    guidance = [float(v.strip()) for v in args.guidance.split(',') if v.strip()]
    if not guidance or len(set(guidance)) != len(guidance):
        raise RuntimeError('Supply unique CFG guidance settings')
    for g in guidance:
        if not 0 <= g <= 10:
            raise RuntimeError('Unexpected guidance value')
    if args.seed < 0 or args.candidates <= 0 or args.steps <= 0:
        raise RuntimeError('Invalid inference arguments')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,70}', args.label):
        raise RuntimeError('Label must use only letters, digits, underscore, dot, hyphen')
    output_root = absolute(base, args.output_root)
    run_dir = output_root / args.label
    if run_dir.exists():
        raise RuntimeError(f'Run directory already exists; never overwrite completed/running runs: {run_dir}')
    run_dir.mkdir(parents=True)
    (run_dir / 'jobs').mkdir()
    runner_path = Path(__file__).resolve()
    base_script_hash = {'evaluator_sha256': checksum(evaluator),
                        'seed_wrapper_sha256': checksum(wrapper),
                        'launcher_sha256': checksum(runner_path)}
    jobs = []
    dag_lines = []
    for name in use:
        for g in guidance:
            gname = f'{g:g}'.replace('.', 'p')
            for model in ('augmented', 'reference'):
                key = f'{name}_{model}_cfg{gname}'
                checkpoint_name = f'{model}_epoch{ckpt[model]["epoch"]:04d}'
                result_dir = run_dir / 'results' / key
                job = {'key': key, 'dataset': name, 'guidance': g,
                       'model': model, 'checkpoint_name': checkpoint_name,
                       'output': str(result_dir)}
                jobs.append(job)
                command = [str(py), str(runner_path), 'worker',
                           '--run-dir', str(run_dir), '--job-key', key]
                runner = run_dir / 'jobs' / f'{key}.sh'
                sub = run_dir / 'jobs' / f'{key}.sub'
                write_executable(runner, command)
                sub_file(sub, runner, base, True, max_runtime=args.max_runtime)
                dag_lines.extend([f'JOB {key} {sub}', f'CATEGORY {key} gpu',
                                  f'RETRY {key} {args.retries} UNLESS-EXIT 20'])
    # Explicit two-stage model order: finish ALL augmented evaluations before
    # starting ANY reference-only evaluations. MAXJOBS gpu still limits GPU
    # resource use within each stage. This guarantees a deterministic phase
    # sequence without assuming any HTCondor job submission order.
    augmented_nodes = [j['key'] for j in jobs if j['model'] == 'augmented']
    reference_nodes = [j['key'] for j in jobs if j['model'] == 'reference']
    if not augmented_nodes or not reference_nodes:
        raise RuntimeError('Both model stages must contain at least one evaluation')
    dag_lines.append(
        f'PARENT {" ".join(augmented_nodes)} CHILD {" ".join(reference_nodes)}'
    )
    agg_sh = run_dir / 'jobs' / 'aggregate.sh'
    agg_sub = run_dir / 'jobs' / 'aggregate.sub'
    write_executable(agg_sh, [str(py), str(runner_path), 'aggregate',
                              '--run-dir', str(run_dir)])
    sub_file(agg_sub, agg_sh, base, False, max_runtime=3600)
    dag_lines.extend([f'JOB summary {agg_sub}',
                      f'PARENT {" ".join(j["key"] for j in jobs)} CHILD summary',
                      f'MAXJOBS gpu {args.max_parallel}'])
    (run_dir / 'campaign.dag').write_text('\n'.join(dag_lines) + '\n')
    config = {
        'schema_version': SCHEMA_VERSION,
        'execution_order': ['augmented_all_datasets', 'reference_all_datasets', 'aggregate'],
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label, 'base': str(base), 'python': str(py),
        'evaluator': str(evaluator), 'seed_wrapper': str(wrapper),
        'driver': str(runner_path), 'script_hashes': base_script_hash,
        'schedd': args.schedd, 'checkpoints': ckpt, 'split': split_info,
        'datasets': datasets, 'jobs': jobs,
        'parameters': {'seed': args.seed, 'guidance': guidance,
                       'candidates': args.candidates, 'steps': args.steps,
                       'modes': modes, 'atom_orders': 'shuffled',
                       'max_parallel': args.max_parallel, 'retries': args.retries},
        'interpretation_limits': [
            'This is an exact-molecule-disjoint, not scaffold-disjoint benchmark.',
            'Tautomer/protonation/salt equivalence is not exhaustively normalized.',
            'The two checkpoints differ in optimizer steps and early training history.',
            'BMRB100 informed earlier error calibration: it is not a wholly untouched test.',
            'Both checkpoints share the same prepared experimental spectra and RNG seed.',
        ],
    }
    atomic_json(run_dir / 'run_manifest.json', config)
    return run_dir


def require_unchanged(config: dict, strong_ckpt_hash=False) -> None:
    for name in ('augmented', 'reference'):
        check_fingerprint(config['checkpoints'][name], strong_ckpt_hash)
    for key, path in (('evaluator_sha256', config['evaluator']),
                      ('seed_wrapper_sha256', config['seed_wrapper']),
                      ('launcher_sha256', config['driver'])):
        if checksum(Path(path)) != config['script_hashes'][key]:
            raise RuntimeError(f'Code modified since prepared run: {path}')
    for name, ds in config['datasets'].items():
        directory = Path(ds['directory'])
        for rel, expected in ds['file_sha256'].items():
            if checksum(directory / rel) != expected:
                raise RuntimeError(f'Dataset changed after preparation: {name}/{rel}')


def gpu_preflight() -> None:
    import torch
    try:
        torch.cuda.init()
        if torch.cuda.device_count() != 1:
            raise RuntimeError(f'Expected 1 CUDA GPU, got {torch.cuda.device_count()}')
        tensor = torch.ones((16,), device='cuda:0')
        assert float(tensor.sum().item()) == 16.0
        torch.cuda.synchronize()
        print('CUDA_PREFLIGHT_PASS', torch.cuda.get_device_name(0), flush=True)
    except Exception as e:
        print(f'CUDA_PREFLIGHT_FAILED: {e}', file=sys.stderr, flush=True)
        raise SystemExit(86)  # DAG retries transient allocation/CUDA failures


def find_summary(folder: Path) -> Path:
    summaries = list(folder.rglob('summary.csv'))
    if len(summaries) != 1:
        summaries = list(folder.rglob('stageA_summary.csv'))
    if len(summaries) != 1:
        raise RuntimeError(f'Expected exactly one evaluator summary under {folder}; found {summaries}')
    return summaries[0]


def summary_rows(folder: Path, expected_dataset: str, expected_model: str,
                 expected_n: int, expected_modes: list[str]) -> list[dict]:
    path = find_summary(folder)
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        available = set(reader.fieldnames or [])
        if 'valid_candidate_fraction' in available:
            available.add('valid_fraction')
        if not set(['dataset', 'model', 'condition', 'atom_order', 'n_molecules', *METRICS]).issubset(available):
            raise RuntimeError(f'Unexpected evaluator summary schema in {path}: {reader.fieldnames}')
        rows = list(reader)
        for row in rows:
            if 'valid_fraction' not in row and 'valid_candidate_fraction' in row:
                row['valid_fraction'] = row['valid_candidate_fraction']
    if len(rows) != len(expected_modes):
        raise RuntimeError(f'Expected one row per conditioning mode {expected_modes}, got {len(rows)} rows in {path}')
    for row in rows:
        if (row['dataset'] != expected_dataset or row['model'] != expected_model or
                row['atom_order'] != 'shuffled'):
            raise RuntimeError(f'Unexpected evaluator identity fields in {path}: {row}')
        if int(row['n_molecules']) != expected_n:
            raise RuntimeError(f'Evaluation n_molecules={row["n_molecules"]} instead of full {expected_n}')
        for m in METRICS:
            value = float(row[m])
            if not (0 <= value <= 1):
                raise RuntimeError(f'Invalid metric {m}={value} in {path}')
    if set(row['condition'] for row in rows) != set(expected_modes):
        raise RuntimeError(f'Evaluator conditions {[r["condition"] for r in rows]} != {expected_modes}')
    return rows


def worker(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    config = json.loads((run_dir / 'run_manifest.json').read_text())
    job = next((j for j in config['jobs'] if j['key'] == args.job_key), None)
    if job is None:
        raise RuntimeError(f'Unknown job key: {args.job_key}')
    done = Path(job['output'] + '.done.json')
    if done.exists():
        summary_rows(Path(job['output']), job['dataset'], job['checkpoint_name'],
                     config['datasets'][job['dataset']]['n_molecules'], config['parameters']['modes'])
        print('VERIFIED_PREVIOUSLY_COMPLETED_JOB', job['key'], flush=True)
        return 0
    # A single bad GPU allocation should be retried before expensive model work.
    gpu_preflight()
    require_unchanged(config, strong_ckpt_hash=False)
    path = Path(job['output'])
    if path.is_dir() and any(path.iterdir()):
        # A failed/evicted previous attempt may have left partial predictions.
        # Preserve them for debugging but do not let the next attempt append to
        # or accidentally reuse an incomplete evaluator output.
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        target = path.with_name(path.name + '.incomplete_' + stamp)
        if target.exists():
            raise RuntimeError(f'Cannot archive incomplete previous attempt: {target}')
        path.rename(target)
        print('ARCHIVED_INCOMPLETE_ATTEMPT:', target, flush=True)
    path.mkdir(parents=True, exist_ok=True)
    model = job['model']
    cp = config['checkpoints'][model]['path']
    dataset = config['datasets'][job['dataset']]['directory']
    p = config['parameters']
    cmd = [config['python'], config['seed_wrapper'],
           '--seed', str(p['seed']), '--script', config['evaluator'],
           '--base', config['base'],
           '--checkpoint', f'{job["checkpoint_name"]}={cp}',
           '--dataset', f'{job["dataset"]}={dataset}',
           '--output', str(path), '--candidates', str(p['candidates']),
           '--steps', str(p['steps']), '--modes', ','.join(p['modes']),
           '--atom-orders', 'shuffled', '--guidance', str(job['guidance'])]
    env = dict(os.environ)
    env.update({'CHEFNMR_DIR': str(Path(config['base']) / 'chefnmr'),
                'WANDB_MODE': 'disabled', 'PYTHONUNBUFFERED': '1',
                'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4'})
    env['PYTHONPATH'] = env['CHEFNMR_DIR'] + os.pathsep + config['base'] + (
        os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    atomic_json(path / 'inference_command.json',
                {'argv': cmd, 'seed': p['seed'], 'job': job,
                 'started_utc': dt.datetime.now(dt.timezone.utc).isoformat()})
    print('BENCHMARK_COMMAND:', shlex.join(cmd), flush=True)
    # Reuse the evaluator's own input/model preflight. This runs automatically
    # inside the GPU allocation; no interactive user intervention is needed.
    preflight_cmd = cmd + ['--preflight']
    print('EVALUATOR_PREFLIGHT_BEGIN:', shlex.join(preflight_cmd), flush=True)
    preflight_status = subprocess.run(preflight_cmd, cwd=config['base'], env=env,
                                     check=False).returncode
    if preflight_status:
        print(f'EVALUATOR_PREFLIGHT_FAILED code={preflight_status}', file=sys.stderr)
        return 20
    print('EVALUATOR_PREFLIGHT_PASS', flush=True)
    status = subprocess.run(cmd, cwd=config['base'], env=env, check=False).returncode
    if status:
        print(f'EVALUATOR_FAILED code={status}', file=sys.stderr)
        return 20  # Fatal: no repeated long inference on unchanged code/data
    rows = summary_rows(path, job['dataset'], job['checkpoint_name'],
                        config['datasets'][job['dataset']]['n_molecules'], p['modes'])
    atomic_json(done, {'job': job, 'n_rows': len(rows),
                       'summary_csv': str(find_summary(path)),
                       'finished_utc': dt.datetime.now(dt.timezone.utc).isoformat()})
    print('BENCHMARK_JOB_PASS', job['key'], flush=True)
    return 0


def aggregate(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    config = json.loads((run_dir / 'run_manifest.json').read_text())
    allrows = []
    for job in config['jobs']:
        done = Path(job['output'] + '.done.json')
        require_file(done)
        rows = summary_rows(Path(job['output']), job['dataset'], job['checkpoint_name'],
                            config['datasets'][job['dataset']]['n_molecules'], config['parameters']['modes'])
        for row in rows:
            record = {**row, 'dataset': job['dataset'], 'model': job['model'],
                      'epoch': config['checkpoints'][job['model']]['epoch'],
                      'optimizer_step': config['checkpoints'][job['model']]['global_step'],
                      'guidance': job['guidance'], 'seed': config['parameters']['seed']}
            allrows.append(record)
    out = run_dir / 'comparison'
    out.mkdir(exist_ok=True)
    cols = ['dataset', 'model', 'epoch', 'optimizer_step', 'guidance', 'seed',
            'condition', 'atom_order', 'n_molecules', *METRICS]
    with (out / 'all_model_results.csv').open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(allrows)
    pairs: dict = {}
    for row in allrows:
        key = (row['dataset'], float(row['guidance']), row['condition'], row['atom_order'])
        pairs.setdefault(key, {})[row['model']] = row
    comparisons = []
    for key in sorted(pairs):
        pair = pairs[key]
        if set(pair) != {'augmented', 'reference'}:
            raise RuntimeError(f'Paired model rows missing: {key}: {set(pair)}')
        aug, ref = pair['augmented'], pair['reference']
        if int(aug['n_molecules']) != int(ref['n_molecules']):
            raise RuntimeError(f'Different molecule counts in pair {key}')
        for metric in METRICS:
            a, r = float(aug[metric]), float(ref[metric])
            comparisons.append(dict(dataset=key[0], guidance=key[1],
                                    condition=key[2], atom_order=key[3],
                                    n_molecules=int(aug['n_molecules']), metric=metric,
                                    augmented=a, reference=r, delta_aug_minus_ref=a-r))
    with (out / 'paired_metric_differences.csv').open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(comparisons[0]))
        wr.writeheader()
        wr.writerows(comparisons)
    md = ['# ChefNMR experimental benchmark comparison', '',
          f"Run: `{config['label']}`", '',
          f"Augmented epoch {config['checkpoints']['augmented']['epoch']} "
          f"(step {config['checkpoints']['augmented']['global_step']:,}); "
          f"reference-only epoch {config['checkpoints']['reference']['epoch']} "
          f"(step {config['checkpoints']['reference']['global_step']:,}).", '',
          'Primary comparison uses identical experimental molecules and matched '
          'inference seed, not a scaffold-disjoint test.', '',
          '| Dataset | CFG | Condition | n | Top-1 aug | Top-1 ref | Δ top-1 (pp) | '
          'Oracle10 aug | Oracle10 ref | Δ Oracle10 (pp) |',
          '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for key in sorted(pairs):
        aug = pairs[key]['augmented']
        ref = pairs[key]['reference']
        topdelta = (float(aug['top1_exact']) - float(ref['top1_exact'])) * 100
        oracledelta = (float(aug['oracle_top10']) - float(ref['oracle_top10'])) * 100
        md.append(f'| {key[0]} | {key[1]:g} | {key[2]} | {aug["n_molecules"]} | '
                  f'{float(aug["top1_exact"]):.3f} | {float(ref["top1_exact"]):.3f} | '
                  f'{topdelta:+.1f} | {float(aug["oracle_top10"]):.3f} | '
                  f'{float(ref["oracle_top10"]):.3f} | {oracledelta:+.1f} |')
    md += ['', 'Other metrics (validity, first/best Tanimoto, Oracle Top-5) are in '
           '`paired_metric_differences.csv`.', '',
           '## Interpretation limits', '']
    md += [f'- {s}' for s in config['interpretation_limits']]
    md += ['', 'Aggregate deltas are descriptive. Paired molecule-level confidence intervals '
           'require molecule-level prediction files and should not be estimated from '
           'these aggregate summaries.', '']
    (out / 'comparison.md').write_text('\n'.join(md))
    atomic_json(out / 'finished.json', {'n_jobs': len(config['jobs']),
               'comparison_rows': len(comparisons),
               'finished_utc': dt.datetime.now(dt.timezone.utc).isoformat()})
    print('EXPERIMENTAL_COMPARISON_COMPLETE', out, flush=True)
    return 0


def submit(run_dir: Path) -> int:
    config = json.loads((run_dir / 'run_manifest.json').read_text())
    marker = run_dir / 'submitted.json'
    if marker.exists():
        raise RuntimeError(f'Already submitted; use DAG rescue, do not submit twice: {run_dir}')
    cmd = ['condor_submit_dag', '-r', config['schedd'],
           '-batch-name', f'exp-{config["label"]}', str(run_dir / 'campaign.dag')]
    print('SUBMIT:', shlex.join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True)
    print(res.stdout, end='')
    if res.stderr:
        print(res.stderr, file=sys.stderr, end='')
    if res.returncode:
        raise RuntimeError('HTCondor DAG submission failed; no submitted marker was created')
    atomic_json(marker, {'cmd': cmd, 'stdout': res.stdout,
                         'submitted_utc': dt.datetime.now(dt.timezone.utc).isoformat()})
    return 0


def status(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    config = json.loads((run_dir / 'run_manifest.json').read_text())
    print('RUN:', run_dir)
    print('SUBMITTED:', (run_dir / 'submitted.json').exists())
    print('COMPARISON COMPLETE:', (run_dir / 'comparison/finished.json').exists())
    for job in config['jobs']:
        done = Path(job['output'] + '.done.json').exists()
        state = 'PASS' if done else 'PENDING/RUNNING/FAILED (check Condor logs)'
        print(f'{job["key"]:38} {state}')
    print('Queue: condor_q -name', config['schedd'])
    print('DAG:  ', run_dir / 'campaign.dag')
    print('Logs: ', run_dir / 'jobs')
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='action', required=True)
    run = sub.add_parser('run', help='Validate and prepare a new DAG, optionally submit it')
    run.add_argument('--base', default='.')
    run.add_argument('--label', required=True)
    run.add_argument('--augmented', required=True)
    run.add_argument('--reference', required=True)
    run.add_argument('--datasets', default='bmrb100,specteach',
                     help='bmrb100,specteach (default), specteach, or bmrb100')
    run.add_argument('--specteach', default='data/external_evaluation/specteach_chefnmr_graph_v1')
    run.add_argument('--bmrb', default='data/external_evaluation/bmrb100_chefnmr_full_v1')
    run.add_argument('--output-root', default='logs/experimental_comparisons')
    run.add_argument('--seed', type=int, default=42)
    run.add_argument('--guidance', default='0,2')
    run.add_argument('--candidates', type=int, default=10)
    run.add_argument('--steps', type=int, default=50)
    run.add_argument('--modes', default='experimental,zero')
    run.add_argument('--max-parallel', type=int, default=1,
                     help='Max simultaneous benchmark GPU jobs; default 1')
    run.add_argument('--retries', type=int, default=2,
                     help='Retries only for non-fatal GPU/preflight failures')
    run.add_argument('--max-runtime', type=int, default=172800)
    run.add_argument('--schedd', default=DEFAULT_SCHEdd)
    run.add_argument('--hash-checkpoints', action='store_true',
                     help='SHA256 both ~2.1 GB checkpoints once during preparation')
    run.add_argument('--prepare-only', action='store_true',
                     help='Create DAG but do not submit')
    action_help = {'submit': 'Submit an already prepared DAG',
                   'status': 'Show completion markers for a prepared run',
                   'aggregate': 'Aggregate completed node result CSV files'}
    for name in ('submit', 'status', 'aggregate'):
        s = sub.add_parser(name, help=action_help[name])
        s.add_argument('--run-dir', required=True)
    work = sub.add_parser('worker', help='Internal GPU node mode')
    work.add_argument('--run-dir', required=True)
    work.add_argument('--job-key', required=True)
    return p


def main() -> int:
    args = parser().parse_args()
    if args.action == 'run':
        if args.max_parallel <= 0 or args.retries < 0 or args.max_runtime <= 0:
            raise RuntimeError('Invalid DAG resource/attempt settings')
        run_dir = build(args)
        print(f'PREPARED: {run_dir}')
        for ds in json.loads((run_dir / 'run_manifest.json').read_text())['datasets'].values():
            print(f'  DATASET: {ds["name"]}: {ds["n_molecules"]} molecules')
        print(f'  GPU JOBS: {len(json.loads((run_dir / "run_manifest.json").read_text())["jobs"])}')
        print('  EXECUTION ORDER: all augmented jobs -> all reference jobs -> aggregate')
        if args.prepare_only:
            print(f'SUBMIT LATER: {sys.executable} {Path(__file__).resolve()} submit --run-dir {run_dir}')
            return 0
        return submit(run_dir)
    if args.action == 'submit':
        return submit(Path(args.run_dir).resolve())
    if args.action == 'status':
        return status(args)
    if args.action == 'worker':
        return worker(args)
    if args.action == 'aggregate':
        return aggregate(args)
    raise RuntimeError('Invalid action')


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'BENCHMARK_ERROR: {exc}', file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(20)
