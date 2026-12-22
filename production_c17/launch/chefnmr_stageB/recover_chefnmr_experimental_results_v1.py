#!/usr/bin/env python3
"""Recover completed augmented ChefNMR evaluations without repeating GPU inference.

Run from ~/spec2mol-chefnmr on indium. Default: read-only verification.
--apply: patch only the Stage-B result interface, preserve original source/manifest,
        re-pin the launcher's SHA-256, and register four verified augmented jobs.
Afterward, manually resume campaign.dag.rescue002 (this script never submits jobs).
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

RUN_REL = 'logs/experimental_comparisons/aug723_ref728_experimental_full_v1'
LAUNCHER_REL = 'launch/chefnmr_stageB/chefnmr_experimental_benchmark_sequential.py'
METRICS = ('top1_exact', 'oracle_top5', 'oracle_top10', 'valid_candidate_fraction',
           'first_tanimoto', 'best_tanimoto')
OLD_FIND = '''    summaries = list(folder.rglob('stageA_summary.csv'))
    if len(summaries) != 1:
        raise RuntimeError(f'Expected exactly one stageA_summary.csv under {folder}; found {summaries}')
    return summaries[0]'''
NEW_FIND = '''    summaries = list(folder.rglob('summary.csv'))
    if len(summaries) != 1:
        summaries = list(folder.rglob('stageA_summary.csv'))
    if len(summaries) != 1:
        raise RuntimeError(f'Expected exactly one evaluator summary under {folder}; found {summaries}')
    return summaries[0]'''
OLD_FIELDS = '''        if not set(['dataset', 'model', 'condition', 'atom_order', 'n_molecules', *METRICS]).issubset(reader.fieldnames or []):
            raise RuntimeError(f'Unexpected Stage A summary schema in {path}: {reader.fieldnames}')
        rows = list(reader)'''
NEW_FIELDS = '''        available = set(reader.fieldnames or [])
        if 'valid_candidate_fraction' in available:
            available.add('valid_fraction')
        if not set(['dataset', 'model', 'condition', 'atom_order', 'n_molecules', *METRICS]).issubset(available):
            raise RuntimeError(f'Unexpected evaluator summary schema in {path}: {reader.fieldnames}')
        rows = list(reader)
        for row in rows:
            if 'valid_fraction' not in row and 'valid_candidate_fraction' in row:
                row['valid_fraction'] = row['valid_candidate_fraction']'''


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise RuntimeError(f'Missing: {path}')
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        result = list(reader)
        if not reader.fieldnames:
            raise RuntimeError(f'Missing CSV header: {path}')
        return result


def json_write_atomic(path: Path, obj: dict) -> None:
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix='.recovery_',
                                     suffix='.tmp', delete=False) as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write('\n')
        tmp = Path(f.name)
    tmp.replace(path)


def verify_job(job: dict, config: dict) -> dict:
    key = job['key']
    n = int(config['datasets'][job['dataset']]['n_molecules'])
    modes = set(config['parameters']['modes'])
    expected_k = int(config['parameters']['candidates'])
    folder = Path(job['output'])
    files = {filename: folder / filename for filename in
             ('summary.csv', 'per_molecule.csv', 'candidates.csv', 'run_config.json')}
    for name, path in files.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f'{key}: missing/empty {name}: {path}')

    summary = read_csv(files['summary.csv'])
    if len(summary) != len(modes) or {r['condition'] for r in summary} != modes:
        raise RuntimeError(f'{key}: unexpected summary conditions')
    for row in summary:
        if row['dataset'] != job['dataset'] or row['model'] != job['checkpoint_name'] \
                or row['atom_order'] != 'shuffled' or int(row['n_molecules']) != n:
            raise RuntimeError(f'{key}: summary identity/count mismatch: {row}')
        for metric in METRICS:
            value = float(row[metric])
            if not 0 <= value <= 1:
                raise RuntimeError(f'{key}: invalid {metric}={value}')
        if float(row['oracle_top5']) > float(row['oracle_top10']):
            raise RuntimeError(f'{key}: oracle Top-5 > Top-10')

    per = read_csv(files['per_molecule.csv'])
    candidates = read_csv(files['candidates.csv'])
    if len(per) != n * len(modes) or len(candidates) != n * len(modes) * expected_k:
        raise RuntimeError(f'{key}: incomplete molecule/candidate rows')
    per_pairs = Counter((r['condition'], r['molecule_id']) for r in per)
    candidate_pairs = Counter((r['condition'], r['molecule_id']) for r in candidates)
    if len(per_pairs) != n * len(modes) or any(v != 1 for v in per_pairs.values()):
        raise RuntimeError(f'{key}: duplicate/incomplete per-molecule records')
    if set(per_pairs) != set(candidate_pairs) or any(v != expected_k for v in candidate_pairs.values()):
        raise RuntimeError(f'{key}: candidate groups do not match molecule records')
    if {r['condition'] for r in per} != modes:
        raise RuntimeError(f'{key}: per-molecule modes mismatch')
    if any(int(r['n_candidates']) != expected_k for r in per):
        raise RuntimeError(f'{key}: per-molecule candidate count mismatch')
    for row in candidates:
        if row['dataset'] != job['dataset'] or row['model'] != job['checkpoint_name'] \
                or row['atom_order'] != 'shuffled' or row['condition'] not in modes \
                or float(row['guidance']) != float(job['guidance']) \
                or int(row['steps']) != int(config['parameters']['steps']) \
                or int(row['seed']) < 0:
            raise RuntimeError(f'{key}: candidate setting/identity mismatch: {row}')
    return {'job': key, 'n_molecules': n, 'n_conditions': len(modes),
            'n_candidate_rows': len(candidates), 'files_sha256': {k: sha(p) for k,p in files.items()}}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply', action='store_true', help='Perform verified, backed-up recovery')
    args = p.parse_args()
    root = Path.cwd().resolve()
    run = root / RUN_REL
    launcher = root / LAUNCHER_REL
    manifest = run / 'run_manifest.json'
    if not launcher.is_file() or not manifest.is_file():
        raise RuntimeError('Run from ~/spec2mol-chefnmr; expected launcher/manifest missing')
    if not (run / 'campaign.dag.rescue002').is_file():
        raise RuntimeError('Expected campaign.dag.rescue002 not found')
    if (run / 'comparison/finished.json').exists():
        raise RuntimeError('Comparison already marked complete; refusing to modify')
    config = json.loads(manifest.read_text())
    current_hash = sha(launcher)
    recorded_hash = config['script_hashes']['launcher_sha256']
    if current_hash != recorded_hash:
        raise RuntimeError(f'Launcher no longer matches frozen manifest! {current_hash} != {recorded_hash}')
    src = launcher.read_text()
    if src.count(OLD_FIND) != 1 or src.count(OLD_FIELDS) != 1:
        raise RuntimeError('Launcher differs from validated version; aborting without changes')
    new_src = src.replace(OLD_FIND, NEW_FIND).replace(OLD_FIELDS, NEW_FIELDS)
    ast.parse(new_src, str(launcher))

    jobs = [j for j in config['jobs'] if j['model'] == 'augmented']
    if len(jobs) != 4 or len(config['jobs']) != 8:
        raise RuntimeError(f'Expected 4 augmented / 8 total jobs, got {len(jobs)} / {len(config["jobs"])}')
    # Refuse to overwrite previously registered jobs, even if they were not
    # in the current DAG's completed set.
    for job in jobs:
        if Path(job['output'] + '.done.json').exists():
            raise RuntimeError(f'{job["key"]}: completion marker already exists; review manually')
    audit = [verify_job(j, config) for j in jobs]
    # Test the patched launcher's real validation routine before touching
    # production source code or the frozen run manifest.
    with tempfile.NamedTemporaryFile('w', dir=run, prefix='.schema_preflight_',
                                     suffix='.py', delete=False) as f:
        f.write(new_src)
        preview = Path(f.name)
    try:
        spec = importlib.util.spec_from_file_location('benchmark_schema_preflight', preview)
        preview_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(preview_module)
        for job in jobs:
            preview_module.summary_rows(Path(job['output']), job['dataset'],
                                        job['checkpoint_name'],
                                        config['datasets'][job['dataset']]['n_molecules'],
                                        config['parameters']['modes'])
    finally:
        preview.unlink(missing_ok=True)
    for item in audit:
        print('VERIFIED:', item['job'], 'molecules=', item['n_molecules'],
              'candidates=', item['n_candidate_rows'])
    print('VERIFIED: 4 completed augmented jobs; no GPU inference required')
    if not args.apply:
        print('DRY RUN PASS. Run again with --apply to patch result adapter and register jobs.')
        return 0

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    original_launcher_backup = launcher.with_name(launcher.name + '.before_schema_fix_' + stamp)
    original_manifest_backup = manifest.with_name('run_manifest.json.before_schema_fix_' + stamp)
    shutil.copy2(launcher, original_launcher_backup)
    shutil.copy2(manifest, original_manifest_backup)
    # We back up both files before modifying either, preserving the original
    # frozen manifest/script for forensic traceability.
    launcher.write_text(new_src)
    new_hash = sha(launcher)
    config['script_hashes']['launcher_sha256'] = new_hash
    json_write_atomic(manifest, config)

    # Import the newly patched launcher and ask it to validate the original
    # evaluator summaries with the exact schema used in production aggregation.
    spec = importlib.util.spec_from_file_location('repaired_benchmark_launcher', launcher)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for job in jobs:
        rows = module.summary_rows(Path(job['output']), job['dataset'],
                                   job['checkpoint_name'],
                                   config['datasets'][job['dataset']]['n_molecules'],
                                   config['parameters']['modes'])
        if len(rows) != len(config['parameters']['modes']):
            raise RuntimeError(f'{job["key"]}: patched summary verification did not pass')

    # Sidecar provenance is separate from the original evaluator outputs.
    provenance = {
        'action': 'adapt evaluator summary.csv/valid_candidate_fraction to launcher schema',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'original_launcher_backup': str(original_launcher_backup),
        'original_launcher_sha256': current_hash,
        'repaired_launcher_sha256': new_hash,
        'original_manifest_backup': str(original_manifest_backup),
        'original_manifest_sha256': sha(original_manifest_backup),
        'no_inference_reexecuted': True,
        'verified_augmented_results': audit,
    }
    provenance_path = run / f'recovery_summary_interface_{stamp}.json'
    json_write_atomic(provenance_path, provenance)
    for job in jobs:
        done = Path(job['output'] + '.done.json')
        if done.exists():
            raise RuntimeError(f'{job["key"]}: completion marker exists; review before overwriting')
        module.atomic_json(done, {
            'job': job, 'n_rows': len(config['parameters']['modes']),
            'summary_csv': str(Path(job['output']) / 'summary.csv'),
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'registered_from_validated_existing_inference': True,
            'recovery_provenance': str(provenance_path),
        })
        print('RECOVERED COMPLETED JOB:', job['key'])
    print('RECOVERY PASS: all 4 augmented results registered; original CSVs unchanged')
    print('NEXT: inspect status, then manually submit rescue002 as described')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print('RECOVERY ERROR:', exc, file=sys.stderr)
        sys.exit(1)
