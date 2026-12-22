#!/usr/bin/env python3
"""Prepare and submit the C2 experimental ChefNMR DAG, cloning C1 inference settings.

Run on indium, in ~/spec2mol-chefnmr, using ./venv/bin/python.
Does not modify ChefNMR training, checkpoint guards, or C1 files.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
PREVIOUS = ROOT / 'logs/experimental_comparisons/aug723_ref728_experimental_full_v1/run_manifest.json'
ORIGINAL = ROOT / 'launch/chefnmr_stageB/chefnmr_experimental_benchmark_sequential.py'
FROZEN = ROOT / 'launch/chefnmr_stageB/chefnmr_experimental_benchmark_c2_frozen.py'
LABEL = 'aug1406_ref1423_experimental_full_v1'
RUN = ROOT / 'logs/experimental_comparisons' / LABEL
AUG = ROOT / 'logs/extended_augmented_disjoint_staged_v34_20261030/segment_02/last.ckpt'
REF = ROOT / ('logs/reference_only_disjoint_production_20261104/'
              'checkpoint2_archive/epoch01423-step0001417756.ckpt')
SHA = {
    'augmented': '2a399c57b1939c10837db99bacd68d065388662cb3086c31b5952bacb56ae8e0',
    'reference': 'febef0ed7ceb67033b754ac9c3eb046aae935306bada1c122de7b198ad652a7d',
}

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


def main() -> int:
    for path in (PREVIOUS, ORIGINAL, AUG, REF):
        if not path.is_file():
            raise RuntimeError(f'Required file missing: {path}')
    if RUN.exists():
        raise RuntimeError(f'Run directory already exists; refusing duplicate submission: {RUN}')

    old = json.loads(PREVIOUS.read_text())
    p = old['parameters']
    assert old['label'] == 'aug723_ref728_experimental_full_v1', 'Unexpected C1 label'
    assert set(old['datasets']) == {'specteach', 'bmrb100'}, 'C1 dataset mismatch'
    assert old['datasets']['specteach']['n_molecules'] == 213
    assert old['datasets']['bmrb100']['n_molecules'] == 79
    assert int(p['seed']) == 42, 'C1 seed not 42; check setup'
    assert int(p['candidates']) == 10, 'C1 candidates not 10; check setup'
    assert int(p['steps']) == 50, 'C1 steps not 50; check setup'
    assert p['atom_orders'] == 'shuffled', 'C1 atom orders differ'
    assert set(p['modes']) == {'experimental', 'zero'}, 'C1 modes differ'
    assert sorted(float(x) for x in p['guidance']) == [0.0, 2.0]
    print('C1_SETTINGS_VERIFIED:', json.dumps(p, sort_keys=True), flush=True)

    script = ORIGINAL.read_text()
    if OLD_FIND in script:
        assert script.count(OLD_FIND) == 1
        script = script.replace(OLD_FIND, NEW_FIND)
    if OLD_FIELDS in script:
        assert script.count(OLD_FIELDS) == 1
        script = script.replace(OLD_FIELDS, NEW_FIELDS)
    if ("list(folder.rglob('summary.csv'))" not in script or
            "if 'valid_candidate_fraction' in available:" not in script):
        raise RuntimeError('Unsupported evaluator summary interface: do not submit.')
    ast.parse(script, filename=str(FROZEN))
    if FROZEN.exists():
        if FROZEN.read_text() != script:
            raise RuntimeError('Frozen C2 launcher already exists with different contents; refusing overwrite')
    else:
        FROZEN.write_text(script)
        FROZEN.chmod(0o750)
    print('FROZEN_LAUNCHER_READY:', FROZEN, flush=True)

    cmd = [sys.executable, str(FROZEN), 'run',
           '--label', LABEL, '--augmented', str(AUG), '--reference', str(REF),
           '--datasets', 'bmrb100,specteach',
           '--bmrb', old['datasets']['bmrb100']['directory'],
           '--specteach', old['datasets']['specteach']['directory'],
           '--seed', str(p['seed']),
           '--candidates', str(p['candidates']),
           '--steps', str(p['steps']),
           '--modes', ','.join(p['modes']),
           '--guidance', ','.join(f'{float(x):g}' for x in p['guidance']),
           '--max-parallel', str(p.get('max_parallel', 1)),
           '--retries', str(p.get('retries', 2)),
           '--schedd', old.get('schedd', 'condor-ap-lts.nmrbox.org'),
           '--hash-checkpoints', '--prepare-only']
    print('PREPARING_NEW_C2_DAG:', RUN, flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    new = json.loads((RUN / 'run_manifest.json').read_text())
    assert new['checkpoints']['augmented']['epoch'] == 1406
    assert new['checkpoints']['augmented']['global_step'] == 1422156
    assert new['checkpoints']['reference']['epoch'] == 1423
    assert new['checkpoints']['reference']['global_step'] == 1417756
    for model in ('augmented', 'reference'):
        if new['checkpoints'][model].get('sha256') != SHA[model]:
            raise RuntimeError(f'{model}: checkpoint SHA256 differs from preserved C2 record')
    print('C2_CHECKPOINT_SHA256_PASS: augmented and reference', flush=True)
    assert len(new['jobs']) == 8
    assert new['parameters'] == old['parameters'], 'C2 settings differ from C1'
    for name in ('specteach', 'bmrb100'):
        assert new['datasets'][name]['file_sha256'] == old['datasets'][name]['file_sha256'], (
            f'{name}: input bytes differ from C1')
    assert new['script_hashes']['evaluator_sha256'] == old['script_hashes']['evaluator_sha256']
    assert new['script_hashes']['seed_wrapper_sha256'] == old['script_hashes']['seed_wrapper_sha256']
    print('C2_PARITY_VERIFIED: checkpoints, 8 jobs, parameters, datasets, evaluator, seed wrapper', flush=True)
    submit = [sys.executable, str(FROZEN), 'submit', '--run-dir', str(RUN)]
    print('SUBMITTING:', ' '.join(submit), flush=True)
    subprocess.run(submit, cwd=ROOT, check=True)
    print('C2_SUBMITTED:', RUN, flush=True)
    print('MONITOR: condor_q -name condor-ap-lts.nmrbox.org -nobatch', flush=True)
    print('MONITOR: tail -30 ' + str(RUN / 'campaign.dag.dagman.out'), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print('C2_SETUP_ERROR:', exc, file=sys.stderr, flush=True)
        raise
