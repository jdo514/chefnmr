#!/usr/bin/env python3
"""Safely connect two ChefNMR continuation campaigns to the EXISTING checkpoint archive.

Usage from ~/spec2mol-chefnmr on indium:
    ./venv/bin/python reports/enable_chefnmr_continuation_archiving_20261124.py --inspect
    ./venv/bin/python reports/enable_chefnmr_continuation_archiving_20261124.py --apply
    ./venv/bin/python reports/enable_chefnmr_continuation_archiving_20261124.py --verify

Only two existing files are changed (after backups):
  - reports/checkpoint_guards/paired_chefnmr_archive.py
  - reports/checkpoint_guards/paired_archive_C3_C10_policy.json

No checkpoints, paired records, scheduler code, cron entries, or training jobs are changed.
The existing archive directories (and the scheduler's hard-coded paths) are retained.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import py_compile
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1]
GUARD = BASE / 'reports/checkpoint_guards/paired_chefnmr_archive.py'
POLICY = BASE / 'reports/checkpoint_guards/paired_archive_C3_C10_policy.json'
LOCK = BASE / 'reports/checkpoint_guards/.paired_archive_C3_C10.lock'
SCHEDULER = BASE / 'launch/chefnmr_stageB/schedule_chefnmr_paired_unbounded_v3.py'

# SHA256 of the November 24, 2026 uploaded source, not of checkpoint contents.
EXPECTED_GUARD_SHA256 = '4720535bdfb84c06e73ec5b29d878123e1744812e586778f93cc58fd608d3da2'
EXPECTED_AUG = 'logs/extended_augmented_disjoint_staged_v34_20261030'
EXPECTED_REF = 'logs/reference_only_disjoint_production_20261104'
ADD = {
    'augmented_additional_candidate_dirs': [
        'logs/extended_augmented_disjoint_continuation_20261124'],
    'reference_additional_candidate_dirs': [
        'logs/reference_only_disjoint_continuation_20261124'],
}
BACKUP_SUFFIX = '.backup_before_continuation_20261124'

NEW_CANDIDATE_FUNCTIONS = '''def candidate_roots(c: dict, which: str) -> list[Path]:
    """Include continuation snapshots, but archive results under ORIGINAL roots.

    The old root is always first; extra roots supply read-only snapshot sources.
    Previous anchors, pending metadata and pairs remain in the original archive.
    """
    paths = [root(c, which)]
    key = f'{which}_additional_candidate_dirs'
    extras = c.get(key, [])
    if not isinstance(extras, list) or not all(isinstance(x, str) for x in extras):
        raise RuntimeError(f'{key} must be a list of relative paths')
    for relative in extras:
        p = (PROJECT / relative).resolve()
        if not p.is_relative_to(PROJECT) or not p.is_dir():
            raise RuntimeError(f'Invalid/missing additional candidate directory: {p}')
        if p not in paths:
            paths.append(p)
    return paths


def collect_model_candidates(c: dict, which: str) -> list[dict]:
    """Read stable original AND continuation full-state hourly/final snapshots."""
    paths = set()
    for base in candidate_roots(c, which):
        for seg in base.glob('segment_[0-9][0-9]'):
            for suffix in ('hourly/last.ckpt', 'last.ckpt'):
                p = seg / suffix
                if p.is_file():
                    paths.add(p)
        for pattern in ('checkpoint2_archive/*.ckpt', 'milestone_archive/*.ckpt'):
            paths.update(p for p in base.glob(pattern) if p.is_file())
    found = []
    for p in sorted(paths):
        d = inspect(p, c)
        if d is not None:
            found.append(d)
    return found


def reference_candidates(c: dict) -> list[dict]:
    return collect_model_candidates(c, 'reference')


def model_candidates(c: dict, which: str) -> list[dict]:
    return collect_model_candidates(c, which)


'''


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def patch_text(original: str) -> str:
    begin = '\ndef reference_candidates(c: dict) -> list[dict]:\n'
    end = '\ndef dynamic_target(c: dict, label: str) -> int | None:\n'
    if original.count(begin) != 1 or original.count(end) != 1:
        raise RuntimeError('Unexpected archive script structure; refusing patch')
    i = original.index(begin)
    j = original.index(end, i)
    if 'def candidate_roots(' in original:
        raise RuntimeError('Partial/conflicting continuation-source patch detected')
    result = original[:i+1] + NEW_CANDIDATE_FUNCTIONS + original[j+1:]
    compile(result, str(GUARD), 'exec')
    return result


def config_preflight(policy: dict) -> None:
    if policy.get('schema_version') != 1:
        raise RuntimeError('Unexpected guard policy version')
    if policy.get('augmented_dir') != EXPECTED_AUG or policy.get('reference_dir') != EXPECTED_REF:
        raise RuntimeError('ORIGINAL archive roots differ from audited sources: stop')
    for k, paths in ADD.items():
        if k in policy and policy[k] != paths:
            raise RuntimeError(f'Conflicting existing {k}: {policy[k]}')
        for relative in paths:
            folder = (BASE / relative).resolve()
            if not folder.is_relative_to(BASE) or not folder.is_dir():
                raise RuntimeError(f'Continuation folder missing/outside project: {folder}')
            if not (folder / 'campaign.json').is_file():
                raise RuntimeError(f'Missing continuation manifest: {folder}/campaign.json')
            manifest = json.loads((folder/'campaign.json').read_text())
            if manifest.get('campaign') != folder.name:
                raise RuntimeError(f'Wrong continuation identity: {folder}')
            if k.startswith('reference_') and manifest.get('early_stopping_enabled') is not False:
                raise RuntimeError('Reference continuation early-stopping policy differs')
            if int(manifest.get('target_epochs', -1)) != 10000:
                raise RuntimeError(f'Unexpected training target: {folder}')


def scheduler_preflight() -> None:
    if not SCHEDULER.is_file():
        raise RuntimeError(f'Missing scheduler: {SCHEDULER}')
    content = SCHEDULER.read_text()
    for text in (f"AUG_ROOT = '{EXPECTED_AUG}'", f"REF_ROOT = '{EXPECTED_REF}'",
                 "ARCHIVE_REL = 'milestone_archive/paired_C3_C10_20261113'",
                 "STATE_REL = 'logs/comparison_checkpoints/experimental_scheduler_v2'"):
        if text not in content:
            raise RuntimeError(f'Scheduler routing differs from audited source: {text}')


def current_state():
    if not GUARD.is_file() or not POLICY.is_file():
        raise RuntimeError('Missing existing guard or policy')
    policy = json.loads(POLICY.read_text())
    config_preflight(policy)
    scheduler_preflight()
    data = GUARD.read_bytes()
    actual = sha256_bytes(data)
    patched = ('def candidate_roots(c: dict, which: str)' in data.decode())
    if patched:
        if any(policy.get(k) != v for k, v in ADD.items()):
            raise RuntimeError('Patched guard but missing/mismatched policy keys: manual audit needed')
        source = data.decode()
        for needle in ("return paths", "collect_model_candidates(c, which)",
                       "def model_candidates(c: dict, which: str)"):
            if needle not in source:
                raise RuntimeError('Partially patched archive code; manual audit needed')
    elif actual != EXPECTED_GUARD_SHA256:
        raise RuntimeError(f'Guard source changed since audit: SHA256={actual}. Refusing automated patch')
    return policy, data, patched, actual


def atomic_write(path: Path, content: bytes) -> None:
    # Match original mode and use atomic same-directory rename.
    mode = path.stat().st_mode & 0o777
    fd, tmp = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.new', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_backup(path: Path, data: bytes) -> None:
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if backup.exists():
        if backup.read_bytes() != data:
            raise RuntimeError(f'Unexpected preexisting backup: {backup}')
        return
    with backup.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    print('BACKUP', backup)


def apply() -> None:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open('a+') as lock_fp:
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Archive cron is scanning right now; retry after it completes')
        policy, data, patched, actual = current_state()
        if patched:
            print('ALREADY APPLIED; no files changed')
            return
        new_guard = patch_text(data.decode()).encode()
        new_policy = dict(policy)
        new_policy.update(ADD)
        new_policy_data = (json.dumps(new_policy, sort_keys=True, indent=2) + '\n').encode()
        # Keep original scripts and config as simple byte-for-byte backups.
        write_backup(GUARD, data)
        write_backup(POLICY, POLICY.read_bytes())
        # Guard first: supports missing extra keys; policy second activates them.
        atomic_write(GUARD, new_guard)
        atomic_write(POLICY, new_policy_data)
        print('PATCHED', GUARD)
        print('PATCHED', POLICY)
    verify()


def verify() -> None:
    policy, data, patched, actual = current_state()
    if not patched:
        raise RuntimeError('Archive guard has not been patched yet')
    spec = importlib.util.spec_from_file_location('chefnmr_archive_guard_continuation_check', GUARD)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    c = mod.load_policy()
    for which in ('augmented', 'reference'):
        roots = mod.candidate_roots(c, which)
        assert len(roots) == 2, (which, roots)
        assert roots[0] == (BASE / c[f'{which}_dir']).resolve()
        assert mod.archive_path(c, which).is_relative_to(roots[0])
        print(f'{which.upper()} CANDIDATES: {roots[0]} AND {roots[1]}')
        print(f'{which.upper()} ARCHIVE REMAINS: {mod.archive_path(c, which)}')
    print('PASS: old archives preserved; new campaign roots eligible; evaluation scheduler unchanged')


def inspect_only() -> None:
    policy, data, patched, digest = current_state()
    print('GUARD SHA256', digest)
    print('VERSION', 'ALREADY_PATCHED' if patched else 'ORIGINAL_AUDITED')
    for which in ('augmented', 'reference'):
        print(f'{which.upper()} ORIGINAL ARCHIVE ROOT', BASE / policy[f'{which}_dir'])
        print(f'{which.upper()} ADDITIONAL CANDIDATE ROOT', BASE / ADD[f'{which}_additional_candidate_dirs'][0])
    print('EVALUATION SCHEDULER: ORIGINAL ROUTING VERIFIED')
    if patched:
        verify()
    else:
        print('PASS: preflight; no files changed. Use --apply to enable continuation checkpoint scanning.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--inspect', action='store_true', help='Read-only preflight')
    group.add_argument('--apply', action='store_true', help='Patch two files with backups under archive lock')
    group.add_argument('--verify', action='store_true', help='Read-only verification after patch')
    a=p.parse_args()
    if a.inspect: inspect_only()
    elif a.apply: apply()
    else: verify()


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f'ERROR: {type(e).__name__}: {e}', file=sys.stderr)
        raise SystemExit(1)
