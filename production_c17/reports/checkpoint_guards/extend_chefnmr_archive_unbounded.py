#!/usr/bin/env python3
"""Conservative one-time patch: C3-C5 fixed, C6+ indefinitely archived.

This script changes ONLY the paired archive guard and its policy JSON.
It does NOT change ChefNMR training, any HTCondor job, evaluations, or
existing archived checkpoint/metadata files.

Run on indium, in ~/spec2mol-chefnmr:
  ./venv/bin/python reports/checkpoint_guards/extend_chefnmr_archive_unbounded.py --check
  ./venv/bin/python reports/checkpoint_guards/extend_chefnmr_archive_unbounded.py --apply

The first command validates every expected source fragment and compiles the
proposed guard without changing anything. The second makes dated backups,
uses the existing cron guard lock, and installs changes atomically.
"""
from __future__ import annotations
import argparse
import ast
import difflib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys

ROOT = Path(__file__).resolve().parents[2]
GUARD = ROOT / 'reports/checkpoint_guards/paired_chefnmr_archive.py'
POLICY = ROOT / 'reports/checkpoint_guards/paired_archive_C3_C10_policy.json'
LOCK = ROOT / 'reports/checkpoint_guards/.paired_archive_C3_C10.lock'
SUFFIX = '.backup_unbounded_20261112'


def replace_once(source: str, before: str, after: str, label: str) -> str:
    count = source.count(before)
    if count != 1:
        raise RuntimeError(f'{label}: expected exactly one matching source block, found {count}; NO CHANGES MADE')
    return source.replace(before, after, 1)


def patch(source: str) -> str:
    # Safety constraints survive, but an indefinitely growing, contiguous C3+
    # label mapping is now valid. New C11+ labels are persisted by the scanner.
    source = replace_once(source,
"""    if set(c['labels']) != {f'C{i}' for i in range(3, 11)}:
        raise RuntimeError('Expected exactly labels C3..C10')
    for label, segment in c['labels'].items():
        if not isinstance(segment, int) or not 3 <= segment <= 10:
            raise RuntimeError(f'Bad augmented segment for {label}')
    limit = dt.datetime.fromisoformat(c['archive_until'])
    if limit.tzinfo is None:
        raise RuntimeError('archive_until must include UTC offset')
""",
"""    # C3-C5 remain historical fixed anchors. The guard can append C11+ labels
    # when the previous dynamic milestone has established its anchor.
    indices = []
    for label, segment in c['labels'].items():
        if not label.startswith('C') or not label[1:].isdigit():
            raise RuntimeError(f'Invalid checkpoint label: {label!r}')
        index = int(label[1:])
        if not isinstance(segment, int) or segment != index:
            raise RuntimeError(f'Invalid checkpoint label/segment: {label}={segment!r}')
        indices.append(index)
    if sorted(indices) != list(range(3, max(indices) + 1)) or max(indices) < 10:
        raise RuntimeError('Checkpoint labels must be contiguous from C3 through at least C10')
""", 'unbounded label validation')

    source = replace_once(source,
                          '    assert 6 <= idx <= 10\n',
                          '    assert idx >= 6\n',
                          'dynamic_target upper bound')

    # No date cutoff in the default policy or at runtime. Existing policy is
    # migrated in the same atomic installation below.
    source = replace_once(source,
                          "    'archive_until': '2026-11-23T23:59:00+01:00',\n",
                          '', 'default calendar deadline')
    source = replace_once(source,
"""    end = dt.datetime.fromisoformat(c['archive_until'])
    if dt.datetime.now(dt.timezone.utc) > end:
        print('ARCHIVING_WINDOW_EXPIRED', 'until=', c['archive_until'], flush=True)
        return
""", '', 'runtime calendar deadline')

    source = replace_once(source,
"""        if all((STATE / 'pairs' / f'{label}.json').exists() for label in c['labels']):
            print('ALL_C3_TO_C10_PAIRS_ARCHIVED; no more copies needed', flush=True)
            json_write(STATE / 'heartbeat.json',
                       {'at_utc': utc_now(), 'complete_pairs': len(c['labels']),
                        'requested_pairs': len(c['labels'])})
            return
""", '', 'fixed C10 completion stop')

    source = replace_once(source,
"""        # C6-C10: either training can supply the next checkpoint first. These
        # milestones are spaced by optimizer steps and are not tied to segments.
        need_dynamic = [f'C{i}' for i in range(6, 11)
                        if not (STATE / 'pairs' / f'C{i}.json').exists()]
        if need_dynamic:
            observations = {'augmented': model_candidates(c, 'augmented'),
                            'reference': model_candidates(c, 'reference')}
            for label in need_dynamic:
                target = dynamic_target(c, label)
                if target is None:
                    print(f'{label}: WAIT_PREVIOUS_ANCHOR', flush=True)
                else:
                    handle_dynamic(c, label, target, observations)
""",
"""        # C6 onward: first arrival may establish the NEXT anchor even while
        # earlier followers remain unmatched. Create C11, C12, ... only after
        # the immediately preceding actual anchor exists. No fixed upper bound.
        # The existing lock guards this sequence and JSON policy updates.
        observations = {'augmented': model_candidates(c, 'augmented'),
                        'reference': model_candidates(c, 'reference')}
        index = 6
        while True:
            label = f'C{index}'
            if label not in c['labels']:
                previous = STATE / 'anchors' / f'C{index - 1}.json'
                if not previous.is_file():
                    break  # No next anchor yet; the cron scan will revisit.
                c['labels'][label] = index
                json_write(CONFIG, c)
                print(f'{label}: REGISTERED_UNBOUNDED_MILESTONE', flush=True)
            if not (STATE / 'pairs' / f'{label}.json').exists():
                target = dynamic_target(c, label)
                if target is None:
                    print(f'{label}: WAIT_PREVIOUS_ANCHOR', flush=True)
                    break
                handle_dynamic(c, label, target, observations)
            index += 1
""", 'unbounded dynamic milestone scanner')

    source = replace_once(source,
                          "    print('MODE', 'C3-C5 legacy augmented anchors; C6-C10 bidirectional first-arrival anchors')\n",
                          "    print('MODE', 'C3-C5 fixed anchors; C6+ bidirectional first-arrival anchors; manual stop only')\n",
                          'status mode label')
    source = replace_once(source,
                          "    print('END', c['archive_until'])\n",
                          "    print('END', 'MANUAL_STOP_ONLY')\n",
                          'status end label')

    # Compatibility for future on-disk header/output naming; keep historical
    # archive paths and crontab markers unchanged to avoid losing old checkpoints.
    source = replace_once(source,
                          "        print('ARCHIVE_SCAN', utc_now(), 'MODE=bidirectional_C6_C10_v2', flush=True)\n",
                          "        print('ARCHIVE_SCAN', utc_now(), 'MODE=bidirectional_C6_plus_unbounded', flush=True)\n",
                          'scan output label')

    ast.parse(source, filename=str(GUARD))
    compile(source, str(GUARD), 'exec')
    return source


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true', help='Read-only validation and diff')
    group.add_argument('--apply', action='store_true', help='Install verified patch and JSON migration')
    args = ap.parse_args()

    old_source = GUARD.read_text(encoding='utf-8')
    new_source = patch(old_source)
    policy = json.loads(POLICY.read_text(encoding='utf-8'))
    if not isinstance(policy.get('labels'), dict) or not policy['labels']:
        raise RuntimeError('Policy lacks expected labels')
    new_policy = dict(policy)
    new_policy.pop('archive_until', None)
    if int(new_policy['step_spacing']) != 580000:
        raise RuntimeError('Unexpected step spacing; refusing change')
    source_hash = hashlib.sha256(new_source.encode()).hexdigest()
    print('Validated new archive guard syntax and all exact replacement sites')
    print('New SHA256:', source_hash)
    print('Policy:', POLICY)
    print('Existing labels:', ', '.join(sorted(policy['labels'], key=lambda x:int(x[1:]))))
    print('Training DAGs, cron line and existing archived checkpoints: unchanged')
    if args.check:
        for line in difflib.unified_diff(old_source.splitlines(), new_source.splitlines(),
                                         fromfile='paired_chefnmr_archive.py (original)',
                                         tofile='paired_chefnmr_archive.py (unbounded)', lineterm=''):
            print(line)
        print('CHECK ONLY — no files modified')
        return

    with LOCK.open('a+') as lock_fp:
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Archive scan is running; retry after its cron scan ends')
        guard_backup = GUARD.with_name(GUARD.name + SUFFIX)
        policy_backup = POLICY.with_name(POLICY.name + SUFFIX)
        for backup in (guard_backup, policy_backup):
            if backup.exists():
                raise RuntimeError(f'Backup exists; refusing to overwrite: {backup}')
        # Compare once more under the lock in case another process changed it.
        if GUARD.read_text(encoding='utf-8') != old_source or json.loads(POLICY.read_text(encoding='utf-8')) != policy:
            raise RuntimeError('Source changed since preflight; retry')
        shutil.copy2(GUARD, guard_backup)
        shutil.copy2(POLICY, policy_backup)
        temp_source = GUARD.with_name(GUARD.name + f'.new.{os.getpid()}')
        temp_policy = POLICY.with_name(POLICY.name + f'.new.{os.getpid()}')
        try:
            temp_source.write_text(new_source, encoding='utf-8')
            os.chmod(temp_source, stat.S_IMODE(GUARD.stat().st_mode))
            temp_policy.write_text(json.dumps(new_policy, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            os.chmod(temp_policy, stat.S_IMODE(POLICY.stat().st_mode))
            os.replace(temp_source, GUARD)
            os.replace(temp_policy, POLICY)
        except Exception:
            # Restore both existing files if either install step failed.
            shutil.copy2(guard_backup, GUARD)
            shutil.copy2(policy_backup, POLICY)
            raise
        finally:
            temp_source.unlink(missing_ok=True)
            temp_policy.unlink(missing_ok=True)
        print('PASS: Archive guard now has no date cutoff or checkpoint-number limit')
        print('Backups:', guard_backup, '|', policy_backup)
        print('Archive guard cron: unchanged (every 10 minutes)')
        print('Existing checkpoint files: unchanged')


if __name__ == '__main__':
    main()
