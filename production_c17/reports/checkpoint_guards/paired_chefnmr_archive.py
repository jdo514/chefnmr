#!/usr/bin/env python3
"""Crash-tolerant, cron-driven ChefNMR optimizer-step paired checkpoint archive.

C1/C2 are existing evaluation pairs, left untouched. C3-C5 preserve the
existing augmented completed-segment anchors and match reference-only snapshots.
C6-C10 are bidirectional: the first model to reach each approximate 580k-step
milestone determines its actual optimizer-step anchor. The other model is paired
with the closest stable saved checkpoint to that step. Each new milestone is
spaced from the previous actual anchor, irrespective of which model led.
Finalize only when both have passed the anchor and the pair gap is acceptable.
All source checkpoints and existing milestone archives remain untouched.

This script never edits HTCondor jobs, training configuration or existing guards.
Run from within ~/spec2mol-chefnmr/reports/checkpoint_guards/.

Commands: init, once, status, install-cron, uninstall-cron.
Run 'init' before 'once' or installing cron. No root privileges required.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import uuid

THIS = Path(__file__).resolve()
PROJECT = THIS.parents[2]
CONFIG = THIS.parent / 'paired_archive_C3_C10_policy.json'
STATE = THIS.parent / 'paired_archive_C3_C10_state'
LOCK = THIS.parent / '.paired_archive_C3_C10.lock'
CRON_MARKER = '# chefnmr-paired-archive-C3-C10-20261113'
ARCHIVE_NAME = 'paired_C3_C10_20261113'

DEFAULT = {
    'schema_version': 1,
    'reference_dir': 'logs/reference_only_disjoint_production_20261104',
    'augmented_dir': 'logs/extended_augmented_disjoint_staged_v34_20261030',
    'labels': {f'C{i}': i for i in range(3, 11)},
    'max_reference_step_gap': 25000,
    'step_spacing': 580000,
    'dynamic_target_tolerance_steps': 20000,
    'finalize_after_overshoot_steps': 25000,
    'minimum_source_age_seconds': 120,
    'minimum_checkpoint_bytes': 100000000,
    # 10-day+ return window: from Fri 13 Nov until end of Mon 23 Nov Zurich time.
    'interval_minutes': 10,
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def json_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with temp.open('x', encoding='utf8') as f:
            json.dump(value, f, sort_keys=True, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def json_read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def load_policy() -> dict:
    c = json_read(CONFIG)
    if c is None:
        raise RuntimeError(f'Missing {CONFIG}; run `init` first.')
    if c.get('schema_version') != 1 or not c.get('labels'):
        raise RuntimeError('Unexpected policy schema/labels')
    for name in ('reference_dir', 'augmented_dir'):
        p = (PROJECT / c[name]).resolve()
        if not p.is_relative_to(PROJECT) or not p.is_dir():
            raise RuntimeError(f'{name} is missing or outside the project: {p}')
    if (int(c.get('step_spacing', 580000)) < 100000 or
            int(c.get('dynamic_target_tolerance_steps', 20000)) < 1000 or
            int(c.get('dynamic_target_tolerance_steps', 20000)) > int(c['max_reference_step_gap']) or
            int(c['minimum_source_age_seconds']) < 30 or
            int(c['max_reference_step_gap']) < 1000 or
            int(c['finalize_after_overshoot_steps']) < int(c['max_reference_step_gap']) or
            int(c['minimum_checkpoint_bytes']) < 1000):
        raise RuntimeError('Invalid archiving safety limits')
    # C3-C5 remain historical fixed anchors. The guard can append C11+ labels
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
    return c


def root(c: dict, which: str) -> Path:
    return (PROJECT / c[f'{which}_dir']).resolve()


def archive_path(c: dict, which: str) -> Path:
    return root(c, which) / 'milestone_archive' / ARCHIVE_NAME


def identity(p: Path) -> tuple:
    s = p.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


def checksum(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def inspect(p: Path, c: dict) -> dict | None:
    """Own trusted Lightning checkpoints only. Uses CPU virtual/meta tensors."""
    try:
        id_before = identity(p)
        if id_before[2] < int(c['minimum_checkpoint_bytes']):
            return None
        if time.time() - p.stat().st_mtime < int(c['minimum_source_age_seconds']):
            return None
        import torch
        obj = torch.load(p, map_location='meta', mmap=True, weights_only=False)
        epoch = int(obj['epoch'])
        step = int(obj['global_step'])
        del obj
        if identity(p) != id_before:
            return None
        if step <= 0 or epoch < 0:
            return None
        return dict(path=str(p), epoch=epoch, step=step, identity=id_before)
    except (OSError, RuntimeError, KeyError, ValueError, TypeError, EOFError) as err:
        print('SKIP_SOURCE', str(p), type(err).__name__, str(err)[:130], flush=True)
        return None


def copy_verified(source: dict, dest: Path) -> dict:
    """Atomic, content-verified copy. Refuse changing sources and existing targets."""
    sp = Path(source['path'])
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise RuntimeError(f'Refusing to overwrite existing checkpoint: {dest}')
    if identity(sp) != tuple(source['identity']):
        raise RuntimeError('Source changed before archival copy')
    tmp = dest.with_name(f'.{dest.name}.{uuid.uuid4().hex}.partial')
    h = hashlib.sha256()
    n = 0
    try:
        with sp.open('rb') as r, tmp.open('xb') as w:
            while True:
                block = r.read(16 * 1024 * 1024)
                if not block:
                    break
                w.write(block)
                h.update(block)
                n += len(block)
            w.flush()
            os.fsync(w.fileno())
        if identity(sp) != tuple(source['identity']):
            raise RuntimeError('Source changed while copying; partial checkpoint discarded')
        if n != source['identity'][2]:
            raise RuntimeError('Copy has incorrect size')
        if checksum(tmp) != h.hexdigest():
            raise RuntimeError('SHA256 verification failed')
        os.replace(tmp, dest)
        return {'archive': str(dest), 'source': str(sp), 'epoch': source['epoch'],
                'step': source['step'], 'bytes': n, 'sha256': h.hexdigest(),
                'archived_at_utc': utc_now()}
    finally:
        tmp.unlink(missing_ok=True)


def restore_or_create_anchor(c: dict, label: str, seg: int) -> dict | None:
    out = archive_path(c, 'augmented')
    record = out / f'{label}.json'
    existing = json_read(record)
    if existing:
        if not Path(existing['archive']).is_file():
            raise RuntimeError(f'{label}: augmented marker exists but checkpoint missing')
        return existing
    # Only completed segment snapshots: never anchor from mutable hourly checkpoint.
    source_path = root(c, 'augmented') / f'segment_{seg:02d}' / 'last.ckpt'
    source = inspect(source_path, c) if source_path.is_file() else None
    if source is None:
        print(f'{label}: WAIT_AUGMENTED_COMPLETED_SEGMENT segment_{seg:02d}', flush=True)
        return None
    target = out / f'{label}.ckpt'
    if target.exists():
        # Crash after successful copy but before marker: verify against source.
        if target.stat().st_size != source['identity'][2] or checksum(target) != checksum(source_path):
            raise RuntimeError(f'{label}: unrecognized checkpoint at {target}')
        data = {'archive': str(target), 'source': str(source_path),
                'epoch': source['epoch'], 'step': source['step'],
                'bytes': target.stat().st_size, 'sha256': checksum(target),
                'archived_at_utc': utc_now(), 'recovered_copy_after_crash': True}
    else:
        print(f'{label}: ARCHIVE_AUG epoch={source["epoch"]} step={source["step"]}', flush=True)
        data = copy_verified(source, target)
    data['label'] = label
    data['role'] = 'augmented_anchor'
    json_write(record, data)
    return data


def candidate_roots(c: dict, which: str) -> list[Path]:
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


def dynamic_target(c: dict, label: str) -> int | None:
    """Return actual anchor when established, or next provisional milestone.

    The provisional C6 milestone is C5 + spacing; C7..C10 are computed from
    the previous ACTUAL leader checkpoint, not solely from augmented segments.
    """
    idx = int(label[1:])
    assert idx >= 6
    saved = json_read(STATE / 'anchors' / f'{label}.json')
    if saved:
        return int(saved['step'])
    prev = 'C5' if idx == 6 else f'C{idx - 1}'
    if idx == 6:
        record = json_read(archive_path(c, 'augmented') / 'C5.json')
        if record and not Path(record['archive']).is_file():
            raise RuntimeError('C5 anchor metadata exists, but checkpoint is missing')
    else:
        record = json_read(STATE / 'anchors' / f'{prev}.json')
    if record is None:
        return None
    return int(record['step']) + int(c.get('step_spacing', 580000))


def dynamic_pending_path(label: str, which: str) -> Path:
    return STATE / 'dynamic_pending' / f'{label}_{which}.json'


def read_dynamic_pending(c: dict, label: str, which: str) -> dict | None:
    pending = json_read(dynamic_pending_path(label, which))
    if pending is None:
        return None
    archived = Path(pending['archive'])
    final_ckpt = archive_path(c, which) / f'{label}.ckpt'
    if not archived.is_file() and not final_ckpt.is_file():
        raise RuntimeError(f'{label}/{which}: pending metadata but neither copy exists')
    return pending


def improve_dynamic_pending(c: dict, label: str, which: str, target: int,
                            observations: list[dict], tolerance: int | None = None) -> dict | None:
    """Keep one best-at-grid candidate per model/label. No periodic copies."""
    prev = read_dynamic_pending(c, label, which)
    tolerance = int(tolerance if tolerance is not None else c.get('dynamic_target_tolerance_steps', 20000))
    eligible = [x for x in observations if abs(x['step'] - target) <= tolerance]
    if not eligible:
        return prev
    picked = min(eligible, key=lambda x: (abs(x['step'] - target), x['step']))
    if prev and (abs(prev['step'] - target), prev['step']) <= (abs(picked['step'] - target), picked['step']):
        return prev
    final_ckpt = archive_path(c, which) / f'{label}.ckpt'
    if final_ckpt.exists():
        # After a partial finalize, the existing archive is authoritative.
        return prev
    dest = archive_path(c, which) / 'pending' / f'{label}-{which}-step{picked["step"]:010d}.ckpt'
    if dest.exists():
        # Recover crash between successful copy and metadata commit.
        if dest.stat().st_size != picked['identity'][2] or checksum(dest) != checksum(Path(picked['path'])):
            raise RuntimeError(f'{label}/{which}: unexpected or corrupt orphan candidate {dest}')
        record = dict(archive=str(dest), source=picked['path'], epoch=picked['epoch'],
                      step=picked['step'], bytes=dest.stat().st_size, sha256=checksum(dest),
                      archived_at_utc=utc_now(), recovered_copy_after_crash=True)
    else:
        record = copy_verified(picked, dest)
    record.update(label=label, which=which, target_step=target,
                  source_mtime_ns=int(picked['identity'][3]),
                  absolute_target_gap=abs(picked['step'] - target))
    json_write(dynamic_pending_path(label, which), record)
    if prev and prev['archive'] != str(dest):
        Path(prev['archive']).unlink(missing_ok=True)
    print(f'{label}: CANDIDATE_{which.upper()} step={picked["step"]} '
          f'target={target} target_gap={abs(picked["step"]-target)}', flush=True)
    return record


def make_dynamic_final(c: dict, label: str, which: str, candidate: dict) -> dict:
    """Crash-recoverable move of a verified pending snapshot to permanent archive."""
    final_ckpt = archive_path(c, which) / f'{label}.ckpt'
    old = Path(candidate['archive'])
    if not final_ckpt.is_file():
        if not old.is_file():
            raise RuntimeError(f'{label}/{which}: pending checkpoint disappeared')
        final_ckpt.parent.mkdir(parents=True, exist_ok=True)
        os.replace(old, final_ckpt)
    if final_ckpt.stat().st_size != candidate['bytes'] or checksum(final_ckpt) != candidate['sha256']:
        raise RuntimeError(f'{label}/{which}: final checkpoint failed SHA256')
    record = {**candidate, 'archive': str(final_ckpt), 'role': 'dynamic_matched',
              'finalized_at_utc': utc_now()}
    json_write(archive_path(c, which) / f'{label}.json', record)
    return record


# C17 terminal finalization: keep the optimizer-step tolerance unchanged.
def c17_terminal_source(c, which, relative=None):
    relative = relative or {
        'augmented': 'logs/extended_augmented_disjoint_continuation_20261124',
        'reference': 'logs/reference_only_disjoint_recovery_20261128',
    }[which]
    base = (PROJECT / relative).resolve()
    alternative = (
        which == 'reference'
        and relative == 'logs/diagnostic_fast_s11_20261217'
        and base.is_relative_to(PROJECT)
    )
    if base not in candidate_roots(c, which) and not alternative:
        raise RuntimeError(f'C17: terminal campaign is not in policy: {base}')
    found = []
    for result_path in sorted(base.glob('segment_[0-9][0-9]/result.json')):
        result = json_read(result_path)
        if not result or result.get('target_reached') is not True:
            continue
        if int(result['target_epochs']) != 10000 or int(result['epoch']) != 10000:
            raise RuntimeError(f'C17: unexpected terminal epoch: {result_path}')
        p = result_path.parent / 'last.ckpt'
        if Path(result['checkpoint']).resolve() != p.resolve():
            raise RuntimeError(f'C17: terminal checkpoint path mismatch: {result_path}')
        source = inspect(p, c) if p.is_file() else None
        if source is None:
            continue  # Wait for a stable final checkpoint.
        digest = result['checkpoint_sha256']
        if (source['epoch'] != int(result['epoch']) or
            source['step'] != int(result['global_step']) or
            source['identity'][2] != int(result['checkpoint_bytes']) or
            not isinstance(digest, str) or len(digest) != 64 or
            any(ch not in '0123456789abcdef' for ch in digest)):
            raise RuntimeError(f'C17: terminal result/checkpoint mismatch: {result_path}')
        import torch
        obj = torch.load(p, map_location='meta', mmap=True, weights_only=False)
        full = bool(obj.get('optimizer_states')) and bool(obj.get('state_dict'))
        del obj
        if identity(p) != tuple(source['identity']):
            continue
        if not full:
            raise RuntimeError(f'C17: terminal checkpoint lacks full state: {p}')
        found.append((source, digest, str(result_path)))
    if len(found) > 1:
        raise RuntimeError(f'C17: ambiguous terminal results for {which}')
    return found[0] if found else None



def c17_select_reference_terminal(c, target):
    from datetime import datetime

    production = PROJECT / 'logs/reference_only_disjoint_recovery_20261128'
    alternative = PROJECT / 'logs/diagnostic_fast_s11_20261217'

    selection_path = STATE / 'C17_reference_terminal_selection.json'
    selected = json_read(selection_path)

    candidates = [
        ('L40S_alternative', alternative, 0),
        ('A100_production', production, 1),
    ]

    valid = []

    for name, base, preference in candidates:
        if selected and selected['run'] != name:
            continue

        try:
            proof = c17_terminal_source(
                c, 'reference', str(base.relative_to(PROJECT))
            )

            if proof is None:
                continue

            checkpoint, digest, result_path = proof
            result = json_read(Path(result_path))

            if abs(checkpoint['step'] - target) > int(c['max_reference_step_gap']):
                raise RuntimeError('Terminal optimizer-step gap exceeds policy')

            if int(result['batch_size']) != 128 or int(result['gpus']) != 1:
                raise RuntimeError('Unexpected batch size or GPU count')

            prod_meta = json_read(production / 'campaign.json')

            if result['git_sha'] != prod_meta['chef_commit']:
                raise RuntimeError('Training code fingerprint mismatch')

            if name == 'L40S_alternative':
                alt_meta = json_read(alternative / 'campaign.json')

                # Campaign identity may differ; scientific settings must not.
                ignored = {'campaign', 'campaign_key'}
                if (
                    {k: v for k, v in prod_meta.items() if k not in ignored}
                    !=
                    {k: v for k, v in alt_meta.items() if k not in ignored}
                ):
                    raise RuntimeError('Alternative campaign configuration differs')

                original_result = json_read(
                    production / 'segment_10/result.json'
                )
                copied_result = json_read(
                    alternative / 'source_segment_10_result.json'
                )

                if original_result != copied_result:
                    raise RuntimeError('S10 provenance mismatch')

                starting = alternative / 'segment_10/last.ckpt'

                if Path(result['starting_checkpoint']).resolve() != starting.resolve():
                    raise RuntimeError('Unexpected alternative starting checkpoint')

                if Path(result_path).parent != alternative / 'segment_11':
                    raise RuntimeError('Unexpected alternative terminal segment')

                if checksum(starting) != original_result['checkpoint_sha256']:
                    raise RuntimeError('Alternative S10 checkpoint SHA256 mismatch')

            if checksum(Path(checkpoint['path'])) != digest:
                raise RuntimeError('Terminal checkpoint SHA256 mismatch')

            if identity(Path(checkpoint['path'])) != tuple(checkpoint['identity']):
                raise RuntimeError('Terminal checkpoint changed during validation')

            finished = datetime.fromisoformat(
                result['finished_utc'].replace('Z', '+00:00')
            )

            if finished.tzinfo is None:
                raise RuntimeError('Terminal finish timestamp has no timezone')

            if selected and (
                selected['sha256'] != digest
                or selected['checkpoint'] != checkpoint['path']
                or selected['step'] != checkpoint['step']
            ):
                raise RuntimeError('Previously selected checkpoint differs')

            valid.append(
                (finished, preference, name, proof)
            )

        except Exception as exc:
            if selected:
                raise
            print(
                f'C17: TERMINAL_CANDIDATE_REJECTED {name}: {exc}',
                flush=True
            )

    if not valid:
        return None

    # Earliest verified completion wins; prefer L40S if timestamps tie.
    finished, _, name, proof = min(
        valid, key=lambda x: (x[0], x[1])
    )

    checkpoint, digest, result_path = proof

    if not selected:
        json_write(selection_path, {
            'label': 'C17',
            'run': name,
            'checkpoint': checkpoint['path'],
            'result': result_path,
            'sha256': digest,
            'epoch': checkpoint['epoch'],
            'step': checkpoint['step'],
            'finished_utc': finished.isoformat(),
            'selected_at_utc': utc_now(),
            'selection_rule': 'first verified terminal completion',
        })

        print(
            f'C17: TERMINAL_REFERENCE_SELECTED {name} '
            f'step={checkpoint["step"]}',
            flush=True
        )

    return proof


def c17_preserve_terminal(c, which, proof, pending, target):
    source, digest, result_path = proof
    # Reuse the verified pending copy if it is the actual terminal checkpoint.
    if (pending is not None and pending['step'] == source['step'] and pending['epoch'] == source['epoch'] and
        pending['bytes'] == source['identity'][2] and pending['sha256'] == digest):
        record = dict(pending)
    else:
        # At equal step an hourly snapshot can differ from the final full state.
        # Preserve the true terminal checkpoint without overwriting any archive.
        final = archive_path(c, which) / 'C17.ckpt'
        if final.exists():
            raise RuntimeError(f'C17/{which}: existing final archive differs from terminal result')
        dest = archive_path(c, which) / 'pending' / f'C17-{which}-terminal-step{source["step"]:010d}.ckpt'
        if dest.exists():
            if dest.stat().st_size != source['identity'][2] or checksum(dest) != digest:
                raise RuntimeError(f'C17/{which}: unexpected terminal pending file {dest}')
            record = dict(archive=str(dest), source=source['path'], epoch=source['epoch'],
                          step=source['step'], bytes=dest.stat().st_size, sha256=digest,
                          archived_at_utc=utc_now(), recovered_copy_after_crash=True)
        else:
            record = copy_verified(source, dest)
            if record['sha256'] != digest:
                raise RuntimeError(f'C17/{which}: terminal result SHA256 mismatch')
        record.update(label='C17', which=which, target_step=target,
                      source_mtime_ns=int(source['identity'][3]),
                      absolute_target_gap=abs(source['step'] - target))
    record['terminal_result'] = result_path
    record['terminal_checkpoint'] = source['path']
    record['terminal_sha256'] = digest
    json_write(dynamic_pending_path('C17', which), record)
    # Any superseded pending file is deliberately retained for audit.
    return record


def c17_terminal_pair(c, label, target, leader, pending):
    if label != 'C17':
        return None
    if not (STATE / 'pairs' / 'C16.json').is_file():
        return None
    ref = c17_select_reference_terminal(c, target)
    if ref is None:
        return None
    aug = c17_terminal_source(c, 'augmented')
    if aug is None:
        return None
    if leader != 'augmented' or aug[0]['step'] != target or target != 9981780:
        raise RuntimeError('C17: terminal augmented checkpoint is not the established anchor')
    gap = abs(aug[0]['step'] - ref[0]['step'])
    if gap > int(c['max_reference_step_gap']):
        raise RuntimeError(f'C17: terminal gap {gap} exceeds existing policy')
    return {which: c17_preserve_terminal(c, which, proof, pending[which], target)
            for which, proof in (('augmented', aug), ('reference', ref))}


def handle_dynamic(c: dict, label: str, target: int,
                   snapshots: dict[str, list[dict]]) -> None:
    existing = json_read(STATE / 'pairs' / f'{label}.json')
    if existing:
        return
    latest = {which: max((x['step'] for x in rows), default=-1)
              for which, rows in snapshots.items()}
    marker = STATE / 'anchors' / f'{label}.json'
    anchor = json_read(marker)
    pending = {}
    if anchor is None:
        # First arrival to the provisional neighborhood sets the exact target.
        # Copy before recording the winner, protecting overwritten hourly files.
        initial = {which: improve_dynamic_pending(c, label, which, target,
                                                  snapshots[which])
                   for which in ('augmented', 'reference')}
        contenders = [(which, rec) for which, rec in initial.items() if rec]
        if not contenders:
            note = ('WARNING_NO_CANDIDATE' if any(
                step > target + int(c.get('dynamic_target_tolerance_steps', 20000))
                for step in latest.values()) else 'WAIT_BOTH')
            print(f'{label}: {note} provisional_target={target} '
                  f'aug_latest={latest["augmented"]} ref_latest={latest["reference"]}', flush=True)
            return
        # If both candidates are discovered in one scan, select the earlier
        # source-file write, NOT simply the augmented model.
        leader, record = min(contenders, key=lambda v: (
            v[1].get('source_mtime_ns', 0), v[1]['archived_at_utc'], v[0]))
        anchor = {'label': label, 'which': leader, 'step': record['step'],
                  'epoch': record['epoch'], 'nominal_step': target,
                  'source': record['source'], 'selected_at_utc': utc_now()}
        json_write(marker, anchor)
        print(f'{label}: ANCHOR_{leader.upper()} actual_step={anchor["step"]} '
              f'nominal={target}', flush=True)
    target = int(anchor['step'])
    leader = anchor['which']
    follower = 'reference' if leader == 'augmented' else 'augmented'
    pending[leader] = read_dynamic_pending(c, label, leader)
    if pending[leader] is None:
        raise RuntimeError(f'{label}: recorded anchor but leader checkpoint missing')
    if pending[leader]['step'] != target:
        raise RuntimeError(f'{label}: anchored checkpoint step mismatch')
    if label == 'C17':
        pending[follower] = read_dynamic_pending(c, label, follower)
        threshold = target + int(c['finalize_after_overshoot_steps'])
        max_gap = int(c['max_reference_step_gap'])

        terminal = c17_terminal_pair(c, label, target, leader, pending)

        if terminal is None:
            print(
                f'{label}: WAIT_VERIFIED_TERMINAL_REFERENCE '
                f'aug_latest={latest["augmented"]} '
                f'ref_latest={latest["reference"]}',
                flush=True
            )
            return

        pending = terminal
        gap = abs(pending['augmented']['step'] - pending['reference']['step'])
        terminal_finalization = True

        print(
            f'{label}: TERMINAL_FINALIZATION gap={gap}; '
            f'both target epochs reached',
            flush=True
        )
    else:
        pending[follower] = improve_dynamic_pending(
            c, label, follower, target, snapshots[follower],
            tolerance=int(c['max_reference_step_gap']))
        if pending[follower] is None:
            note = 'WARNING_FOLLOWER_PASSED' if latest[follower] > target + int(c['max_reference_step_gap']) else 'WAIT_FOLLOWER'
            print(f'{label}: {note} anchor={leader} target={target} '
                  f'aug_latest={latest["augmented"]} ref_latest={latest["reference"]}', flush=True)
            return
        gap = abs(pending['augmented']['step'] - pending['reference']['step'])
        max_gap = int(c['max_reference_step_gap'])
        if gap > max_gap:
            print(f'{label}: GAP_TOO_LARGE gap={gap} max={max_gap}; retaining candidates', flush=True)
            return
        threshold = target + int(c['finalize_after_overshoot_steps'])
        terminal_finalization = False
        if any(latest[which] < threshold for which in ('augmented', 'reference')):
            terminal = c17_terminal_pair(c, label, target, leader, pending)
            if terminal is None:
                print(f'{label}: PAIR_PENDING gap={gap} target={target} '
                      f'waiting_until_both_pass={threshold} '
                      f'aug_latest={latest["augmented"]} ref_latest={latest["reference"]}', flush=True)
                return
            pending = terminal
            gap = abs(pending['augmented']['step'] - pending['reference']['step'])
            terminal_finalization = True
            print(f'{label}: TERMINAL_FINALIZATION gap={gap}; both target epochs reached', flush=True)
    aug = make_dynamic_final(c, label, 'augmented', pending['augmented'])
    ref = make_dynamic_final(c, label, 'reference', pending['reference'])
    pair = {'label': label, 'anchor_model': leader,
            'target_optimizer_step': target, 'nominal_optimizer_step': anchor['nominal_step'],
            'optimizer_step_gap': gap, 'relative_gap_pct': 100*gap/target,
            'augmented': aug, 'reference': ref, 'completed_at_utc': utc_now(),
            'method': 'first arrival anchor, followed by closest saved checkpoint from other model',
            'note': 'Anchor model can switch between milestones; optimizer steps, not epochs.'}
    if terminal_finalization:
        pair.update(method='terminal checkpoints at completed target epochs within existing optimizer-step tolerance',
                    note='C17 only: no future closer checkpoint after both campaigns reach target epochs.',
                    terminal_finalization=True, normal_overshoot_threshold=threshold,
                    max_reference_step_gap=max_gap)
    json_write(STATE / 'pairs' / f'{label}.json', pair)
    for which in ('augmented', 'reference'):
        dynamic_pending_path(label, which).unlink(missing_ok=True)
        Path(pending[which]['archive']).unlink(missing_ok=True)
    print(f'{label}: PAIRED anchor={leader} target={target} aug={aug["step"]} '
          f'ref={ref["step"]} gap={gap}', flush=True)


def best_pending(c: dict, label: str) -> dict | None:
    pending = json_read(STATE / 'pending' / f'{label}.json')
    if pending and not Path(pending['archive']).exists() and not (archive_path(c, 'reference') / f'{label}.ckpt').exists():
        raise RuntimeError(f'{label}: pending metadata exists but file is missing')
    return pending


def update_best_reference(c: dict, label: str, target_step: int,
                          snapshots: list[dict]) -> dict | None:
    pending = best_pending(c, label)
    max_gap = int(c['max_reference_step_gap'])
    eligible = [d for d in snapshots if abs(d['step'] - target_step) <= max_gap]
    if not eligible:
        return pending
    # Pair by absolute optimizer-step distance; lower step breaks ties.
    picked = min(eligible, key=lambda x: (abs(x['step'] - target_step), x['step']))
    if pending and abs(pending['step'] - target_step) <= abs(picked['step'] - target_step):
        return pending
    out = archive_path(c, 'reference') / 'pending'
    tmp_target = out / f'{label}-refstep{picked["step"]:010d}.ckpt'
    if tmp_target.exists():
        if not pending or pending['archive'] != str(tmp_target):
            raise RuntimeError(f'{label}: unexpected pre-existing pending snapshot {tmp_target}')
        return pending
    print(f'{label}: BETTER_REFERENCE step={picked["step"]} gap={abs(picked["step"] - target_step)}', flush=True)
    data = copy_verified(picked, tmp_target)
    data.update({'label': label, 'target_step': target_step,
                 'absolute_step_gap': abs(picked['step'] - target_step)})
    json_write(STATE / 'pending' / f'{label}.json', data)
    if pending and pending['archive'] != str(tmp_target):
        Path(pending['archive']).unlink(missing_ok=True)
    return data


def finalize(c: dict, label: str, aug: dict, pending: dict,
             latest_reference_step: int) -> None:
    target_step = aug['step']
    threshold = int(c['finalize_after_overshoot_steps'])
    if latest_reference_step < target_step + threshold:
        print(f'{label}: BEST_PENDING gap={pending["absolute_step_gap"]} '
              f'waiting_until_reference_step={target_step + threshold}', flush=True)
        return
    dest = archive_path(c, 'reference') / f'{label}.ckpt'
    old = Path(pending['archive'])
    if not dest.exists():
        if not old.is_file():
            raise RuntimeError(f'{label}: no pending checkpoint to finalize')
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(old, dest)
    if dest.stat().st_size != pending['bytes'] or checksum(dest) != pending['sha256']:
        raise RuntimeError(f'{label}: final reference checkpoint failed SHA256')
    reference = {**pending, 'archive': str(dest), 'finalized_at_utc': utc_now()}
    json_write(archive_path(c, 'reference') / f'{label}.json', reference)
    pair = {'label': label, 'optimizer_step_gap': abs(aug['step'] - reference['step']),
            'relative_gap_pct': 100 * abs(aug['step'] - reference['step']) / aug['step'],
            'augmented': aug, 'reference': reference, 'completed_at_utc': utc_now(),
            'method': 'nearest stable observed reference checkpoint to completed augmented segment checkpoint',
            'note': 'Paired by optimizer updates, not training epoch. Only observed saved checkpoints can be compared.'}
    json_write(STATE / 'pairs' / f'{label}.json', pair)
    (STATE / 'pending' / f'{label}.json').unlink(missing_ok=True)
    old.unlink(missing_ok=True)
    print(f'{label}: PAIRED step_gap={pair["optimizer_step_gap"]} '
          f'({pair["relative_gap_pct"]:.3f}%)', flush=True)


def once() -> None:
    c = load_policy()
    with LOCK.open('a+') as fp:
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('ARCHIVING_ALREADY_RUNNING', flush=True)
            return
        STATE.mkdir(parents=True, exist_ok=True)
        print('ARCHIVE_SCAN', utc_now(), 'MODE=bidirectional_C6_plus_unbounded', flush=True)
        aug_map = {}
        # C3-C5: backward-compatible with old archived augmented anchors.
        for label, seg in sorted(c['labels'].items(), key=lambda kv: kv[1]):
            if int(label[1:]) > 5:
                continue
            if (STATE / 'pairs' / f'{label}.json').exists():
                continue
            aug = restore_or_create_anchor(c, label, seg)
            if aug is not None:
                aug_map[label] = aug
        if aug_map:
            refs = reference_candidates(c)
            newest_step = max((r['step'] for r in refs), default=-1)
            print(f'NEWEST_STABLE_REFERENCE_STEP {newest_step}', flush=True)
            for label, aug in aug_map.items():
                if (STATE / 'pairs' / f'{label}.json').exists():
                    continue
                final_meta = json_read(archive_path(c, 'reference') / f'{label}.json')
                # Recover if process died between moving the pending snapshot
                # to final path and writing its marker.
                final_ckpt = archive_path(c, 'reference') / f'{label}.ckpt'
                if final_meta is None and final_ckpt.exists():
                    pending_recover = best_pending(c, label)
                    if pending_recover is None:
                        raise RuntimeError(f'{label}: existing unindexed final checkpoint {final_ckpt}')
                    finalize(c, label, aug, pending_recover, newest_step)
                    final_meta = json_read(archive_path(c, 'reference') / f'{label}.json')
                if final_meta:
                    # Recovery: finalized both copies before pair metadata was written.
                    if not Path(final_meta['archive']).is_file():
                        raise RuntimeError(f'{label}: reference marker exists but checkpoint missing')
                    pair = {'label': label, 'optimizer_step_gap': abs(aug['step'] - final_meta['step']),
                            'relative_gap_pct': 100 * abs(aug['step'] - final_meta['step']) / aug['step'],
                            'augmented': aug, 'reference': final_meta, 'completed_at_utc': utc_now(),
                            'method': 'nearest stable observed reference checkpoint'}
                    json_write(STATE / 'pairs' / f'{label}.json', pair)
                    (STATE / 'pending' / f'{label}.json').unlink(missing_ok=True)
                    continue
                pending = update_best_reference(c, label, aug['step'], refs)
                if pending is not None:
                    finalize(c, label, aug, pending, newest_step)
                elif newest_step > aug['step'] + int(c['max_reference_step_gap']):
                    print(f'{label}: MISSED_NO_CLOSE_REFERENCE_CURRENTLY_AVAILABLE '
                          f'target={aug["step"]} newest={newest_step}', flush=True)
                else:
                    print(f'{label}: WAIT_REFERENCE target={aug["step"]} newest={newest_step}', flush=True)
        # C6 onward: first arrival may establish the NEXT anchor even while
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
        complete = sum((STATE / 'pairs' / f'{label}.json').is_file() for label in c['labels'])
        json_write(STATE / 'heartbeat.json', {'at_utc': utc_now(), 'complete_pairs': complete,
                                             'requested_pairs': len(c['labels'])})
        print(f'END_SCAN paired={complete}/{len(c["labels"])}', flush=True)


def init() -> None:
    if CONFIG.exists():
        c = json_read(CONFIG)
        changed = False
        for key in ('step_spacing', 'dynamic_target_tolerance_steps'):
            if key not in c:
                c[key] = DEFAULT[key]
                changed = True
        if changed:
            json_write(CONFIG, c)
            print('CONFIG_EXTENDED_FOR_BIDIRECTIONAL_C6_C10', CONFIG)
        else:
            print('CONFIG_UNCHANGED', CONFIG)
        print(CONFIG.read_text())
        return
    json_write(CONFIG, DEFAULT)
    print('CREATED', CONFIG)
    print(CONFIG.read_text())


def status() -> None:
    c = load_policy()
    print('MODE', 'C3-C5 fixed anchors; C6+ bidirectional first-arrival anchors; manual stop only')
    print('POLICY', CONFIG)
    print('END', 'MANUAL_STOP_ONLY')
    beat = json_read(STATE / 'heartbeat.json')
    print('LAST_SCAN', beat['at_utc'] if beat else 'none')
    print('CRON_MARKER', CRON_MARKER)
    for label, seg in sorted(c['labels'].items(), key=lambda kv: kv[1]):
        pair = json_read(STATE / 'pairs' / f'{label}.json')
        if pair:
            print(f'{label}: PAIR aug_step={pair["augmented"]["step"]:,} '
                  f'ref_step={pair["reference"]["step"]:,} '
                  f'gap={pair["optimizer_step_gap"]:,} ({pair["relative_gap_pct"]:.3f}%)')
            continue
        aug = json_read(archive_path(c, 'augmented') / f'{label}.json')
        pending = json_read(STATE / 'pending' / f'{label}.json')
        if aug and pending:
            print(f'{label}: WAIT_MATCH_FINALIZATION aug_step={aug["step"]:,} '
                  f'best_ref_step={pending["step"]:,} gap={pending["absolute_step_gap"]:,}')
        elif aug:
            print(f'{label}: WAIT_REFERENCE aug_step={aug["step"]:,} (augmented safely archived)')
        elif int(label[1:]) <= 5:
            print(f'{label}: WAIT_AUGMENTED segment_{seg:02d}/last.ckpt')
        else:
            target = dynamic_target(c, label)
            dp_aug = read_dynamic_pending(c, label, 'augmented')
            dp_ref = read_dynamic_pending(c, label, 'reference')
            print(f'{label}: TARGET={target if target else "WAIT_C5"} '
                  f'aug={dp_aug["step"] if dp_aug else "WAIT"} '
                  f'ref={dp_ref["step"] if dp_ref else "WAIT"}')


def cron_line(c: dict) -> str:
    py = PROJECT / 'venv/bin/python'
    if not py.is_file():
        raise RuntimeError(f'Python executable missing: {py}')
    log = STATE / 'cron.log'
    # Preserve non-empty crontab, use absolute paths and explicit 'cd'.
    every = int(c['interval_minutes'])
    if not 1 <= every <= 59:
        raise RuntimeError('interval_minutes must be 1..59')
    command = f'cd {shlex.quote(str(PROJECT))} && {shlex.quote(str(py))} {shlex.quote(str(THIS))} once >> {shlex.quote(str(log))} 2>&1'
    return f'*/{every} * * * * {command} {CRON_MARKER}'


def modify_cron(install: bool) -> None:
    crontab = shutil.which('crontab')
    if crontab is None:
        raise RuntimeError('crontab command not found; no scheduler installed')
    old = subprocess.run([crontab, '-l'], text=True, capture_output=True)
    if old.returncode != 0 and 'no crontab' not in (old.stdout + old.stderr).lower():
        raise RuntimeError('Could not read crontab: ' + (old.stdout + old.stderr).strip())
    lines = [line for line in old.stdout.splitlines() if CRON_MARKER not in line]
    if install:
        policy = load_policy()
        STATE.mkdir(parents=True, exist_ok=True)
        lines.append(cron_line(policy))
    result = subprocess.run([crontab, '-'], input='\n'.join(lines) + '\n', text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError('crontab update failed: ' + (result.stderr + result.stdout))
    print('CRON_INSTALLED' if install else 'CRON_UNINSTALLED', CRON_MARKER)


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('action', choices=['init', 'once', 'status', 'install-cron', 'uninstall-cron'])
    args = a.parse_args()
    if args.action == 'init':
        init()
    elif args.action == 'once':
        once()
    elif args.action == 'status':
        status()
    elif args.action == 'install-cron':
        modify_cron(True)
    elif args.action == 'uninstall-cron':
        modify_cron(False)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'PAIRED_ARCHIVE_ERROR: {exc}', file=sys.stderr, flush=True)
        raise
