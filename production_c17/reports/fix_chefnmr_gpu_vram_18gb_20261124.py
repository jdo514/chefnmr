#!/usr/bin/env python3
"""Change ChefNMR continuation submit-file GPU VRAM minimum 38000 -> 18000 MiB.

Covers ALL 144 one-/two-GPU S01+ candidates across two already generated DAGs
plus the TWO launch generators to stop the requirement recurring. Creates
backups and a manifest; does not touch the schedd queue, DAG, checkpoints,
trainer scripts, training parameters, archive guard or evaluation scheduler.

FIRST edit queued jobs separately using condor_qedit (command in assistant reply).

Usage:
  python reports/fix_chefnmr_gpu_vram_18gb_20261124.py --check
  python reports/fix_chefnmr_gpu_vram_18gb_20261124.py --apply
  python reports/fix_chefnmr_gpu_vram_18gb_20261124.py --check
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

OLD = 'gpus_minimum_memory = 38000'
NEW = 'gpus_minimum_memory = 18000'
CAMPAIGNS = {
    'reference_only_disjoint_continuation_20261124': 48,
    'extended_augmented_disjoint_continuation_20261124': 24,
}
GENERATORS = [
    'launch/reference_training_continuation_v2/make_campaign.py',
    'launch/disjoint_training_staged_v3_4/make_campaign.py',
]
BACKUP = 'reports/gpu_vram_38_to_18_backup_20261124'


def sha(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def targets(base: Path):
    fs = []
    for name, segments in CAMPAIGNS.items():
        root = base / 'logs' / name
        meta = json.loads((root / 'campaign.json').read_text())
        assert meta['campaign'] == name, f'Unexpected metadata for {name}'
        assert meta['segments'] == segments, f'Unexpected segment count {name}: {meta["segments"]}'
        assert (root/'campaign.dag').is_file(), f'Missing DAG for {name}'
        for seg in range(1, segments + 1):
            for gpu in (1, 2):
                target = root/'condor'/f'S{seg:02d}_{gpu}.sub'
                assert target.is_file(), f'Missing {target}'
                contents = target.read_text()
                assert f'request_gpus = {gpu}' in contents, f'Incorrect GPU candidate: {target}'
                assert contents.count(OLD) + contents.count(NEW) == 1, f'Unexpected GPU VRAM directive: {target}'
                fs.append(target)
    for path in GENERATORS:
        target = base/path
        assert target.is_file(), f'Missing generator {target}'
        contents = target.read_text()
        assert contents.count(OLD) + contents.count(NEW) == 1, f'Unexpected GPU VRAM directive: {target}'
        fs.append(target)
    assert len(fs) == (48 + 24)*2 + 2, f'Unexpected file count: {len(fs)}'
    return fs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    act = parser.add_mutually_exclusive_group(required=True)
    act.add_argument('--check', action='store_true')
    act.add_argument('--apply', action='store_true')
    parser.add_argument('--base', type=Path, default=Path.home()/'spec2mol-chefnmr')
    args = parser.parse_args()
    base = args.base.expanduser().resolve(strict=True)
    fs = targets(base)
    old = [f for f in fs if OLD in f.read_text()]
    new = [f for f in fs if NEW in f.read_text()]
    print(f'GPU_VRAM_FILE_PREFLIGHT total={len(fs)} old_38000={len(old)} new_18000={len(new)}')
    print('Campaign submit files:',len(fs)-2,'; generators: 2')
    if args.check:
        print('CHECK_ONLY — no changes made')
        if not old:
            print('PASS: all 144 DAG submit files and both generators request 18000 MiB')
        return
    if not old:
        print('ALREADY_APPLIED — nothing changed')
        return
    backup = base/BACKUP
    if backup.exists():
        raise RuntimeError(f'Backup directory already exists, not overwriting: {backup}')
    backup.mkdir(parents=True)
    records = []
    # Every file is copied before any live modification.
    for f in old:
        rel = f.relative_to(base)
        dest = backup/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
        records.append({'path':str(rel), 'sha256_before':sha(f), 'backup':str(dest.relative_to(base))})
    # A DAGMan job only reads an individual .sub when it is submitted;
    # already queued jobs MUST ALSO BE MODIFIED VIA condor_qedit.
    for f in old:
        src = f.read_text()
        assert src.count(OLD) == 1
        f.write_text(src.replace(OLD, NEW, 1))
    manifest = {
        'date_utc': datetime.now(timezone.utc).isoformat(),
        'change': 'gpus_minimum_memory = 38000 -> 18000 (MiB per GPU)',
        'reason': 'Previously established ChefNMR GPU VRAM requirement <= 18 GiB',
        'note': 'Does not alter already-queued jobs; run condor_qedit separately',
        'campaigns': CAMPAIGNS,
        'records': records,
    }
    (backup/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if any(OLD in p.read_text() for p in targets(base)):
        raise RuntimeError('Post-patch verification failed')
    print(f'PASS: patched {len(old)} files; all 144 submit files and 2 generators now request 18000 MiB')
    print(f'BACKUPS_AND_AUDIT: {backup}')
    print('REMINDER: verify CURRENT queue jobs via condor_q; .sub edits affect later submissions only')


if __name__=='__main__':
    main()
