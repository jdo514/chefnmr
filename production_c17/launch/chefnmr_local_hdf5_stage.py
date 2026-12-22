#!/usr/bin/env python3
"""Guarded ChefNMR HDF5 staging/probe for a future correctly-sized HTCondor job.

Read-only by default. This script DOES NOT modify a submitted DAG or train a model.
Stage only from a job that requested sufficient disk. It prints the dataset directory
for use in a future launcher. No persistent cache is retained between jobs.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

GIB = 1024 ** 3
DEFAULT_SHA = 'd71614feb17fd0e5d9e8c4f856a7c01e7141e063a0bb37cff99562c78af420e9'


def parse_request_disk(ad):
    if not ad or not Path(ad).is_file():
        return None
    for line in Path(ad).read_text(errors='replace').splitlines():
        m = re.match(r'^\s*RequestDisk\s*=\s*(\d+)\s*(?:#.*)?$', line, re.I)
        if m:
            return int(m.group(1)) * 1024  # HTCondor RequestDisk is in KiB.
    return None


def sha_file(p):
    digest = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--scratch', type=Path, default=Path(os.environ.get('_CONDOR_SCRATCH_DIR', '/nonexistent')))
    p.add_argument('--request-disk-kib', type=int, help='Use when _CONDOR_JOB_AD is unavailable, e.g. 3145728 for current 3 GiB request')
    p.add_argument('--min-spare-gib', type=float, default=10)
    p.add_argument('--expected-sha256', default=DEFAULT_SHA)
    p.add_argument('--stage', action='store_true', help='Actually copy after successful preflight (default: CHECK ONLY)')
    a = p.parse_args()
    src = a.source.expanduser().resolve(strict=True)
    scratch = a.scratch.expanduser().resolve(strict=True)
    if not src.is_file():
        raise SystemExit('ERROR: source must be the existing molecules.h5 file')
    if src.name != 'molecules.h5':
        raise SystemExit('ERROR: expected input basename molecules.h5')
    if not scratch.is_dir():
        raise SystemExit('ERROR: scratch directory unavailable')
    # Do not stage into the shared source directory or root outside the job scratch.
    if scratch == src.parent or scratch in src.parents:
        raise SystemExit('ERROR: scratch is source directory or its parent')
    diskbytes = (int(a.request_disk_kib) * 1024 if a.request_disk_kib is not None
                 else parse_request_disk(os.environ.get('_CONDOR_JOB_AD')))
    size = src.stat().st_size
    free = shutil.disk_usage(scratch).free
    min_needed = size + int(a.min_spare_gib * GIB)
    alloc_needed = size + 4 * GIB  # modest allowance for job logs and scratch metadata
    status = dict(source=str(src), scratch=str(scratch), size_gib=round(size/GIB, 2),
                  scratch_free_gib=round(free/GIB, 2), request_disk_gib=(round(diskbytes/GIB,2) if diskbytes else None),
                  minimum_free_gib=round(min_needed/GIB,2), minimum_alloc_gib=round(alloc_needed/GIB,2))
    reasons = []
    if diskbytes is None:
        reasons.append('RequestDisk unavailable: supply --request-disk-kib or run inside HTCondor with _CONDOR_JOB_AD')
    elif diskbytes < alloc_needed:
        reasons.append('HTCondor allocated disk smaller than 42.7 GB HDF5 plus 4 GiB safety allowance')
    if free < min_needed:
        reasons.append('Physical scratch free space insufficient for HDF5 plus spare space')
    status['stage_allowed'] = not reasons
    status['reasons'] = reasons
    print(json.dumps(status, indent=2), flush=True)
    if not a.stage:
        return 0  # preflight does not modify anything
    if reasons:
        print('STAGING_SKIPPED: allocation or free-space guard failed; use NFS source', file=sys.stderr)
        print('DATA_DIR=' + str(src.parent), flush=True)
        return 0  # safe fallback, intended for use in a future launcher
    target_dir = scratch / 'chefnmr_stage'
    target_dir.mkdir(exist_ok=True)
    target = target_dir / 'molecules.h5'
    tmp = target_dir / 'molecules.h5.incomplete'
    if target.exists():
        if target.stat().st_size == size and sha_file(target) == a.expected_sha256:
            print('STAGING_VERIFIED_EXISTING: ' + str(target), flush=True)
            print('DATA_DIR=' + str(target_dir), flush=True)
            return 0
        raise SystemExit('ERROR: existing local file failed integrity check, refuse overwrite')
    if tmp.exists():
        tmp.unlink()  # only our private scratch working file
    digest = hashlib.sha256()
    try:
        with src.open('rb') as inf, tmp.open('xb') as outf:
            for block in iter(lambda: inf.read(8*1024*1024), b''):
                outf.write(block)
                digest.update(block)
            outf.flush()
            os.fsync(outf.fileno())
        if tmp.stat().st_size != size or digest.hexdigest() != a.expected_sha256:
            raise RuntimeError('staged copy failed original SHA256 verification')
        os.replace(tmp, target)
        print('STAGING_VERIFIED: ' + str(target), flush=True)
        print('DATA_DIR=' + str(target_dir), flush=True)
    finally:
        if tmp.exists():
            tmp.unlink()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
