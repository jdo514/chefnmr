#!/usr/bin/env python3
"""ChefNMR unbounded matched-checkpoint evaluation scheduler (harmonized SpecTeach).

Read-only by default. Uses the existing archive metadata (does not alter
training or the archive guard), original validated benchmark launcher, and
one sequential GPU HTCondor worker per newly completed matched pair.

Usage (run in ~/spec2mol-chefnmr on indium):
  ./venv/bin/python launch/chefnmr_stageB/schedule_chefnmr_paired_unbounded_v3.py status
  ./venv/bin/python launch/chefnmr_stageB/schedule_chefnmr_paired_unbounded_v3.py once
  ./venv/bin/python launch/chefnmr_stageB/schedule_chefnmr_paired_unbounded_v3.py once --submit
  ./venv/bin/python launch/chefnmr_stageB/schedule_chefnmr_paired_unbounded_v3.py watch --submit --interval 300

The scheduler is deliberately fail-closed: a partially prepared or submitted
run needs inspection rather than automatic duplicate submission. C3 evaluates
only corrected SpecTeach (BMRB100 already evaluated); C4 onward evaluate both. The archive guard must independently support C11+.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

AUG_ROOT = 'logs/extended_augmented_disjoint_staged_v34_20261030'
REF_ROOT = 'logs/reference_only_disjoint_production_20261104'
ARCHIVE_REL = 'milestone_archive/paired_C3_C10_20261113'
POLICY_REL = 'reports/checkpoint_guards/paired_archive_C3_C10_policy.json'
LAUNCHER_REL = 'launch/chefnmr_stageB/chefnmr_experimental_benchmark_sequential.py'
SPECTEACH_REL = 'data/external_evaluation/specteach_chefnmr_graph_rebinned_v1'
BMRB_REL = 'data/external_evaluation/bmrb100_chefnmr_full_v1'
C1_REL = 'logs/experimental_comparisons/c1_specteach_c13_rebinned_20261111'
STATE_REL = 'logs/comparison_checkpoints/experimental_scheduler_v2'
SCHEDD = 'condor-ap-lts.nmrbox.org'
CFG_VALUES = (0, 1, 2)
MODELS = ('augmented', 'reference')


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def out(message):
    print(f'[{utcnow()}] {message}', flush=True)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f'.tmp.{os.getpid()}')
    with temp.open('x', encoding='utf-8') as f:
        json.dump(obj, f, sort_keys=True, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def checked_cmd(args, cwd, capture=False):
    out('EXEC: ' + shlex.join([str(x) for x in args]))
    p = subprocess.run([str(x) for x in args], cwd=cwd, text=True,
                       capture_output=capture, check=False)
    if capture:
        if p.stdout:
            print(p.stdout, end='')
        if p.stderr:
            print(p.stderr, end='', file=sys.stderr)
    if p.returncode:
        raise RuntimeError(f'Command exited {p.returncode}: {shlex.join([str(x) for x in args])}')
    return p.stdout if capture else ''


def path_from_record(root, record):
    p = Path(str(record['archive'])).expanduser()
    if not p.is_absolute():
        p = root / p
    return p.resolve()


def official_pairs(root):
    guard = root / 'reports/checkpoint_guards/paired_chefnmr_archive.py'
    python = root / 'venv/bin/python'
    if not guard.is_file() or not python.is_file():
        raise RuntimeError('Archive guard or Python executable missing')
    p = subprocess.run([str(python), str(guard), 'status'], cwd=root,
                       text=True, capture_output=True, check=False)
    if p.returncode:
        raise RuntimeError(f'Archive guard status failed: {p.stderr.strip()}')
    # Do not infer readiness simply because both JSON files exist. The archive
    # guard is the authority for whether a pair has been fully finalized.
    statuses = dict(re.findall(r'(?m)^(C(?:[3-9]|[1-9][0-9]+)):\s*(PAIR|WAIT_[A-Z_]+|TARGET=)', p.stdout))
    if 'C3' not in statuses:
        raise RuntimeError('Archive guard status did not contain C3')
    return statuses


def inspect_pairs(root, verify_hashes=False):
    guard_statuses = official_pairs(root)
    policy = read_json(root / POLICY_REL)
    assert int(policy['schema_version']) == 1
    min_bytes = int(policy['minimum_checkpoint_bytes'])
    age = int(policy['minimum_source_age_seconds'])
    max_gap = int(policy['max_reference_step_gap'])
    base_dirs = {'augmented': root / AUG_ROOT, 'reference': root / REF_ROOT}
    rows = []
    # Discover all milestones reported by the archive guard, including C11+.
    # Require a continuous sequence so a malformed/partial status report
    # cannot cause a later checkpoint to be silently skipped.
    highest = max(int(label[1:]) for label in guard_statuses)
    missing = [f'C{i}' for i in range(3, highest + 1)
               if f'C{i}' not in guard_statuses]
    if missing:
        raise RuntimeError(f'Archive status is missing milestones: {missing}')
    for i in range(3, highest + 1):
        label = f'C{i}'
        rec = {}
        for model, dirname in base_dirs.items():
            meta = dirname / ARCHIVE_REL / f'{label}.json'
            if meta.is_file():
                d = read_json(meta)
                if d.get('label') != label or not all(k in d for k in ('archive','step','epoch','bytes','sha256')):
                    raise RuntimeError(f'Invalid {label} {model} archive metadata: {meta}')
                chk = path_from_record(root, d)
                if not chk.is_file() or chk.stat().st_size != int(d['bytes']) or chk.stat().st_size < min_bytes:
                    raise RuntimeError(f'Invalid/missing archived checkpoint: {chk}')
                if time.time() - chk.stat().st_mtime < age:
                    out(f'{label} {model} archive is still too recent to evaluate')
                    rec[model] = None
                    continue
                if verify_hashes and sha256(chk) != d['sha256']:
                    raise RuntimeError(f'Archive hash mismatch: {label} {model} {chk}')
                rec[model] = dict(path=chk, step=int(d['step']), epoch=int(d['epoch']),
                                  sha256=d['sha256'], meta=meta)
            else:
                rec[model] = None
        a, r = rec['augmented'], rec['reference']
        metadata_complete = a is not None and r is not None
        ready = metadata_complete and guard_statuses.get(label) == 'PAIR'
        # Both archive records can exist before the guard finalizes a pair.
        # Calculate the gap independently of readiness so WAIT_FINALIZED does
        # not attempt to compare None against an integer.
        gap = abs(a['step'] - r['step']) if metadata_complete else None
        if ready and gap > max_gap:
            raise RuntimeError(f'{label} step gap {gap} exceeds policy maximum {max_gap}')
        status = ('PAIR' if ready else 'WAIT_FINALIZED' if metadata_complete else
                  'WAIT_REFERENCE' if a else 'WAIT_AUGMENTED' if r else 'WAIT_BOTH')
        rows.append(dict(label=label, augmented=a, reference=r, ready=ready, gap=gap, status=status))
    return rows


def run_label(pair):
    a, r = pair['augmented'], pair['reference']
    return f'paired_{pair["label"].lower()}_aug{a["epoch"]}_ref{r["epoch"]}_c13harmonized_cfg012_v2'


def run_dir(root, pair):
    return root / 'logs/experimental_comparisons' / run_label(pair)


def node_names(label):
    datasets = ('specteach',) if label == 'C3' else ('specteach', 'bmrb100')
    return [f'{ds}_{model}_cfg{cfg}' for model in MODELS for ds in datasets for cfg in CFG_VALUES]


def valid_prepared_run(root, pair, manifest):
    run = run_dir(root, pair)
    m = read_json(manifest)
    wanted_datasets = {'specteach'} if pair['label'] == 'C3' else {'specteach', 'bmrb100'}
    if set(m.get('datasets', {})) != wanted_datasets:
        raise RuntimeError(f'{run}: incorrect datasets {list(m.get("datasets",{}))}')
    data_path = m['datasets']['specteach']
    if int(data_path['n_molecules']) != 213:
        raise RuntimeError(f'{run}: wrong SpecTeach molecule count')
    # The manifest's dataset path field differs across launcher versions; ensure
    # it has been recorded somewhere in the immutable preparation manifest.
    if 'specteach_chefnmr_graph_rebinned_v1' not in json.dumps(data_path):
        raise RuntimeError(f'{run}: manifest does not record corrected SpecTeach path')
    if 'bmrb100' in wanted_datasets and int(m['datasets']['bmrb100']['n_molecules']) != 79:
        raise RuntimeError(f'{run}: wrong BMRB100 molecule count')
    params = m.get('parameters', {})
    expect = dict(seed=42, candidates=10, steps=50, max_parallel=1)
    for k,v in expect.items():
        if int(params.get(k,-1)) != v:
            raise RuntimeError(f'{run}: unexpected {k}: {params.get(k)}')
    if sorted(float(x) for x in params.get('guidance', [])) != [0.,1.,2.]:
        raise RuntimeError(f'{run}: expected CFG 0,1,2')
    if sorted(params.get('modes',[])) != ['experimental','zero']:
        raise RuntimeError(f'{run}: incorrect conditioning modes')
    for model in MODELS:
        target = pair[model]
        c = m.get('checkpoints',{}).get(model, {})
        if int(c.get('global_step',-1)) != target['step'] or int(c.get('epoch',-1)) != target['epoch']:
            raise RuntimeError(f'{run}: wrong checkpoint {model} epoch/step')
        if Path(c.get('path','')).resolve() != target['path']:
            raise RuntimeError(f'{run}: checkpoint path mismatch for {model}')
    if len(m.get('jobs',[])) != len(node_names(pair['label'])):
        raise RuntimeError(f'{run}: expected {len(node_names(pair["label"]))} job entries')
    for node in node_names(pair['label']):
        f = run / 'jobs' / f'{node}.sh'
        if not f.is_file() or f.stat().st_size < 100:
            raise RuntimeError(f'{run}: missing generated worker {f}')
    return m


def validate_launcher_help(root):
    py = root / 'venv/bin/python'
    launcher = root / LAUNCHER_REL
    for subcommand, flags in (
        ('run', ('--prepare-only', '--datasets', '--specteach', '--guidance')),
        ('aggregate', ('--run-dir',)),
    ):
        p = subprocess.run([str(py), str(launcher), subcommand, '--help'],
                           cwd=root, text=True, capture_output=True)
        if p.returncode or any(flag not in p.stdout for flag in flags):
            raise RuntimeError(f'Unsupported benchmark launcher {subcommand} interface: '
                               f'{flags}; stderr={p.stderr[:400]}')


def prepare_run(root, pair):
    validate_launcher_help(root)
    run = run_dir(root, pair)
    if run.exists():
        if not (run/'run_manifest.json').is_file():
            raise RuntimeError(f'Existing partially prepared run needs review: {run}')
        valid_prepared_run(root, pair, run/'run_manifest.json')
        return run
    # Verify the full source files exactly once, immediately before preparation.
    inspect_hash_checkpoints(pair)
    py = root/'venv/bin/python'
    launcher=root/LAUNCHER_REL
    for p in (py,launcher,root/SPECTEACH_REL/'manifest.csv'):
        if not p.is_file():
            raise RuntimeError(f'Missing required file: {p}')
    ds = 'specteach' if pair['label'] == 'C3' else 'specteach,bmrb100'
    cmd = [py,launcher,'run','--label',run_label(pair), '--datasets',ds,
           '--augmented', pair['augmented']['path'], '--reference',pair['reference']['path'],
           '--specteach',SPECTEACH_REL,'--bmrb',BMRB_REL,
           '--seed','42','--guidance','0,1,2','--candidates','10',
           '--steps','50','--modes','experimental,zero','--max-parallel','1',
           '--prepare-only']
    checked_cmd(cmd, root)
    if not (run/'run_manifest.json').is_file():
        raise RuntimeError(f'Launcher did not create {run}/run_manifest.json')
    valid_prepared_run(root,pair,run/'run_manifest.json')
    return run


def inspect_hash_checkpoints(pair):
    for model in MODELS:
        item = pair[model]
        actual = sha256(item['path'])
        if actual != item['sha256']:
            raise RuntimeError(f'{pair["label"]} {model}: SHA256 mismatch for {item["path"]}')
    out(f'{pair["label"]} checkpoint SHA256 verification passed')


def write_sequential_job(root, pair, run):
    jobs_dir = run / 'jobs'
    names = node_names(pair['label'])
    sh = jobs_dir / 'all_cfg012_sequential_v2.sh'
    sub = jobs_dir / 'all_cfg012_sequential_v2.sub'
    # Fail if either generated by an earlier scheduler version and content differs.
    body = ['#!/usr/bin/env bash','set -euo pipefail',
            'export HOME=/home/nmrbox/0015/jdonner',
            f'cd {shlex.quote(str(root))}',
            'echo "SEQUENTIAL_CHEFNMR_V2_BEGIN $(date -Is)"']
    for node in names:
        file = jobs_dir / f'{node}.sh'
        body.extend([f'echo "BEGIN {node} $(date -Is)"',
                     f'bash {shlex.quote(str(file))}',
                     f'echo "FINISHED {node} $(date -Is)"'])
    body.extend(['echo "AGGREGATING $(date -Is)"',
                 f'{shlex.quote(str(root / "venv/bin/python"))} '
                 f'{shlex.quote(str(root / LAUNCHER_REL))} aggregate '
                 f'--run-dir {shlex.quote(str(run))}',
                 f'test -s {shlex.quote(str(run / "comparison/finished.json"))}',
                 'echo "SEQUENTIAL_CHEFNMR_V2_COMPLETE $(date -Is)"'])
    sh_content='\n'.join(body)+'\n'
    sub_content=f'''universe = vanilla
executable = /bin/bash
arguments = {sh}
initialdir = {root}
should_transfer_files = NO
transfer_executable = FALSE
request_gpus = 1
gpus_minimum_memory = 6000
request_cpus = 2
request_memory = 8GB
request_disk = 8GB
requirements = (TARGET.Machine =!= "compute-1.bmrb.io") && (TARGET.Machine =!= "compute-2.bmrb.io")
+MaxRuntime = 172800
output = {jobs_dir}/all_cfg012_sequential_v2.$(Cluster).out
error = {jobs_dir}/all_cfg012_sequential_v2.$(Cluster).err
log = {jobs_dir}/all_cfg012_sequential_v2.$(Cluster).log
queue 1
'''
    # C17_FAST_GPU_ONLY
    if pair['label'] == 'C17':
        sub_content = sub_content.replace(
            'gpus_minimum_memory = 6000\n',
            'gpus_minimum_memory = 6000\n'
            'require_gpus = regexp("L40S|H100|A100", DeviceName)\n',
        )
    for path,content in ((sh,sh_content),(sub,sub_content)):
        if path.exists():
            if path.read_text()!=content:
                raise RuntimeError(f'Previously generated job changed unexpectedly: {path}')
        else:
            path.write_text(content)
    sh.chmod(0o750)
    return sub


def launch(root, pair, state_dir):
    state = state_dir / f'{pair["label"]}.json'
    if state.exists():
        raise RuntimeError(f'State file exists; refusing duplicate submission: {state}')
    run = prepare_run(root, pair)
    inspect_hash_checkpoints(pair)
    sub = write_sequential_job(root,pair,run)
    # Reserve before submission to prevent a retry submitting twice if process dies.
    receipt = dict(schema='paired-chefnmr-v2', checkpoint=pair['label'],
                   phase='reserved', reserved_at_utc=utcnow(), run_dir=str(run),
                   augmented=dict(epoch=pair['augmented']['epoch'],step=pair['augmented']['step'],
                                  sha256=pair['augmented']['sha256']),
                   reference=dict(epoch=pair['reference']['epoch'],step=pair['reference']['step'],
                                  sha256=pair['reference']['sha256']),
                   spectrum=SPECTEACH_REL, cfg=[0,1,2],
                   submit_file=str(sub))
    atomic_json(state, receipt)
    output=checked_cmd(['condor_submit','-name',SCHEDD, sub], root, capture=True)
    m=re.search(r'1 job\(s\) submitted to cluster\s+(\d+)', output)
    if m is None:
        raise RuntimeError(f'Cannot parse HTCondor cluster ID; manually inspect {state}')
    receipt.update(phase='submitted',submitted_at_utc=utcnow(), cluster_id=int(m.group(1)))
    atomic_json(state,receipt)
    out(f'SUBMITTED {pair["label"]}: cluster {m.group(1)}; run={run}')


@contextmanager
def mutex(state_dir):
    state_dir.mkdir(parents=True, exist_ok=True)
    with (state_dir/'scheduler.lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def check_c1(root):
    return (root/C1_REL/'comparison/finished.json').is_file()


def iteration(root, submit, allow_before_c1=False):
    state_dir=root/STATE_REL
    with mutex(state_dir):
        pairs=inspect_pairs(root)
        c1=check_c1(root)
        out(f'C1 corrected finished={c1}; --submit={submit}')
        for pair in pairs:
            label=pair['label']
            a=pair['augmented'];r=pair['reference']
            desc=f'{label}: {pair["status"]} aug={a["step"] if a else "WAIT"} ref={r["step"] if r else "WAIT"}'
            if pair['ready']: desc+=f' gap={pair["gap"]}'
            state=state_dir/f'{label}.json'
            if state.is_file():
                receipt=read_json(state)
                run=Path(receipt['run_dir'])
                finished=(run/'comparison/finished.json').is_file()
                out(desc+f' SCHEDULED={receipt.get("phase")} cluster={receipt.get("cluster_id","?")} finished={finished}')
                # Fail-closed: do not schedule the NEXT milestone while an
                # earlier submitted job has no confirmed comparison.
                if not finished:
                    out(f'{label}: earlier submission incomplete; stopping scan')
                    return
                continue
            out(desc)
            if not pair['ready']:
                # Maintain milestone order; do not submit later checkpoints
                # before the earlier ones have completed.
                return
            if not c1 and not allow_before_c1:
                out('C1 still incomplete. No new GPU job will be submitted.')
                return
            if submit:
                launch(root,pair,state_dir)
            else:
                out(f'DRY-RUN: {label} ready; would prepare/submit {run_label(pair)}')
            return


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['status','prepare','once','watch'])
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument('--submit',action='store_true', help='Permit creating/submitting one evaluation job')
    ap.add_argument('--allow-before-c1',action='store_true', help='Override the default C1-completion gate')
    ap.add_argument('--interval',type=int,default=300)
    args=ap.parse_args()
    root=args.root.resolve()
    if not (root/POLICY_REL).is_file():
        raise SystemExit(f'Root invalid or archive policy missing: {root}')
    if args.mode=='watch' and args.interval<60:
        raise SystemExit('Minimum polling interval is 60 seconds')
    if args.mode in ('status','prepare') and args.submit:
        raise SystemExit('status/prepare do not submit jobs: omit --submit')
    if args.mode=='status':
        # Do not create any scheduler files for a read-only status call.
        for p in inspect_pairs(root):
            a,r=p['augmented'],p['reference']
            state=root/STATE_REL/f'{p["label"]}.json'
            out(f'{p["label"]}: {p["status"]} aug={a["step"] if a else "WAIT"} '
                f'ref={r["step"] if r else "WAIT"} gap={p["gap"]} state={"YES" if state.exists() else "NO"}')
        out(f'C1 corrected finished={check_c1(root)}')
        return
    if args.mode=='prepare':
        state_dir=root/STATE_REL
        with mutex(state_dir):
            pairs=inspect_pairs(root)
            for pair in pairs:
                if not pair['ready']:
                    out(f'{pair["label"]}: not yet matched; no preparation')
                    break
                state=state_dir / f'{pair["label"]}.json'
                if state.exists():
                    out(f'{pair["label"]}: already scheduled; skipping')
                    continue
                run=prepare_run(root,pair)
                sub=write_sequential_job(root,pair,run)
                out(f'PREPARED {pair["label"]} (NO SUBMISSION): {run}')
                out(f'REVIEW: {sub}')
                break
        return
    if args.mode=='once':
        iteration(root,args.submit,args.allow_before_c1)
    else:
        while True:
            try:
                iteration(root,args.submit,args.allow_before_c1)
            except Exception as e:
                out(f'ERROR: {type(e).__name__}: {e}')
            time.sleep(args.interval)


if __name__=='__main__':
    main()
