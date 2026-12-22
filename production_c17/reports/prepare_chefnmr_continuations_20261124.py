#!/usr/bin/env python3
"""Prepare (do not submit) audited ChefNMR training continuations on NMRbox.

This tool copies the reference-only launcher to a new version, makes a minimal
full-state continuation/early-stop-policy patch, then uses the existing campaign
generators to create separate, checksum-pinned HTCondor DAGs. No originals are
edited. It intentionally does not modify the C3+ archive guard or scheduler;
those must be audited for compatibility with the new campaign roots.

Usage on indium:
  ./venv/bin/python reports/prepare_chefnmr_continuations_20261124.py --inspect
  ./venv/bin/python reports/prepare_chefnmr_continuations_20261124.py --prepare
"""
from __future__ import annotations
import argparse
import hashlib
import json
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

REFERENCE_SOURCES = {'make_campaign.py': '10f0747eb31f26b195f23ce9ea64a967fa1155bf53a0f3e1ec647e1ddeafb177', 'train_reference.py': 'c3ede889cfcebad68ea01a4212b1b98c8396f34187a8507375500ab348cff9a0', 'control.py': '118a3b4e68aef9e912819147bbe8fe6ae4e33e7c52df0e05e09c7ff92b3879dd', 'run_reference.sh': '3b7e27d7bf238d909b91e9ff11817f05d755c68e6834560717cc8447bbb0e12f'}

AUG_RUN = 'extended_augmented_disjoint_staged_v34_20261030'
REF_RUN = 'reference_only_disjoint_production_20261104'
AUG_NEW = 'extended_augmented_disjoint_continuation_20261124'
REF_NEW = 'reference_only_disjoint_continuation_20261124'
NEW_REF_LAUNCH = 'reference_training_continuation_v2'
EXPECTED = {
    'augmented': {'segment': 12, 'epoch': 6765, 'global_step': 6759720, 'early_stopped': False},
    'reference': {'segment': 6, 'epoch': 3369, 'global_step': 3355524, 'early_stopped': True},
}


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def require(cond: bool, why: str) -> None:
    if not cond:
        raise RuntimeError(why)


def replace_once(source: str, old: str, new: str, label: str) -> str:
    matches=source.count(old)
    require(matches == 1, f'{label}: expected exactly one match; found {matches}')
    return source.replace(old,new,1)


def patch_generator(src: str) -> str:
    src=replace_once(src,
        "    p.add_argument('--segments', type=int, default=12)\n",
        "    p.add_argument('--segments', type=int, default=12)\n"
        "    p.add_argument('--resume-checkpoint', type=Path, required=True,\n"
        "                   help='Existing finalized FULL Lightning checkpoint from reference S06')\n",
        'generator CLI')
    src=replace_once(src,
        "    p.add_argument('--stop-patience-epochs', type=int, default=500)\n"
        "    p.add_argument('--stop-min-delta', type=float, default=0.01)\n",
        "    # Validation-loss stopping is intentionally disabled in this extended campaign.\n",
        'remove unused early-stop CLI flags')
    src=replace_once(src,
        "    if a.stop_patience_epochs < 10 or a.stop_min_delta <= 0:\n"
        "        raise ValueError('Stopping patience >= 10 checks and min_delta > 0 required')\n",
        "    # Historical early stopping is explicitly disabled for this continuation.\n",
        'generator early-stop validation')
    src=replace_once(src,
        "    repo, work = base/'chefnmr', base/'launch'/'reference_training_staged_v1'",
        "    repo, work = base/'chefnmr', base/'launch'/'reference_training_continuation_v2'",
        'generator work path')
    src=replace_once(src,
        "    root = base/'logs'/a.campaign\n",
        "    original = a.resume_checkpoint.expanduser().resolve(strict=True)\n"
        "    if original.stat().st_size < 100 * 1024**2:\n"
        "        raise RuntimeError('Reference continuation checkpoint missing or undersized')\n"
        "    if str(original).startswith('/var/lib/condor/execute/'):\n"
        "        raise RuntimeError('Never resume from volatile Condor scratch')\n"
        "    root = base/'logs'/a.campaign\n",
        'generator checkpoint preflight')
    src=replace_once(src,
        "                original_checkpoint=None, fresh_initialization=True,\n"
        "                training_mode='reference', stop_patience_epochs=a.stop_patience_epochs,\n"
        "                stop_min_delta=a.stop_min_delta, chef_commit=current,",
        "                original_checkpoint=str(original), original_checkpoint_sha256=sha(original),\n"
        "                fresh_initialization=False, continuation_after_early_stop=True,\n"
        "                training_mode='reference', early_stopping_enabled=False,\n"
        "                stop_patience_epochs=None, stop_min_delta=None, chef_commit=current,",
        'generator metadata resume')
    src=replace_once(src,
        "                protocol='reference_only_v1_fresh_init_v34_timed_hourly_full_final_1or2GPU_43h_segments',",
        "                protocol='reference_continuation_v2_full_state_without_early_stopping_43h_segments',",
        'generator protocol')
    src=replace_once(src,
        "    print('SEGMENT 1: FRESH INITIALIZATION, no prior checkpoint')\n"
        "    print('STOPPING: patience', a.stop_patience_epochs,'validation epochs; minimum improvement', a.stop_min_delta)",
        "    print('SEGMENT 1 FULL-STATE RESUME CHECKPOINT', original)\n"
        "    print('STOPPING: extended phase; validation-loss early stopping DISABLED; epoch target remains 10000')",
        'generator output')
    return src


def patch_trainer(src: str) -> str:
    src=replace_once(src,
        '"""Train independent reference-spectrum-only ChefNMR-S segments from fresh weights.',
        '"""Continue reference-only ChefNMR-S training from full state without early stopping.',
        'trainer docstring')
    src=replace_once(src,
        'from lightning.pytorch.callbacks import Callback, ModelCheckpoint, EarlyStopping',
        'from lightning.pytorch.callbacks import Callback, ModelCheckpoint',
        'trainer import')
    src=replace_once(src,
        '    if args.segment == 1:\n'
        '        ckpt = None  # fresh model weights, fresh optimizer, fresh scheduler\n',
        '    if args.segment == 1:\n'
        "        ckpt = Path(metadata['original_checkpoint'])  # preserve complete Lightning state\n",
        'segment one full-state resume')
    # Production bootstrap block remains in the original source for auditing, but
    # is unreachable: segment 1 always has a validated continuation checkpoint.
    src=replace_once(src,
        "    if args.segment > 1 and (not ckpt.is_file() or ckpt.stat().st_size < 100 * 1024**2):\n",
        "    if not ckpt.is_file() or ckpt.stat().st_size < 100 * 1024**2:\n",
        'trainer checkpoint size check')
    src=replace_once(src,
        "    print('FRESH_INITIALIZATION' if ckpt is None else f'RESUMING_FULL_LIGHTNING_CHECKPOINT: {ckpt}', flush=True)\n",
        "    if args.segment == 1:\n"
        "        expected_sha = metadata['original_checkpoint_sha256']\n"
        "        if sha256_file(ckpt) != expected_sha:\n"
        "            raise RuntimeError('Frozen reference checkpoint changed after campaign generation')\n"
        "    print(f'RESUMING_FULL_LIGHTNING_CHECKPOINT: {ckpt}', flush=True)\n",
        'trainer initial checkpoint hash')
    src=replace_once(src,
        "                early_stopped=bool(self.early_stop.stopped_epoch > 0),\n"
        "                early_stop_epoch=int(self.early_stop.stopped_epoch),\n"
        "                early_stop_best_score=(float(self.early_stop.best_score) if self.early_stop.best_score is not None else None),\n",
        "                early_stopped=False, early_stop_epoch=0, early_stop_best_score=None,\n"
        "                continuation_after_early_stop=True, early_stopping_enabled=False,\n",
        'trainer result semantics')
    src=replace_once(src,
        "    early_stop = EarlyStopping(\n"
        "        monitor='val/diffusion_loss',\n"
        "        min_delta=float(metadata['stop_min_delta']),\n"
        "        patience=int(metadata['stop_patience_epochs']),\n"
        "        mode='min',\n"
        "        check_finite=True,\n"
        "        check_on_train_epoch_end=False,\n"
        "        verbose=True,\n"
        "    )\n",
        "    # Original S06 checkpoint contains EarlyStopping callback state. We\n"
        "    # intentionally omit that callback from the resumed Trainer. Lightning\n"
        "    # still restores model, optimizer, LR scheduler and loop state.\n"
        "    # This is a separately documented extended-training policy.\n"
        "    early_stop = None\n"
        "    print('REFERENCE_CONTINUATION_POLICY: early stopping disabled', flush=True)\n",
        'trainer callback removal')
    src=replace_once(src,
        'callbacks=[best, hourly_callback, ResumeSafeEpochTimer(), timer, early_stop, finalizer]',
        'callbacks=[best, hourly_callback, ResumeSafeEpochTimer(), timer, finalizer]',
        'trainer callbacks')
    return src


def get_final_state(base: Path, variant: str):
    if variant == 'augmented':
        root=base/'logs'/AUG_RUN
        segment=12
    else:
        root=base/'logs'/REF_RUN
        segment=6
    result=root/f'segment_{segment:02d}'/'result.json'
    require(result.is_file(), f'Missing original segment result {result}')
    meta=json.loads(result.read_text())
    expected=EXPECTED[variant]
    for k in ('segment','epoch','global_step'):
        require(meta.get(k)==expected[k], f'{variant} {k}: expected {expected[k]}, saw {meta.get(k)}')
    if variant=='reference':
        require(meta.get('early_stopped') is True, 'Reference S06 is not recorded as early stopped')
    else:
        require(meta.get('target_reached') is False, 'Augmented S12 unexpectedly reached training target')
    ckpt=root/f'segment_{segment:02d}'/'last.ckpt'
    require(ckpt.is_file(), f'Missing full checkpoint: {ckpt}')
    require(ckpt.stat().st_size==meta['checkpoint_bytes'],f'{variant} checkpoint size drift')
    require(ckpt.stat().st_size > 100 * 1024**2, f'{variant} checkpoint undersized')
    require(Path(meta['checkpoint']).resolve()==ckpt.resolve(), f'{variant} metadata path mismatch')
    return ckpt,meta


def patch_workflow(base: Path):
    source=base/'launch'/'reference_training_staged_v1'
    target=base/'launch'/NEW_REF_LAUNCH
    require(not target.exists(), f'Continuation launcher exists; never overwrite: {target}')
    for name in ['make_campaign.py','train_reference.py','control.py','run_reference.sh','stage_hdf5.py']:
        require((source/name).is_file(), f'Missing original reference source {source/name}')
        if name in REFERENCE_SOURCES:
            require(sha256(source/name)==REFERENCE_SOURCES[name],f'Original {name} drifted from uploaded archive')
    target.mkdir()
    for name in ['make_campaign.py','train_reference.py','control.py','run_reference.sh','stage_hdf5.py']:
        shutil.copy2(source/name,target/name)
    gen=target/'make_campaign.py'
    train=target/'train_reference.py'
    gen.write_text(patch_generator(gen.read_text()))
    train.write_text(patch_trainer(train.read_text()))
    py_compile.compile(str(gen),doraise=True)
    py_compile.compile(str(train),doraise=True)
    # Static checks explicitly enforce that we did not remove optimizer restore.
    txt=train.read_text()
    require('trainer.fit(model, datamodule=dm, ckpt_path=(str(ckpt) if ckpt else None))' in txt,
            'Trainer full-state resume call removed unexpectedly')
    require('timer, early_stop, finalizer]' not in txt, 'Active EarlyStopping callback still found')
    require('early_stopped=False' in txt and 'early_stopping_enabled=False' in txt,
            'Continuation result lacks explicit policy metadata')
    print('PASS: new versioned reference launcher created:', target)
    return target


def inspect(base: Path):
    print('CHEFNMR CONTINUATION READ-ONLY PREFLIGHT')
    for variant in ('augmented','reference'):
        ckpt, meta=get_final_state(base,variant)
        print(variant, 'source:',ckpt)
        print('  epoch=',meta['epoch'],'optimizer_steps=',meta['global_step'],
              'bytes=',meta['checkpoint_bytes'],'sha256=',meta['checkpoint_sha256'])
    print('Existing new reference launcher:',(base/'launch'/NEW_REF_LAUNCH).exists())
    for name in (AUG_NEW,REF_NEW):
        print('Existing continuation campaign',name,':',(base/'logs'/name).exists())
    print('Archive guard policy:',base/'reports/checkpoint_guards/paired_archive_C3_C10_policy.json')
    print('Evaluation watcher:',base/'launch/chefnmr_stageB/schedule_chefnmr_paired_unbounded_v3.py')
    print('NOTE: archive/scheduler routing must be audited before expecting automatic C6 evaluation.')


def prepare(base: Path, aug_segments: int, ref_segments: int):
    aug_ckpt, aug_meta=get_final_state(base,'augmented')
    ref_ckpt, ref_meta=get_final_state(base,'reference')
    require((base/'launch'/'disjoint_training_staged_v3_4'/'make_campaign.py').is_file(),
            'Missing augmented campaign generator')
    require(not (base/'launch'/NEW_REF_LAUNCH).exists(),
            'New reference launcher already exists; refuse overwrite')
    for name in (AUG_NEW,REF_NEW):
        require(not (base/'logs'/name).exists(), f'Campaign already exists, refusing overwrite: {name}')
    reference_work=patch_workflow(base)
    py=sys.executable
    calls=[
        [py,str(reference_work/'make_campaign.py'),'--base',str(base),
         '--campaign',REF_NEW,'--segments',str(ref_segments),
         '--resume-checkpoint',str(ref_ckpt)],
        [py,str(base/'launch/disjoint_training_staged_v3_4/make_campaign.py'),
         '--base',str(base),'--campaign',AUG_NEW,'--segments',str(aug_segments),
         '--resume-checkpoint',str(aug_ckpt)],
    ]
    for cmd in calls:
        print('GENERATING (NOT SUBMITTING):',' '.join(cmd),flush=True)
        subprocess.run(cmd,check=True)
    # Provenance marker outside the campaigns (which remain pinned).
    manifest={
        'comparison_baseline':'C1-C5 completed, C6 awaits matching reference',
        'source_augmented':{'checkpoint':str(aug_ckpt), 'step':aug_meta['global_step'],
                            'epoch':aug_meta['epoch'], 'sha256':aug_meta['checkpoint_sha256']},
        'source_reference':{'checkpoint':str(ref_ckpt),'step':ref_meta['global_step'],
                            'epoch':ref_meta['epoch'], 'sha256':ref_meta['checkpoint_sha256'],
                            'original_early_stop_epoch':ref_meta.get('early_stop_epoch')},
        'new_augmented_campaign':AUG_NEW,'new_reference_campaign':REF_NEW,
        'reference_policy':'validation-loss EarlyStopping removed only in extended reference phase',
        'c6_augmented_target_step':3716716,
        'automatic_evaluation_wiring':'NOT YET VERIFIED: archive guard/scheduler needs new campaign roots',
    }
    out=base/'reports'/'chefnmr_continuations_20261124_manifest.json'
    out.write_text(json.dumps(manifest,indent=2)+'\n')
    print('PASS: generated both immutable-campaign DAGs; NO JOBS SUBMITTED')
    print('PROVENANCE:',out)
    for root in (REF_NEW,AUG_NEW):
        print('REVIEW:',base/'logs'/root/'campaign.json')
        print('SUBMIT WHEN READY: condor_submit_dag',base/'logs'/root/'campaign.dag')
    print('IMPORTANT: update/verify archive & evaluation scheduler roots separately.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=Path.home()/'spec2mol-chefnmr')
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--inspect',action='store_true',help='Read-only original checkpoint and paths check')
    group.add_argument('--prepare',action='store_true',help='Create new versioned launcher and DAGs, never submit')
    p.add_argument('--augmented-segments',type=int,default=24)
    p.add_argument('--reference-segments',type=int,default=48)
    a=p.parse_args()
    base=a.base.expanduser().resolve(strict=True)
    if a.inspect: inspect(base)
    else: prepare(base,a.augmented_segments,a.reference_segments)

if __name__=='__main__':
    main()
