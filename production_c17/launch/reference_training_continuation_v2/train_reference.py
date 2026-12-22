#!/usr/bin/env python3
"""Continue reference-only ChefNMR-S training from full state without early stopping.

Does not alter src.main or the neural architecture. Requires NMRbox training venv.
"""
import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies import DDPStrategy
from omegaconf import OmegaConf

from src.data.datamodule import NMRDataModule
from src.model.model import NMRTo3DStructureElucidation


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


class ResumeSafeEpochTimer(Callback):
    """Prevent the ChefNMR epoch-end timer from failing on mid-epoch resume.

    Lightning can restore the training loop in the middle of an epoch without
    re-running NMRTo3DStructureElucidation.on_train_epoch_start(). The model's
    self.start_epoch_time is initialized to None on construction, and its
    on_train_epoch_end() subtracts this value from time.time(). Set a valid
    timing origin at fit start, after Lightning has loaded checkpoint state.
    This changes only human-readable timing; not model, optimizer or data.
    """
    def on_fit_start(self, trainer, pl_module):
        if getattr(pl_module, 'start_epoch_time', None) is None:
            pl_module.start_epoch_time = time.time()
            if trainer.is_global_zero:
                print('RESUME_SAFE_EPOCH_TIMER_INITIALIZED', flush=True)


class StopAtSegmentEpochBoundary(Callback):
    """Segment-local timer, no checkpointed elapsed-time state.

    Stops *after* an epoch/validation, not halfway through an epoch.
    Reserve 4h before the NMRbox 48h allocation ceiling.
    """
    def __init__(self, hours):
        self.hours = float(hours)
        self.started = None

    def on_fit_start(self, trainer, pl_module):
        self.started = time.monotonic()

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or self.started is None:
            return
        elapsed = time.monotonic() - self.started
        if elapsed >= self.hours * 3600:
            if trainer.is_global_zero:
                print(f'SEGMENT_TIME_LIMIT: elapsed_hours={elapsed/3600:.3f}', flush=True)
            trainer.should_stop = True

    def on_train_epoch_end(self, trainer, pl_module):
        if self.started is not None and (time.monotonic() - self.started) >= self.hours * 3600:
            trainer.should_stop = True


class FinalizeSegment(Callback):
    """Save a full resumable checkpoint before DDP strategy teardown."""
    def __init__(self, folder, metadata, segment, batch, devices, code_sha, ckpt, best, timer, early_stop):
        self.folder = folder
        self.metadata = metadata
        self.segment = segment
        self.batch = batch
        self.devices = devices
        self.code_sha = code_sha
        self.ckpt = ckpt
        self.best = best
        self.timer = timer
        self.early_stop = early_stop

    def on_fit_end(self, trainer, pl_module):
        temp = self.folder / 'last.ckpt.tmp'
        trainer.save_checkpoint(str(temp), weights_only=False)
        trainer.strategy.barrier('segment_ckpt_written')
        if trainer.is_global_zero:
            if not temp.is_file() or temp.stat().st_size < 100 * 1024**2:
                raise RuntimeError(f'Final checkpoint missing/truncated: {temp}')
            final = self.folder / 'last.ckpt'
            os.replace(temp, final)
            summary = dict(
                checkpoint=str(final), checkpoint_bytes=final.stat().st_size,
                checkpoint_sha256=sha256_file(final),
                segment=self.segment, batch_size=self.batch, gpus=self.devices,
                epoch=int(trainer.current_epoch), global_step=int(trainer.global_step),
                target_epochs=int(self.metadata['target_epochs']),
                target_reached=(int(trainer.current_epoch) >= int(self.metadata['target_epochs'])),
                elapsed_hours=round((time.monotonic()-self.timer.started)/3600, 4),
                git_sha=self.code_sha, starting_checkpoint=(str(self.ckpt) if self.ckpt else None),
                early_stopped=False, early_stop_epoch=0, early_stop_best_score=None,
                continuation_after_early_stop=True, early_stopping_enabled=False,
                finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                best_model_path=str(self.best.best_model_path),
                best_model_score=(float(self.best.best_model_score)
                                  if self.best.best_model_score is not None else None),
            )
            pending = self.folder / 'result.json.tmp'
            pending.write_text(json.dumps(summary, indent=2)+'\n')
            os.replace(pending, self.folder/'result.json')
            print('SEGMENT_PASS', json.dumps(summary), flush=True)
        trainer.strategy.barrier('segment_done')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True)
    p.add_argument('--campaign', required=True)
    p.add_argument('--segment', type=int, required=True)
    p.add_argument('--expected-gpus', type=int, choices=(1, 2), required=True)
    p.add_argument('--batch', type=int, choices=(32, 64, 128), required=True)
    p.add_argument('--segment-hours', type=float, default=44)
    args = p.parse_args()

    base = Path(args.base).resolve()
    repo = base / 'chefnmr'
    campaign = base / 'logs' / args.campaign
    folder = campaign / f'segment_{args.segment:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((campaign/'campaign.json').read_text())
    if metadata['campaign'] != args.campaign or args.segment > metadata['segments']:
        raise RuntimeError('Segment/campaign mismatch')
    if sha256_file(Path(__file__)) != metadata['train_script_sha256']:
        raise RuntimeError('Pinned training launch script was modified after campaign creation')
    assert args.expected_gpus in (1, 2)
    devices = torch.cuda.device_count()
    if devices != args.expected_gpus:
        raise RuntimeError(f'Expected {args.expected_gpus} allocated GPUs, torch sees {devices}')
    print('GPU VISIBLE:', [torch.cuda.get_device_name(i) for i in range(devices)], flush=True)
    code_sha = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if code_sha != metadata['chef_commit']:
        raise RuntimeError(f'ChefNMR Git SHA drift: {code_sha} != {metadata["chef_commit"]}')
    if subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
        raise RuntimeError('ChefNMR tracked files dirty; refuse training')

    if args.segment == 1:
        ckpt = Path(metadata['original_checkpoint'])  # preserve complete Lightning state
    else:
        ckpt = campaign / f'segment_{args.segment-1:02d}' / 'last.ckpt'
    # Preserve meaningful work if an OOM/requeue occurred after an hourly save.
    hourly = folder / 'hourly' / 'last.ckpt'
    if hourly.is_file() and hourly.stat().st_size > 100 * 1024**2:
        ckpt = hourly
    if not ckpt.is_file() or ckpt.stat().st_size < 100 * 1024**2:
        raise RuntimeError(f'Full resumable checkpoint missing: {ckpt}')
    # EXTERNAL_FULL_STATE_BOOTSTRAP_V1
    if args.segment == 1 and ckpt is None:
        _bootstrap_file = campaign / 'initial_full_checkpoint.json'
        if not _bootstrap_file.is_file():
            raise RuntimeError('Production segment 1 must have initial_full_checkpoint.json; refusing fresh initialization')
        _bootstrap = json.loads(_bootstrap_file.read_text())
        _bootstrap_ckpt = Path(_bootstrap['checkpoint']).expanduser().resolve(strict=True)
        if not _bootstrap_ckpt.is_file() or _bootstrap_ckpt.stat().st_size < 100_000_000:
            raise RuntimeError('Invalid production bootstrap checkpoint: ' + str(_bootstrap_ckpt))
        import hashlib as _bootstrap_hashlib
        _sha = _bootstrap_hashlib.sha256()
        with _bootstrap_ckpt.open('rb') as _f:
            for _block in iter(lambda: _f.read(2**20), b''):
                _sha.update(_block)
        if _sha.hexdigest() != _bootstrap['sha256']:
            raise RuntimeError('Bootstrap checkpoint SHA256 mismatch; refusing to train')
        ckpt = _bootstrap_ckpt
        print('BOOTSTRAP_FULL_CHECKPOINT_SHA256_VERIFIED: ' + _sha.hexdigest(), flush=True)
    if args.segment == 1:
        expected_sha = metadata['original_checkpoint_sha256']
        if sha256_file(ckpt) != expected_sha:
            raise RuntimeError('Frozen reference checkpoint changed after campaign generation')
    print(f'RESUMING_FULL_LIGHTNING_CHECKPOINT: {ckpt}', flush=True)

    cfg_path = repo / 'experiments/spec2mol/initial_training_2026_10_28/configs/augmented/config.yaml'
    cfg = OmegaConf.load(cfg_path)
    OmegaConf.set_struct(cfg, False)
    cfg.dataset_args.datadir = os.environ.get('CHEFNMR_STAGE_DATADIR', str(base / 'data'))
    print('TRAINING_DATA_DIR:', cfg.dataset_args.datadir, flush=True)
    cfg.dataset_args.selection_manifest_dir = str(base/'selections/benchmark_molecule_disjoint_v1')
    cfg.dataset_args.spectral_variant_mode = 'reference'
    cfg.dataset_args.spectral_variant_count = 11  # archive still has 11 variants; reference mode selects reference only
    cfg.dataset_args.spectral_variant_seed = 42
    cfg.dataset_args.batch_size = args.batch
    cfg.dataset_args.num_workers = 2
    cfg.dataset_args.pin_memory = True
    cfg.trainer.devices = devices
    cfg.trainer.num_nodes = 1
    cfg.trainer.max_epochs = int(metadata['target_epochs'])
    cfg.trainer.max_steps = -1
    cfg.trainer.check_val_every_n_epoch = 1
    cfg.trainer.num_sanity_val_steps = 2
    cfg.trainer.log_every_n_steps = 50
    cfg.general.mode = 'train'
    cfg.general.experiment_name = 'spec2mol-reference-only-disjoint-v1'
    cfg.general.wandb = 'disabled'
    # Sampling/graph reconstruction during training is expensive, and final evaluation is separate.
    cfg.validation_args.sample_every_n_val_epoch = 1000000
    cfg.general.ckpt_abs_path = None  # The full state comes from Trainer.fit(ckpt_path=...)

    seed_everything(int(cfg.general.seed), workers=True)
    dm = NMRDataModule(cfg.dataset_args)
    dm.prepare_data()
    selection_path = base / 'selections/benchmark_molecule_disjoint_v1'
    selection_manifest = json.loads((selection_path / 'manifest.json').read_text())
    if (len(dm.train_indices) != selection_manifest['train_molecules']
        or len(dm.val_indices) != selection_manifest['validation_molecules']
        or len(dm.test_indices) != 0):
        raise RuntimeError('New disjoint split count differs from frozen manifest')
    if any(selection_manifest['audit'].get(k) != 0 for k in (
        'benchmark_exact_structure_overlap_train',
        'benchmark_exact_structure_overlap_val',
        'train_val_structure_identity_overlap',
        'previously_trained_validation_overlap')):
        raise RuntimeError('Benchmark leakage audit not PASS')
    if sha256_file(selection_path / 'manifest.json') != metadata['split_manifest_sha256']:
        raise RuntimeError('Training split manifest changed since submission')
    for part in ('train', 'val', 'test'):
        if sha256_file(selection_path / f'{part}.npy') != selection_manifest['split_file_sha256'][part]:
            raise RuntimeError(f'Training split {part}.npy changed since audit')
    if cfg.diffusion_process_args.edm_args.sigma_data is None:
        cfg.diffusion_process_args.edm_args.sigma_data = dm.sigma_data
    cfg.dataset_args.max_n_atoms = dm.max_n_atoms

    attempt_dir = folder / f'attempt_batch{args.batch}'
    attempt_dir.mkdir(exist_ok=True)
    current_rank = int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))
    if current_rank == 0:
        OmegaConf.save(cfg, attempt_dir/'resolved_config.yaml')
    runtime = dict(started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                   git_sha=code_sha, host=socket.gethostname(), pid=os.getpid(),
                   segment=args.segment, batch=args.batch, n_gpus=devices,
                   model='ChefNMR-S', dataset='benchmark_molecule_disjoint_v1',
                   checkpoint=(str(ckpt) if ckpt else None), ckpt_size=(ckpt.stat().st_size if ckpt else 0),
                   spectral_variant_mode='reference',fresh_initialization=(ckpt is None))
    if current_rank == 0:
        (attempt_dir/'run.json').write_text(json.dumps(runtime, indent=2) + '\n')

    model = NMRTo3DStructureElucidation(cfg=cfg)
    # New validation population: checkpoint best score must not be carried over from
    # the original strict-clean experiment. Trainer.fit restores optimizer state.
    print('REFERENCE_ONLY: same frozen disjoint train and validation molecule sets',flush=True)
    # Model selection uses compact weights-only checkpoint files. Full optimizer,
    # scheduler and Lightning loop states are retained separately in hourly and
    # finalized segment checkpoints (NEVER resume training from best/ files).
    # Validate every epoch; only perform best checkpoint selection/writes every
    # tenth epoch, reducing NFS writeback on high-throughput local-HDF5 training.
    best = ModelCheckpoint(
        dirpath=str(campaign/'best'),
        filename='epoch{epoch:05d}-step{step:09d}-loss{val/diffusion_loss:.2f}',
        monitor='val/diffusion_loss', auto_insert_metric_name=False,
        save_top_k=2, mode='min', every_n_epochs=10, save_last=False,
        save_weights_only=True)
    # TRUE timed recovery: Lightning 2.5's save_last=True ALSO writes at epoch/
    # validation boundaries, independently of train_time_interval.  Use an
    # unmonitored top-1 file *named* last.ckpt instead, with epoch hooks disabled.
    # The time interval alone now triggers full-state checkpoints on train batches.
    # Keep exact hourly/last.ckpt path for resume/HTCondor recovery logic.
    hourly_callback = ModelCheckpoint(
        dirpath=str(folder/'hourly'),
        filename='last',
        save_top_k=1,
        save_last=False,
        train_time_interval=timedelta(minutes=60),
        every_n_epochs=0,
        save_on_train_epoch_end=False,
        save_weights_only=False,
        enable_version_counter=False,
    )
    timer = StopAtSegmentEpochBoundary(min(args.segment_hours, float(metadata['segment_hours'])))
    # Original S06 checkpoint contains EarlyStopping callback state. We
    # intentionally omit that callback from the resumed Trainer. Lightning
    # still restores model, optimizer, LR scheduler and loop state.
    # This is a separately documented extended-training policy.
    early_stop = None
    print('REFERENCE_CONTINUATION_POLICY: early stopping disabled', flush=True)
    trainer_config = OmegaConf.to_container(cfg.trainer, resolve=True)
    trainer_config.pop('max_time', None)
    csv_logger = CSVLogger(save_dir=str(attempt_dir), name='metrics', version='v1')
    finalizer = FinalizeSegment(folder, metadata, args.segment, args.batch,
                                devices, code_sha, ckpt, best, timer, early_stop)
    if trainer_config.get('enable_checkpointing') is False:
        raise RuntimeError('Checkpointing disabled in model trainer config')
    print('CHECKPOINT_POLICY_V34: weights_only_best_every_10_epochs, '
          'full_timed_only_hourly_60min, full_final_segment', flush=True)
    trainer = Trainer(
        strategy=(DDPStrategy(find_unused_parameters=bool(cfg.dataset_args.find_unused_parameters))
                  if devices > 1 else "auto"),
        callbacks=[best, hourly_callback, ResumeSafeEpochTimer(), timer, finalizer],
        logger=csv_logger, enable_progress_bar=False,
        default_root_dir=str(attempt_dir), **trainer_config,
    )
    trainer.fit(model, datamodule=dm, ckpt_path=(str(ckpt) if ckpt else None))
    if trainer.is_global_zero and not (folder / 'result.json').is_file():
        raise RuntimeError('Fit returned without finalized segment result')


if __name__ == '__main__':
    main()
