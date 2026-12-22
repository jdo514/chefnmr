#!/usr/bin/env python3
"""Snapshot a running ChefNMR thesis setup without touching active jobs.

Run from the project root on indium:
  ./venv/bin/python create_chefnmr_production_backup.py

Outputs an exact private configuration/provenance archive and a curated,
source-focused shareable archive. Neither archive contains checkpoints,
spectra, HDF5 datasets, venv files, logs, or live authentication stores. Review source files for embedded secrets.
Review the shareable archive manually before distribution.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

TRAINING_CAMPAIGNS = {
    'augmented': 'logs/extended_augmented_disjoint_staged_v34_20261030',
    'reference': 'logs/reference_only_disjoint_production_20261104',
}
SCRIPT_DIRS = (
    'launch/disjoint_training_staged_v3_4',
    'launch/reference_training_staged_v1',
    'launch/chefnmr_stageA',
    'launch/chefnmr_shared_monitor_v1',
)
EXTRA_SCRIPTS = (
    'launch/chefnmr_stageB/schedule_chefnmr_paired_unbounded_v3.py',
    'launch/chefnmr_stageB/chefnmr_experimental_benchmark_sequential.py',
    'reports/checkpoint_guards/paired_chefnmr_archive.py',
    'reports/checkpoint_guards/extend_chefnmr_archive_unbounded.py',
    'reports/rebin_specteach_c13_v1.py',
)
POLICY_PATH = 'reports/checkpoint_guards/paired_archive_C3_C10_policy.json'
ALLOWED_EXT = {'.py', '.sh', '.json', '.yaml', '.yml', '.toml', '.ini', '.cfg'}
EXCLUDED_PARTS = {'__pycache__', '.git', '.venv', 'venv', '.pytest_cache'}
MANIFEST_INPUTS = {
    'train_val_selection': 'selections/benchmark_molecule_disjoint_v1/manifest.json',
    'corrected_specteach': 'data/external_evaluation/specteach_chefnmr_graph_rebinned_v1/manifest.csv',
    'bmrb100': 'data/external_evaluation/bmrb100_chefnmr_full_v1/manifest.csv',
}


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def capture(argv: list[str], cwd: Path, timeout=10) -> dict:
    try:
        p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                           timeout=timeout, check=False)
        return {'returncode': p.returncode, 'stdout': p.stdout.strip(),
                'stderr': p.stderr.strip()[:1000]}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {'error': str(e)}


def safe_source(path: Path, root: Path) -> bool:
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
        return False
    # A large JSON file is probably experiment data, not a runnable setting.
    max_bytes = 250_000 if path.suffix.lower() == '.json' else 3_000_000
    return (path.suffix.lower() in ALLOWED_EXT and
            path.stat().st_size <= max_bytes and
            not any(p in EXCLUDED_PARTS for p in path.parts))


def get_sources(root: Path) -> tuple[list[Path], list[str]]:
    sources = set()
    warnings = []
    for dirname in SCRIPT_DIRS:
        folder = root / dirname
        if not folder.is_dir():
            warnings.append(f'Missing optional source directory: {dirname}')
            continue
        for path in folder.rglob('*'):
            if safe_source(path, root):
                sources.add(path.relative_to(root))
    for item in (*EXTRA_SCRIPTS, POLICY_PATH):
        path = root / item
        if safe_source(path, root):
            sources.add(path.relative_to(root))
        else:
            warnings.append(f'Missing expected source/config: {item}')
    return sorted(sources), warnings


def copy_file(root: Path, stage: Path, relative: Path):
    source = root / relative
    if not source.is_file() or source.is_symlink():
        raise RuntimeError(f'Unsafe or missing file: {source}')
    destination = stage / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    destination.chmod(0o644)


def stage_metadata(stage: Path, name: str, data):
    p = stage / 'metadata' / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, sort_keys=True, indent=2) + '\n')


def stage_text(stage: Path, name: str, text: str):
    p = stage / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.rstrip() + '\n')


def signatures(root: Path, paths: list[Path]):
    return {str(rel): {'sha256': file_hash(root / rel), 'size_bytes': (root / rel).stat().st_size}
            for rel in paths}


def mk_checksums(stage: Path):
    files = sorted(x for x in stage.rglob('*') if x.is_file() and x.name != 'SHA256SUMS.txt')
    (stage / 'SHA256SUMS.txt').write_text(''.join(
        f'{file_hash(p)}  {p.relative_to(stage).as_posix()}\n' for p in files))


def make_tar(stage: Path, destination: Path, topname: str):
    with tarfile.open(destination, 'w:gz') as tar:
        for item in sorted(stage.rglob('*')):
            tar.add(item, arcname=f'{topname}/{item.relative_to(stage).as_posix()}', recursive=False)
    # Confirm archive can be read, and contains no checkpoint/database payloads.
    with tarfile.open(destination, 'r:gz') as tar:
        names = tar.getnames()
        if not names or not any(n.endswith('/SHA256SUMS.txt') for n in names):
            raise RuntimeError(f'Invalid tar archive: {destination}')
        for name in names:
            if Path(name).suffix.lower() in {'.ckpt', '.h5', '.hdf5', '.zip', '.pt', '.pth', '.safetensors'}:
                raise RuntimeError(f'Disallowed payload in archive: {name}')


def safe_packages(root: Path) -> dict:
    python = root / 'venv/bin/python'
    command = [str(python if python.is_file() else Path(sys.executable)), '-m', 'pip', 'freeze']
    result = capture(command, root, timeout=25)
    selected = ('torch', 'lightning', 'pytorch-lightning', 'torchmetrics', 'rdkit',
                'numpy', 'scipy', 'pandas', 'h5py', 'omegaconf', 'hydra-core',
                'pytorch-lightning', 'htcondor', 'lightning-utilities', 'pydantic')
    packages = {}
    for line in result.get('stdout', '').splitlines():
        if '==' not in line or '@' in line:
            continue
        key, version = line.split('==', 1)
        if key.lower() in selected and re.fullmatch(r'[A-Za-z0-9._+!-]+', version):
            packages[key] = version
    return {'selected_versions': packages,
            'pip_freeze_status': result.get('returncode', result.get('error', 'unknown'))}


def hardware_settings(root: Path) -> dict:
    """Parse exact resource and lifecycle clauses without disclosing job paths."""
    allowed = {'request_gpus', 'gpus_minimum_memory',
               'gpus_minimum_capability', 'request_cpus', 'request_memory',
               'request_disk', '+maxruntime', 'requirements', 'on_exit_hold',
               'on_exit_hold_subcode', 'periodic_release'}
    found = {}
    for campaign, path in TRAINING_CAMPAIGNS.items():
        campaign_dir = root / path / 'condor'
        for candidate in (1, 2):
            possibilities = list(sorted(campaign_dir.glob(f'S??_{candidate}.sub')))
            if not possibilities:
                found[f'{campaign}_{candidate}gpu'] = {'missing': True}
                continue
            parsed = {}
            for line in possibilities[-1].read_text().splitlines():
                if '=' not in line or line.lstrip().startswith('#'):
                    continue
                k, v = line.split('=', 1)
                if k.strip().lower() in allowed:
                    parsed[k.strip().lower()] = v.strip()
            found[f'{campaign}_{candidate}gpu'] = {
                'example_file': possibilities[-1].relative_to(root).as_posix(),
                'settings': parsed,
            }
    return found


def private_readme(when: str, root: Path) -> str:
    return f'''# ChefNMR Production Ready — PRIVATE provenance snapshot

Created (UTC): {when}
Original project root: {root}

This archive stores exact training/evaluation/archiving scripts and the generated
campaign configurations, HTCondor submit descriptions, and small JSON state files
that existed when the snapshot was made. It is a provenance/reference backup;
it is NOT a fully restorable running experiment because it excludes checkpoint
weights, HDF5 data, raw spectra, environment secrets, and full HTCondor spool state.

## Contents
- launch/: source files for both training variants and the evaluation path.
- reports/checkpoint_guards/: live archive guard and policy.
- campaigns/: original campaign.json, campaign.dag, Condor .sub/.dag/config files.
- operational_state/: available metadata-only scheduler and archive state JSON.
- metadata/: hashes, manifest fingerprints, environment and cluster information.
- SHA256SUMS.txt: hashes for all bundled files.

Preserved configuration: training targets 10,000 epochs; nominal training segment
43 hours; HTCondor runtime 48 hours. Archiving has no date or checkpoint count
cutoff, with roughly 580,000 steps between paired milestones. Current evaluation
uses corrected SpecTeach plus BMRB100, CFG 0/1/2.

The original campaign.json and .sub/.dag files can contain user names, absolute
paths and machine-specific information. **Keep this private.** Do NOT publish it
without checking every file. It is not a replacement for offsite backups of the
actual training checkpoints.
'''


def shared_readme(when: str) -> str:
    return f'''# ChefNMR Production Ready — shareable implementation reference

Generated (UTC): {when}

This package is a source-code/configuration **reference**, not a plug-and-play
experiment or a turnkey reproducibility guarantee. Review it for sensitive
institutional details or licenses before distributing to third parties.

## What is included
- Code for the augmented and reference-only staged ChefNMR training workflows.
- The HTCondor orchestration/benchmark evaluation Python and shell scripts.
- The checkpoint archive guard and unbounded milestone policy.
- The 13C SpecTeach rebin conversion script if present at snapshot time.
- Configuration examples and selected software versions.
- Per-file SHA256SUMS.txt and an exact-source hash inventory.
- Exact training submit-file resource clauses in metadata/training_condor_resources.json.

## What is deliberately excluded
- Training/evaluation input datasets (HDF5, experimental spectra, SpecTeach,
  BMRB100, structures and molecule-level inputs).
- Checkpoints/model weights, optimizer state, evaluation outputs, logs.
- Live submission records and machine-specific generated campaign.json / DAGs.
- Live login-credential stores, generated personal-home files and virtual environment.
- The ChefNMR upstream source repository itself: obtain it separately at the
  recorded commit and verify licensing and external dependencies.

## Reproduction outline (must adapt for each site)
1. Obtain the matching ChefNMR source commit (see metadata/provenance.json).
2. Create a Python environment using metadata/selected_package_versions.json
   as a starting reference, then install the remaining project dependencies.
3. Obtain the data legally; build the matching dataset layout and the two
   external evaluation datasets. The provided paths/manifest fingerprints
   document the original layout but do not provide or redistribute the data.
4. Inspect source/configuration for site-specific paths and adjust the
   HTCondor schedd, GPU model/capability, memory, scratch and storage policy.
5. Generate **new** training campaign configs with the bundled make_campaign.py
   rather than copying another user's pinned campaign.json files. Recalculate
   pinned script/data hashes for the new installation.
6. Test the run scripts and evaluation launcher on a small trial campaign
   before submitting long training. Then install archive cron and the
   evaluation watcher using site-specific paths.
7. Validate checkpoint full-state resume, evaluator outputs, GPU resource
   constraints and completion markers. Do not reuse old submission state.

## Key operational choices
- Train each model up to 10,000 epochs (the script's campaign configuration
  must be checked for this target).
- Training job allocation: 48h; graceful training segment: 43h.
- Candidate 1-GPU training request: 1 GPU >= 18,000 MB VRAM, capability >= 8,
  2 CPUs, 8 GB RAM and 50 GB disk.
- Candidate 2-GPU training request: 2 GPUs each >= 18,000 MB VRAM,
  capability >= 8, 4 CPUs, 12 GB RAM and 50 GB disk.
- Comparison worker: 1 GPU >= 6,000 MB VRAM, 2 CPUs, 8 GB RAM and 8 GB disk;
  selected via the unbounded v3 scheduler. The legacy evaluation launcher has
  different standalone submit defaults, so do not conflate the two.
- Pair by optimizer steps (not epochs), nominal spacing 580,000 steps.
- Corrected SpecTeach C13 representation; BMRB100, CFG = 0,1,2,
  10 candidates, 50 diffusion steps, seed 42.
- First checkpoint leader may be augmented or reference-only after C5;
  the next milestone needs the preceding anchor, not the preceding pair.
- Archive cron every 10min; evaluation watcher every 5min, separate processes.

## Known implementation caveats
- The scheduler checks earlier comparison campaigns before scheduling a new one.
  A failed/incomplete earlier campaign can block automatic later comparisons.
- The scheduler is a background process; provide a proper supervisor or restart
  procedure for a durable deployment. Cron does not guarantee no missed targets
  under prolonged downtime.
- The production scripts are environment-specific and may contain existing
  absolute paths or institutional hostnames. Review before sharing.
- Checkpoint archiving and model evaluation should be validated on the target
  cluster; do not claim the package has been tested at another site.

Run `sha256sum -c SHA256SUMS.txt` from the extracted package root to confirm
that the archive was not modified after creation.
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd(),
                        help='ChefNMR project root (default: current directory)')
    parser.add_argument('--output', type=Path,
                        help='Output directory (default: <root>/production_ready_backups/<timestamp> )')
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not (root / 'launch').is_dir() or not (root / 'reports').is_dir():
        parser.error(f'Not the spec2mol-chefnmr root: {root}')
    now = datetime.now(timezone.utc)
    stamp = now.strftime('%Y%m%d_%H%M%SZ')
    when = now.strftime('%Y-%m-%dT%H:%M:%SZ')
    output = (args.output or (root / 'production_ready_backups' / stamp)).resolve()
    if output.exists():
        parser.error(f'Output already exists; will not overwrite: {output}')
    output.mkdir(parents=True)

    sources, warnings = get_sources(root)
    required = [Path('launch/disjoint_training_staged_v3_4/run_disjoint.sh'),
                Path('launch/disjoint_training_staged_v3_4/train_disjoint.py'),
                Path('launch/disjoint_training_staged_v3_4/make_campaign.py'),
                Path('launch/reference_training_staged_v1/run_reference.sh'),
                Path('launch/reference_training_staged_v1/train_reference.py'),
                Path('launch/chefnmr_stageA/run_structure_identification_stageA.py'),
                Path('launch/chefnmr_shared_monitor_v1/run_seeded_stageA.py'),
                Path('launch/chefnmr_stageB/chefnmr_experimental_benchmark_sequential.py'),
                Path('launch/chefnmr_stageB/schedule_chefnmr_paired_unbounded_v3.py'),
                Path('reports/checkpoint_guards/paired_chefnmr_archive.py'),
                Path(POLICY_PATH)]
    missing = [str(x) for x in required if x not in sources]
    if missing:
        raise RuntimeError('Missing critical source files: ' + ', '.join(missing))

    root_sig = signatures(root, sources)
    data_hashes = {}
    for key, path in MANIFEST_INPUTS.items():
        p = root / path
        data_hashes[key] = ({'path': path, 'sha256': file_hash(p), 'size_bytes': p.stat().st_size}
                            if p.is_file() and not p.is_symlink() else {'path': path, 'missing': True})
    chefdir = root / 'chefnmr'
    git = capture(['git', '-C', str(chefdir), 'rev-parse', 'HEAD'], root) if chefdir.is_dir() else {'error': 'ChefNMR source checkout absent'}
    dirty = capture(['git', '-C', str(chefdir), 'status', '--porcelain'], root) if chefdir.is_dir() else {'error': 'ChefNMR source checkout absent'}
    packages = safe_packages(root)
    hardware = hardware_settings(root)
    env_info = {'created_utc': when, 'python_version': sys.version.split()[0],
                'upstream_chefnmr_git_sha': git.get('stdout') if git.get('returncode') == 0 else None,
                'upstream_chefnmr_dirty': bool(dirty.get('stdout')) if dirty.get('returncode') == 0 else None,
                'upstream_chefnmr_git_error': git.get('stderr') or git.get('error'),
                'software_version_inventory': packages['selected_versions'],
                'training_target_epochs': 10000,
                'training_segment_hours': 43,
                'htcondor_max_runtime_seconds': 172800,
                'paired_milestone_spacing_steps': 580000,
                'archive_window': 'manual_stop_only',
                'evaluation_datasets': ['corrected_specteach', 'bmrb100'],
                'evaluation_cfg': [0, 1, 2],
                'evaluation_n_candidates': 10,
                'evaluation_diffusion_steps': 50}

    private_count = 0
    with tempfile.TemporaryDirectory(prefix='chefnmr_production_staging_') as tempdir:
        stage = Path(tempdir)
        private = stage / 'private'
        shared = stage / 'shared'
        for rel in sources:
            copy_file(root, private, rel)
            copy_file(root, shared, rel)
            if file_hash(private / rel) != root_sig[str(rel)]['sha256']:
                raise RuntimeError(f'Source changed during snapshot, please retry: {rel}')
        # Include the backup builder itself in both archives.
        selfpath = Path(__file__).resolve()
        if selfpath.is_file():
            for bundle in (private, shared):
                target = bundle / 'tools/create_chefnmr_production_backup.py'
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(selfpath, target)
        for campaign, campaign_rel in TRAINING_CAMPAIGNS.items():
            campaign_dir = root / campaign_rel
            selected = ['campaign.json', 'campaign.dag']
            selected += [str(p.relative_to(campaign_dir)) for p in
                         sorted((campaign_dir / 'condor').glob('*.sub'))] if (campaign_dir / 'condor').is_dir() else []
            # Include supporting DAG/Condor configuration when present, never logs.
            selected += [str(p.relative_to(campaign_dir)) for p in
                         sorted((campaign_dir / 'condor').glob('*.dag'))] if (campaign_dir / 'condor').is_dir() else []
            for name in sorted(set(selected)):
                src = campaign_dir / name
                if src.is_file() and not src.is_symlink() and src.stat().st_size < 5_000_000:
                    target = private / 'campaigns' / campaign / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, target)
                    private_count += 1
                else:
                    warnings.append(f'Private campaign file missing or too large: {campaign}/{name}')
        # Preserve compact operational state JSON privately; never bundle live checkpoints.
        for state_dir in (
            root / 'reports/checkpoint_guards/paired_archive_C3_C10_state',
            root / 'logs/comparison_checkpoints/experimental_scheduler_v2',
        ):
            if not state_dir.is_dir():
                continue
            for src in state_dir.rglob('*.json'):
                if not src.is_file() or src.is_symlink() or src.stat().st_size > 2_000_000:
                    continue
                dest = private / 'operational_state' / src.relative_to(root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
                private_count += 1
        cron = capture(['crontab', '-l'], root)
        cron_lines = [line for line in cron.get('stdout', '').splitlines()
                      if 'chefnmr-paired-archive' in line or 'paired_chefnmr_archive.py' in line]
        stage_text(private, 'metadata/archive_cron_entry.txt', '\n'.join(cron_lines) if cron_lines else 'Not available')
        stage_text(shared, 'metadata/archive_cron_example.txt',
                   '*/10 * * * * cd <PROJECT_ROOT> && <PROJECT_ROOT>/venv/bin/python '
                   '<PROJECT_ROOT>/reports/checkpoint_guards/paired_chefnmr_archive.py once '
                   '>> <PROJECT_ROOT>/reports/checkpoint_guards/paired_archive_C3_C10_state/cron.log 2>&1')
        stage_metadata(private, 'training_condor_resources.json', hardware)
        stage_metadata(shared, 'training_condor_resources.json', hardware)
        stage_metadata(private, 'source_file_hashes.json', root_sig)
        stage_metadata(shared, 'source_file_hashes.json', root_sig)
        stage_metadata(private, 'input_manifest_hashes.json', data_hashes)
        stage_metadata(shared, 'input_manifest_hashes.json', data_hashes)
        stage_metadata(private, 'provenance.json', {**env_info, 'original_project_root': str(root),
                                                    'scheduled_archive_cron_lines': cron_lines,
                                                    'warnings': warnings})
        stage_metadata(shared, 'provenance.json', env_info)
        stage_metadata(shared, 'selected_package_versions.json', packages)
        stage_metadata(private, 'selected_package_versions.json', packages)
        stage_text(private, 'README.md', private_readme(when, root))
        stage_text(shared, 'README.md', shared_readme(when))
        mk_checksums(private)
        mk_checksums(shared)
        private_file = output / f'ChefNMR_Production_Ready_PRIVATE_{stamp}.tar.gz'
        shared_file = output / f'ChefNMR_Production_Ready_SHAREABLE_{stamp}.tar.gz'
        make_tar(private, private_file, f'ChefNMR_Production_Ready_PRIVATE_{stamp}')
        make_tar(shared, shared_file, f'ChefNMR_Production_Ready_SHAREABLE_{stamp}')

    sums_file = output / 'SHA256SUMS.txt'
    sums_file.write_text(''.join(
        f'{file_hash(f)}  {f.name}\n' for f in (private_file, shared_file)))
    print('PASS: production-ready snapshots written (no training/evaluation jobs changed)')
    for f in (private_file, shared_file, sums_file):
        print(f'{f}: {f.stat().st_size:,} bytes')
    print(f'Included {len(sources)} source/configuration files and {private_count} private campaign/state records')
    if warnings:
        print('WARNINGS:')
        for item in warnings:
            print(' - ' + item)
    print('Private tar includes machine-specific configuration; do NOT distribute as-is.')
    print('Review source/license/path information before sharing the curated tar.')

if __name__ == '__main__':
    main()
