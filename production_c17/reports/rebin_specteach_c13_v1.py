#!/usr/bin/env python3
"""Boundary-aware SpecTeach 13C 80-bin reconstruction for C1/C2 evaluation.

Primary rule (fixed before model evaluation): one representative c_10k peak for
 each originally occupied c_80 bin, with an explicitly audited <=0.075 ppm
 edge tolerance. Map resulting ppm peaks with the EXACT SpectraBase production
 80-interval convention (3.42<=ppm<=231.3).

Reads source HDF5 and the existing prepared experimental evaluation directory.
Never edits either original. Audit mode is read-only. Build mode clones the
prepared directory into a new sibling directory and atomically publishes it.

Requires numpy, scipy, h5py; no model or GPU dependency.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np
from scipy.signal import find_peaks

# FROZEN production converter copied from
# spec2mol-dataset-pipeline/scripts/build_chefnmr_smoke_dataset.py
# (also re-exported in scripts/run_chefnmr_full_conversion.py).
C13_LO = 3.42
C13_HI = 231.3
C13_BINS = 80
OLD_INTERVALS = 79
C10K_PPM = np.linspace(-20.0, 230.0, 10000, dtype=np.float64)
EDGE_TOLERANCE_PPM = 0.075
STRONG = dict(height=0.05, prominence=0.03, distance=4)
WEAK = dict(height=0.01, prominence=0.005, distance=4)


def shifts_to_c80(shifts: np.ndarray) -> np.ndarray:
    """Identical index calculation to the SpectraBase production converter."""
    out = np.zeros(C13_BINS, dtype=np.float32)
    for shift in shifts:
        if shift < C13_LO or shift > C13_HI:
            continue
        if shift == C13_HI:
            idx = C13_BINS - 1
        else:
            fraction = (float(shift) - C13_LO) / (C13_HI - C13_LO)
            idx = int(np.floor(fraction * C13_BINS))
            idx = max(0, min(C13_BINS - 1, idx))
        out[idx] = 1.0
    return out


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(root: Path) -> list[dict[str, str]]:
    with (root / 'manifest.csv').open(newline='') as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != 213:
        raise RuntimeError(f'Expected exactly 213 primary SpecTeach rows; found {len(rows)}')
    for col in ('dataset_id', 'pilot_position'):
        if col not in rows[0]:
            raise RuntimeError(f'Missing manifest field: {col}')
    if len({r['dataset_id'] for r in rows}) != len(rows):
        raise RuntimeError('Duplicate primary dataset IDs')
    if [int(r['pilot_position']) for r in rows] != list(range(len(rows))):
        raise RuntimeError('Manifest order/positions changed')
    return rows


def bin79(shift: float) -> int:
    return int(np.clip(np.floor((shift - C13_LO) / (C13_HI - C13_LO) * OLD_INTERVALS), 0, 79))


def bin80(shift: float) -> int:
    return int(np.flatnonzero(shifts_to_c80([shift]))[0])


def detect_peaks(signal: np.ndarray, kwargs: dict) -> np.ndarray:
    indices, _ = find_peaks(signal, **kwargs)
    return indices[(C10K_PPM[indices] >= C13_LO) & (C10K_PPM[indices] <= C13_HI)]


def candidate_pool(indices: np.ndarray, signal: np.ndarray, lo: float, hi: float, *, boundary: bool):
    out = []
    for i in indices:
        ppm = float(C10K_PPM[i])
        if lo <= ppm < hi:
            if not boundary:
                out.append((int(i), ppm, float(signal[i]), 0.0))
        elif boundary:
            offset = (lo - ppm) if ppm < lo else (ppm - hi)
            if 0 < offset <= EDGE_TOLERANCE_PPM + 1e-12:
                out.append((int(i), ppm, float(signal[i]), float(offset)))
    return out


def reconstruct_one(molecule_id: str, measurement: int, c10k: np.ndarray,
                    original: np.ndarray):
    if c10k.shape != (10000,) or original.shape != (80,):
        raise ValueError(f'{molecule_id}/{measurement}: invalid shapes {c10k.shape}, {original.shape}')
    if not np.isfinite(c10k).all() or not np.isfinite(original).all() or not np.isin(original, (0, 1)).all():
        raise ValueError(f'{molecule_id}/{measurement}: nonfinite or nonbinary source')
    if not np.count_nonzero(original):
        raise RuntimeError(f'{molecule_id}/{measurement}: zero original carbon bins')

    strong = detect_peaks(c10k, STRONG)
    weak = detect_peaks(c10k, WEAK)
    rows = []
    selected_indices = []
    unresolved = []
    for old_bin in np.flatnonzero(original):
        old_bin = int(old_bin)
        lo = C13_LO + old_bin * (C13_HI - C13_LO) / OLD_INTERVALS
        hi = C13_LO + (old_bin + 1) * (C13_HI - C13_LO) / OLD_INTERVALS
        # Rank direct strong local maxima over boundary strong peaks, then
        # weak direct over weak boundary. Do NOT select every noise maximum.
        sources = (
            ('strong_inside', strong, False),
            ('strong_boundary', strong, True),
            ('weak_inside', weak, False),
            ('weak_boundary', weak, True),
        )
        chosen, method = None, None
        for source_name, pool, boundary in sources:
            candidates = candidate_pool(pool, c10k, lo, hi, boundary=boundary)
            if candidates:
                # Highest signal, then smallest ppm; deterministic ties.
                chosen = sorted(candidates, key=lambda x: (-x[2], x[1]))[0]
                method = source_name
                break
        if chosen is None:
            unresolved.append(old_bin)
            continue
        i, ppm, intensity, offset = chosen
        selected_indices.append(i)
        rows.append({
            'molecule_id': molecule_id,
            'measurement_index': measurement,
            'original_bin': old_bin,
            'original_bin_lo_ppm': f'{lo:.9f}',
            'original_bin_hi_ppm': f'{hi:.9f}',
            'peak_index_c10k': i,
            'peak_ppm': f'{ppm:.9f}',
            'peak_relative_intensity': f'{intensity:.9g}',
            'assignment_method': method,
            'outside_original_bin_ppm': f'{offset:.9f}',
            'new_bin': bin80(ppm),
            'selected_peak_old_bin': bin79(ppm),
        })

    if unresolved:
        return None, rows, unresolved
    # Only one representative for each original bin; de-duplicate if an
    # adjacent-boundary signal was selected for two original bins.
    shifts = C10K_PPM[np.asarray(sorted(set(selected_indices)), dtype=int)]
    converted = shifts_to_c80(shifts)
    if converted.shape != (80,) or not np.isin(converted, (0, 1)).all():
        raise AssertionError('Broken output encoder')
    return converted, rows, []


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def run(args):
    src = args.source_h5.expanduser().resolve()
    prepared = args.prepared_dir.expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    if not prepared.is_dir():
        raise FileNotFoundError(prepared)
    rows = read_manifest(prepared)
    n = len(rows)
    ids = [r['dataset_id'] for r in rows]
    h_old = np.load(prepared / 'spectra/h1_10000.npy', allow_pickle=False)
    c_old = np.load(prepared / 'spectra/c13_80.npy', allow_pickle=False)
    cond_old = np.load(prepared / 'spectra/condition_10080.npy', allow_pickle=False)
    if h_old.shape != (n, 10000) or c_old.shape != (n, 80) or cond_old.shape != (n, 10080):
        raise RuntimeError('Prepared array shapes wrong')
    if h_old.dtype != np.float32 or c_old.dtype != np.float32 or cond_old.dtype != np.float32:
        raise RuntimeError('Prepared arrays must be float32')
    if not np.array_equal(cond_old[:, :10000], h_old) or not np.array_equal(cond_old[:, 10000:], c_old):
        raise RuntimeError('Existing prepared 10080 vector does not match its constituents')

    new_c = np.zeros_like(c_old)
    bin_audits, molecule_audits = [], []
    unresolved_all = []
    extra_rebinned = None
    with h5py.File(src, 'r') as h5:
        for pos, mid in enumerate(ids):
            if mid not in h5:
                raise RuntimeError(f'{mid}: missing from raw SpecTeach')
            g = h5[mid]
            orig_h = np.asarray(g['spectra/h_10k'][0], dtype=np.float32)
            orig_c = np.asarray(g['spectra/c_80'][0], dtype=np.float32)
            raw10k = np.asarray(g['spectra/c_10k'][0], dtype=np.float64)
            if not np.array_equal(orig_h, h_old[pos]):
                raise RuntimeError(f'{mid}: original H1 does NOT equal prepared H1')
            if not np.array_equal(orig_c, c_old[pos]):
                raise RuntimeError(f'{mid}: original c80 does NOT equal prepared c80')
            corrected, detail, missing = reconstruct_one(mid, 0, raw10k, orig_c)
            bin_audits.extend(detail)
            if missing:
                unresolved_all.append((mid, 0, missing))
                continue
            new_c[pos] = corrected
            src_bins = orig_c.astype(bool)
            dst_bins = corrected.astype(bool)
            molecule_audits.append({
                'molecule_id': mid,
                'measurement_index': 0,
                'original_occupied_bins': int(np.count_nonzero(src_bins)),
                'corrected_occupied_bins': int(np.count_nonzero(dst_bins)),
                'changed_positions': int(np.count_nonzero(src_bins != dst_bins)),
                'overlap': int(np.count_nonzero(src_bins & dst_bins)),
                'boundary_assignments': sum('boundary' in r['assignment_method'] for r in detail),
                'weak_assignments': sum('weak' in r['assignment_method'] for r in detail),
                'chosen_peak_duplicate_count': len(detail) - len({r['peak_index_c10k'] for r in detail}),
            })
        extra_path = prepared / 'spectra/extra_measurements.npz'
        if extra_path.is_file():
            with np.load(extra_path, allow_pickle=False) as z:
                if not {'molecule_ids', 'h1_10000', 'c13_80'}.issubset(z.files):
                    raise RuntimeError('Extra measurement NPZ structure not recognized')
                eid = np.asarray(z['molecule_ids'])
                eh = np.asarray(z['h1_10000'])
                ec = np.asarray(z['c13_80'])
            if eh.shape != (len(eid), 10000) or ec.shape != (len(eid), 80):
                raise RuntimeError('Invalid extra measurement arrays')
            new_ec = np.zeros_like(ec)
            used = Counter()
            for pos, mid0 in enumerate(eid):
                mid = str(mid0)
                used[mid] += 1
                j = used[mid]
                if mid not in ids or j >= h5[mid]['spectra/c_10k'].shape[0]:
                    raise RuntimeError(f'Extra measurement {mid}/{j} absent from source')
                raw_c = np.asarray(h5[mid]['spectra/c_80'][j], dtype=np.float32)
                raw_h = np.asarray(h5[mid]['spectra/h_10k'][j], dtype=np.float32)
                if not np.array_equal(raw_c, ec[pos]) or not np.array_equal(raw_h, eh[pos]):
                    raise RuntimeError(f'Extra measurement source mismatch: {mid}/{j}')
                corrected, detail, missing = reconstruct_one(
                    mid, j, np.asarray(h5[mid]['spectra/c_10k'][j], dtype=np.float64), raw_c)
                bin_audits.extend(detail)
                if missing:
                    unresolved_all.append((mid, j, missing))
                    continue
                new_ec[pos] = corrected
                molecule_audits.append({
                    'molecule_id': mid,
                    'measurement_index': j,
                    'original_occupied_bins': int(np.count_nonzero(raw_c)),
                    'corrected_occupied_bins': int(np.count_nonzero(corrected)),
                    'changed_positions': int(np.count_nonzero(raw_c != corrected)),
                    'overlap': int(np.count_nonzero(raw_c.astype(bool) & corrected.astype(bool))),
                    'boundary_assignments': sum('boundary' in r['assignment_method'] for r in detail),
                    'weak_assignments': sum('weak' in r['assignment_method'] for r in detail),
                    'chosen_peak_duplicate_count': len(detail) - len({r['peak_index_c10k'] for r in detail}),
                })
            extra_rebinned = {'molecule_ids': eid, 'h1_10000': eh, 'c13_80': new_ec}

    summary = {
        'schema': 'spec2mol_specteach_boundary_aware_c13_rebin_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'original_source_h5': str(src),
        'original_source_sha256': sha256(src),
        'original_prepared_dir': str(prepared),
        'original_manifest_sha256': sha256(prepared / 'manifest.csv'),
        'original_h1_sha256': sha256(prepared / 'spectra/h1_10000.npy'),
        'original_c13_sha256': sha256(prepared / 'spectra/c13_80.npy'),
        'molecule_count_primary': n,
        'additional_measurement_count': 0 if extra_rebinned is None else len(extra_rebinned['molecule_ids']),
        'reconstructed_measurements': len(molecule_audits),
        'original_bin_assignments': len(bin_audits) + sum(len(bins) for _, _, bins in unresolved_all),
        'unresolved': [{'molecule_id': mid, 'measurement_index': j, 'original_bins': bins}
                       for mid, j, bins in unresolved_all],
        'assignment_method_counts': dict(Counter(r['assignment_method'] for r in bin_audits)),
        'mean_occupied_original_primary': float(np.count_nonzero(c_old, axis=1).mean()),
        'mean_occupied_corrected_primary': float(np.count_nonzero(new_c, axis=1).mean()),
        'n_primary_vectors_changed': int(np.count_nonzero(np.any(new_c != c_old, axis=1))),
        'n_primary_vectors_identical': int(np.count_nonzero(np.all(new_c == c_old, axis=1))),
        'ppm_axis_10k': {'low': -20.0, 'high': 230.0, 'points': 10000, 'orientation': 'ascending'},
        'old_79_interval_model': {'ppm_lo': C13_LO, 'ppm_hi': C13_HI, 'intervals': OLD_INTERVALS,
                                  'verification': 'empirical reconstructed indexing, not original code verified'},
        'corrected_80_interval_model': {'ppm_lo': C13_LO, 'ppm_hi': C13_HI, 'intervals': C13_BINS,
                                        'converter': 'frozen production shifts_to_c80'},
        'peak_detection': {'strong': STRONG, 'weak': WEAK,
                           'edge_tolerance_ppm': EDGE_TOLERANCE_PPM,
                           'priority': ['strong_inside', 'strong_boundary', 'weak_inside', 'weak_boundary'],
                           'primary_peak_selection': 'highest-intensity qualifying peak per originally occupied bin; de-duplicate source peak indices'},
        'limitations': [
            'Reconstruction from processed c_10k trace and original c_80; not original unquantized experimental peak list.',
            'Single representative peak per old occupied bin may lose multiple 13C resonances sharing an original bin.',
            'Boundary assignments are heuristic and must be reported.',
            'No parameter chosen using downstream model accuracy.',
        ],
    }
    print(f'PRIMARY MOL COUNT: {n}')
    print('ASSIGNMENT COUNTS:', summary['assignment_method_counts'])
    print('UNRESOLVED:', len(unresolved_all))
    for x in unresolved_all:
        print(' UNRESOLVED', x)
    print('VECTORS CHANGED:', summary['n_primary_vectors_changed'], '/', n)
    print('AVERAGE OCCUPIED BINS: old=', round(summary['mean_occupied_original_primary'], 3),
          'new=', round(summary['mean_occupied_corrected_primary'], 3))

    if args.mode == 'audit':
        print('AUDIT FINISHED (NO OUTPUT DATASET CREATED)')
        return
    if unresolved_all:
        raise RuntimeError('Unresolved carbon bins: refusing to build an incomplete evaluation dataset')

    target = args.output_dir.expanduser().resolve()
    if target.exists():
        raise FileExistsError('Refusing overwrite of existing output: ' + str(target))
    if target in prepared.parents or target == prepared or prepared in target.parents:
        raise RuntimeError('Output cannot contain/overlap the original input directory')
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.specteach_rebinned_build_', dir=target.parent))
    published = False
    try:
        shutil.copytree(prepared, tmp, dirs_exist_ok=True)
        np.save(tmp / 'spectra/c13_80.npy', new_c, allow_pickle=False)
        np.save(tmp / 'spectra/condition_10080.npy', np.concatenate((h_old, new_c), axis=1), allow_pickle=False)
        if extra_rebinned is not None:
            np.savez_compressed(tmp / 'spectra/extra_measurements.npz', **extra_rebinned)
        validation = tmp / 'validation'
        validation.mkdir(exist_ok=True)
        write_csv(validation / 'c13_peak_assignments.csv', bin_audits,
                  ['molecule_id', 'measurement_index', 'original_bin',
                   'original_bin_lo_ppm', 'original_bin_hi_ppm', 'peak_index_c10k',
                   'peak_ppm', 'peak_relative_intensity', 'assignment_method',
                   'outside_original_bin_ppm', 'new_bin', 'selected_peak_old_bin'])
        write_csv(validation / 'c13_molecule_audit.csv', molecule_audits,
                  ['molecule_id', 'measurement_index', 'original_occupied_bins',
                   'corrected_occupied_bins', 'changed_positions', 'overlap',
                   'boundary_assignments', 'weak_assignments', 'chosen_peak_duplicate_count'])
        (validation / 'c13_rebin_provenance.json').write_text(json.dumps(summary, indent=2) + '\n')
        with (tmp / 'README.md').open('a') as fh:
            fh.write('\n## 13C grid harmonization\n'
                     'The original official SpecTeach c_80 array is preserved only in the prior dataset.\n'
                     'In this dataset, carbon arrays were reconstructed from original experimental c_10k traces\n'
                     'using one representative peak per occupied original bin, a <=0.075 ppm boundary tolerance,\n'
                     'then the 80-interval SpectraBase production converter. See validation/c13_rebin_provenance.json.\n'
                     'No 1H spectra, molecular formulas, reference structures, or molecule order were changed.\n')
        checksums = tmp / 'checksums.sha256'
        with checksums.open('w') as fh:
            for p in sorted(x for x in tmp.rglob('*') if x.is_file() and x != checksums):
                fh.write(f'{sha256(p)}  {p.relative_to(tmp).as_posix()}\n')
        # Gate outputs before rename.
        h_saved = np.load(tmp / 'spectra/h1_10000.npy', allow_pickle=False)
        c_saved = np.load(tmp / 'spectra/c13_80.npy', allow_pickle=False)
        cond_saved = np.load(tmp / 'spectra/condition_10080.npy', allow_pickle=False)
        if not np.array_equal(h_saved, h_old):
            raise RuntimeError('H1 parity FAILED')
        if not np.array_equal(c_saved, new_c):
            raise RuntimeError('C13 save parity FAILED')
        if not np.array_equal(cond_saved[:, :10000], h_old) or not np.array_equal(cond_saved[:, 10000:], new_c):
            raise RuntimeError('Combined condition parity FAILED')
        if sha256(tmp / 'manifest.csv') != summary['original_manifest_sha256']:
            raise RuntimeError('Manifest changed')
        if not np.isin(c_saved, [0, 1]).all() or c_saved.dtype != np.float32:
            raise RuntimeError('C13 binary validation FAILED')
        tmp.rename(target)
        published = True
        print('BUILD PASS:', target)
        print('H1, MANIFEST, CONDITION, C13, SOURCE PARITY PASS')
        print('CHECKSUMS:', target / 'checksums.sha256')
    finally:
        if not published:
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--source-h5', type=Path, required=True, help='Unmodified original real-specteach/molecules.h5')
    p.add_argument('--prepared-dir', type=Path, required=True, help='Original SpecTeach 213-molecule evaluator directory')
    p.add_argument('--output-dir', type=Path, help='New output directory; mandatory for --mode build')
    p.add_argument('--mode', choices=['audit', 'build'], default='audit', help='Audit is read-only; build clones into new directory')
    args = p.parse_args()
    if args.mode == 'build' and not args.output_dir:
        p.error('--output-dir is required for --mode build')
    run(args)


if __name__ == '__main__':
    main()
