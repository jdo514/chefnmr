#!/usr/bin/env python3
"""Read-only 13C 80-bin provenance and shift audit for ChefNMR/MAS thesis.

Three sources:
  E: prepared SpecTeach array (direct, unchanged copy of official real-SpecTeach c_80)
  O: official original SpectraBase `spectra/c_80` from ChefNMR release
  R: newly generated Spec2Mol SpectraBase `spectra/c_80[0]`

Modes:
  extract: export a small, molecular-ID-keyed official SpectraBase subset
  compare: evaluate three pairs across zero-padded bin shifts -2..+2.

Shifts ALWAYS apply to the FIRST named spectrum in a pair.  +1 sends bin i -> i+1;
no wraparound. For the opposite convention, read the swapped pair as -1.
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

SHIFTS = (-2, -1, 0, 1, 2)
PAIRS = (
    ("SpecTeach_vs_original_SpectraBase", "specteach", "official_sb"),
    ("SpecTeach_vs_regenerated_SpectraBase", "specteach", "regenerated_sb"),
    ("original_vs_regenerated_SpectraBase", "official_sb", "regenerated_sb"),
)


def file_info(p):
    p = Path(p).expanduser().resolve()
    return {"path": str(p), "bytes": p.stat().st_size} if p.is_file() else None


def h5_row(h5, molecule_id, require_variants=False, require_single=False):
    key = f"{molecule_id}/spectra/c_80"
    if key not in h5:
        return None
    raw = np.asarray(h5[key][()])
    if raw.ndim == 1 and raw.shape == (80,):
        if require_variants:
            raise ValueError(f"Expected generated reference + variants for {molecule_id}, got {raw.shape}")
        spectrum = raw
    elif raw.ndim == 2 and raw.shape[1] == 80 and raw.shape[0] >= 1:
        if require_single and raw.shape[0] != 1:
            raise ValueError(f"Expected exactly one original spectrum for {molecule_id}, got {raw.shape}; was a generated dataset supplied by mistake?")
        if require_variants and raw.shape[0] != 11:
            raise ValueError(f"Expected 11 generated variants for {molecule_id}, got {raw.shape}")
        spectrum = raw[0]
    else:
        raise ValueError(f"Unexpected spectrum shape for {molecule_id}: {raw.shape}")
    return binary(spectrum, f"{molecule_id} in {h5.filename}")


def binary(x, source):
    x = np.asarray(x)
    if x.shape != (80,):
        raise ValueError(f"{source}: expected 80 bins, got {x.shape}")
    if not np.isfinite(x).all() or not np.isin(x, [0, 1]).all():
        raise ValueError(f"{source}: expected finite binary c_80 values")
    return x.astype(bool, copy=False)


def shift_first(arr, shift):
    result = np.zeros(80, dtype=bool)
    if shift == 0:
        return arr.copy()
    if shift > 0:
        result[shift:] = arr[:-shift]
    else:
        result[:shift] = arr[-shift:]
    return result


def scores(first, second, shift, mask=False):
    a = shift_first(first, shift)
    b = second.copy()
    if mask:
        a[23:28] = False
        b[23:28] = False
    overlap = int(np.count_nonzero(a & b))
    na = int(np.count_nonzero(a))
    nb = int(np.count_nonzero(b))
    f1 = 2 * overlap / (na + nb) if na + nb else 1.0
    return f1, overlap, na, nb


def ids_from_manifest(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"source_molecule_id", "pilot_position", "canonical_smiles"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Manifest requires source_molecule_id, pilot_position, canonical_smiles")
    ids = [str(r['source_molecule_id']).zfill(7) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate molecule IDs in manifest")
    return rows, ids


def run_extract(args):
    input_path = args.original_h5.expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Official SpectraBase file not found: {input_path}")
    id_file = args.ids.expanduser().resolve()
    ids = [line.strip().zfill(7) for line in id_file.read_text().splitlines() if line.strip()]
    if len(ids) != len(set(ids)):
        raise ValueError("ID list has duplicates")
    available = []
    missing = []
    rows = []
    with h5py.File(input_path, 'r') as h5:
        for mid in ids:
            value = h5_row(h5, mid, require_single=True)
            if value is None:
                missing.append(mid)
            else:
                available.append(mid)
                rows.append(value.astype(np.uint8))
    out = args.out.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite: {out}")
    np.savez_compressed(out, ids=np.asarray(available), c13=np.stack(rows),
                        source=np.asarray(str(input_path)))
    print(f"EXTRACT PASS: {len(available)} found, {len(missing)} missing; {out}")
    print("MISSING ORIGINAL SPECTRABASE IDs:", ', '.join(missing) if missing else '(none)')
    print("COPY THIS SMALL .NPZ TO INDIUM; source HDF5 is not modified.")


def load_official(args, ids):
    if args.original_h5:
        path = args.original_h5.expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"Original SpectraBase HDF5 missing: {path}")
        with h5py.File(path, 'r') as h5:
            values = {mid: h5_row(h5, mid, require_single=True) for mid in ids}
        return {k: v for k, v in values.items() if v is not None}, file_info(path)
    if args.original_npz:
        path = args.original_npz.expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"Original SpectraBase subset NPZ missing: {path}")
        with np.load(path, allow_pickle=False) as z:
            subset_origin = str(z['source'].item()) if 'source' in z.files else '(unknown)'
            if subset_origin and Path(subset_origin).expanduser().resolve() == args.regenerated_h5.expanduser().resolve():
                raise ValueError('Official subset was extracted from regenerated training HDF5: wrong source')
            original_ids = [str(x).zfill(7) for x in z['ids']]
            c13 = z['c13']
            if c13.shape != (len(original_ids), 80):
                raise ValueError("Malformed official SpectraBase NPZ")
            if len(set(original_ids)) != len(original_ids):
                raise ValueError("Duplicate IDs in official SpectraBase subset")
            values = {mid: binary(v, f"official {mid}") for mid, v in zip(original_ids, c13)}
        return values, file_info(path)
    raise ValueError("Supply --original-h5 or --original-npz")


def save_csv(path, records, headers):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=headers, extrasaction='ignore')
        w.writeheader()
        w.writerows(records)


def run_compare(args):
    manifest = args.manifest.expanduser().resolve()
    prepared = args.specteach_npy.expanduser().resolve()
    regenerated = args.regenerated_h5.expanduser().resolve()
    for f in (manifest, prepared, regenerated):
        if not f.is_file():
            raise SystemExit(f"Required input file not found: {f}")
    if args.original_h5 and args.original_h5.expanduser().resolve() == regenerated:
        raise ValueError('Original SpectraBase source and regenerated training file cannot be the same file')
    out = args.out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    records, mids = ids_from_manifest(manifest)
    expected = len(mids)
    spec_array = np.load(prepared, mmap_mode='r', allow_pickle=False)
    if spec_array.shape != (expected, 80):
        raise ValueError(f"SpecTeach npy must be ({expected},80), got {spec_array.shape}")
    specteach = {}
    smiles = {}
    for row in records:
        mid = str(row['source_molecule_id']).zfill(7)
        position = int(row['pilot_position'])
        if not 0 <= position < len(records):
            raise ValueError(f"Incorrect pilot_position: {mid}={position}")
        specteach[mid] = binary(spec_array[position], f"SpecTeach {mid}")
        smiles[mid] = row['canonical_smiles']

    official, official_provenance = load_official(args, mids)
    with h5py.File(regenerated, 'r') as h5:
        generated = {mid: h5_row(h5, mid, require_variants=True) for mid in mids}
    generated = {k: v for k, v in generated.items() if v is not None}
    common = [mid for mid in mids if mid in official and mid in generated]
    if not common:
        raise RuntimeError("No three-way overlapping IDs; verify source files")
    print(f"Manifest: {len(mids)}, original SpectraBase: {len(official)}, regenerated: {len(generated)}, THREE-WAY: {len(common)}")
    missing_off = sorted(set(mids) - set(official))
    missing_new = sorted(set(mids) - set(generated))
    print(f"Missing in original: {missing_off}\nMissing in regenerated: {missing_new}")
    if args.require_209 and len(common) != 209:
        raise RuntimeError(f"Expected 209 shared IDs but found {len(common)}; stopping to avoid misleading comparison")

    official_specteach_provenance = None
    if args.official_specteach_h5:
        source = args.official_specteach_h5.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        with h5py.File(source, 'r') as h5:
            for mid in mids:
                row = h5_row(h5, mid)
                if row is None or not np.array_equal(row, specteach[mid]):
                    raise RuntimeError(f"Source SpecTeach and prepared SpecTeach differ for {mid}")
        official_specteach_provenance = file_info(source)
        print("EXACT PARITY PASS: prepared SpecTeach equals official source first measurement for every manifest molecule")

    sources = {'specteach': specteach, 'official_sb': official, 'regenerated_sb': generated}
    detail = []
    summary = []
    counts = []
    text_lines = []
    for pair_name, first_name, second_name in PAIRS:
        for masked in (False, True):
            mode = 'masked23to27' if masked else 'raw'
            fm = np.zeros((len(common), len(SHIFTS)))
            om = np.zeros_like(fm, dtype=int)
            na_m = np.zeros_like(fm, dtype=int)
            nb_m = np.zeros_like(fm, dtype=int)
            for i, mid in enumerate(common):
                a = sources[first_name][mid]
                b = sources[second_name][mid]
                for j, shift in enumerate(SHIFTS):
                    f1, overlap, na, nb = scores(a,b,shift,mask=masked)
                    fm[i,j], om[i,j], na_m[i,j], nb_m[i,j] = f1,overlap,na,nb
            best = np.max(fm, axis=1)
            tied = np.isclose(fm, best[:,None], atol=1e-12, rtol=0)
            nbest = tied.sum(axis=1)
            unique_best = {k:int(((nbest==1)&tied[:,j]).sum()) for j,k in enumerate(SHIFTS)}
            unique_best['ties'] = int((nbest>1).sum())
            plus = fm[:,SHIFTS.index(1)]
            zero = fm[:,SHIFTS.index(0)]
            improved = int((plus>zero+1e-12).sum())
            worsened = int((plus<zero-1e-12).sum())
            unchanged = len(common)-improved-worsened
            msg=(f'{pair_name} / {mode}: n={len(common)}; '
                 f'unique best shifts {unique_best}; +1 vs 0: '
                 f'better={improved}, worse={worsened}, equal={unchanged}')
            print(msg)
            text_lines.append(msg)
            for j, shift in enumerate(SHIFTS):
                tp = int(om[:,j].sum())
                denom = int(na_m[:,j].sum()+nb_m[:,j].sum())
                summary.append({
                    'comparison': pair_name, 'mask': mode, 'shift_first_spectrum_bins': shift,
                    'n_molecules':len(common), 'mean_f1':float(fm[:,j].mean()),
                    'median_f1':float(np.median(fm[:,j])),
                    'pooled_f1':float(2*tp/denom if denom else 1),
                    'mean_overlap_bins':float(om[:,j].mean()),
                    'unique_best_count':unique_best.get(shift,0),
                    'plus1_better_than_zero':improved, 'plus1_worse_than_zero':worsened,
                    'plus1_tied_with_zero':unchanged,
                })
            for key,val in unique_best.items():
                counts.append({'comparison':pair_name,'mask':mode,'unique_best_shift':key,'n_molecules':val})
            for i, mid in enumerate(common):
                detail_row = {'source_molecule_id':mid,'canonical_smiles':smiles[mid],
                              'comparison':pair_name,'mask':mode,
                              'first_spectrum':first_name,'second_spectrum':second_name,
                              'first_peaks': ';'.join(map(str,np.flatnonzero(sources[first_name][mid]))),
                              'second_peaks': ';'.join(map(str,np.flatnonzero(sources[second_name][mid]))),
                              'unique_best_shift': (str(SHIFTS[int(np.argmax(fm[i]))]) if nbest[i]==1 else 'tie'),
                              'best_shift_candidates':';'.join(str(SHIFTS[j]) for j in range(len(SHIFTS)) if tied[i,j]),
                              'delta_f1_plus1_vs_zero':float(fm[i,SHIFTS.index(1)]-fm[i,SHIFTS.index(0)])}
                for j, shift in enumerate(SHIFTS):
                    detail_row[f'f1_shift_{shift:+d}']=float(fm[i,j])
                    detail_row[f'overlap_shift_{shift:+d}']=int(om[i,j])
                detail.append(detail_row)
    save_csv(out/'threeway_summary.csv', summary, list(summary[0]))
    save_csv(out/'threeway_best_shift_counts.csv', counts, list(counts[0]))
    save_csv(out/'threeway_per_molecule.csv', detail, list(detail[0]))
    provenance={
      'created_utc':datetime.now(timezone.utc).isoformat(),
      'manifest':file_info(manifest), 'prepared_specteach':file_info(prepared),
      'official_specteach_h5_optional_parity_test':official_specteach_provenance,
      'official_spectrabase':official_provenance,
      'regenerated_spectrabase':file_info(regenerated),
      'specTeach_origin':'ChefNMR real-specteach; prepared c_80 copied without rebinning; first paired measurement',
      'official_SpectraBase':'ChefNMR release (not used in these training campaigns)',
      'regenerated_SpectraBase':'Spec2Mol/Mnova predicted c_80, index 0 reference; indices 1-10 augmentations',
      'shift_definition':'Shift applies only to FIRST named array; +1 moves occupied bin i to i+1, zero padding, last bin lost.',
      'mask_definition':'masked23to27 sets bins 23 through 27 inclusive to zero AFTER shifting, in BOTH vectors; sensitivity check only',
      'matched_ids': common,'missing_in_original_spectrabase':missing_off,
      'missing_in_regenerated_spectrabase':missing_new,
    }
    (out/'threeway_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    (out/'threeway_report.txt').write_text('\n'.join(text_lines)+'\n')
    print('FINISHED. Results:',out)
    print('  threeway_summary.csv, threeway_best_shift_counts.csv, threeway_per_molecule.csv, threeway_provenance.json, threeway_report.txt')
    print('IMPORTANT: the +1 sign refers to bin INDEX, not necessarily ppm increasing.')


def build_parser():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub=parser.add_subparsers(dest='mode',required=True)
    extract=sub.add_parser('extract',help='Produce small official SpectraBase subset on local machine')
    extract.add_argument('--original-h5',required=True,type=Path)
    extract.add_argument('--ids',required=True,type=Path)
    extract.add_argument('--out',required=True,type=Path)
    extract.set_defaults(func=run_extract)
    compare=sub.add_parser('compare',help='Three-way pairwise F1 and bin-shift audit')
    compare.add_argument('--manifest',type=Path,default=Path('data/external_evaluation/specteach_chefnmr_graph_v1/manifest.csv'))
    compare.add_argument('--specteach-npy',type=Path,default=Path('data/external_evaluation/specteach_chefnmr_graph_v1/spectra/c13_80.npy'))
    compare.add_argument('--regenerated-h5',type=Path,default=Path('data/molecules.h5'))
    src=compare.add_mutually_exclusive_group(required=True)
    src.add_argument('--original-h5',type=Path,help='Original ChefNMR SpectraBase source molecules.h5')
    src.add_argument('--original-npz',type=Path,help='Subset NPZ produced by extract mode')
    compare.add_argument('--official-specteach-h5',type=Path,help='Optional direct parity check of prepared SpecTeach vs released real-SpecTeach H5')
    compare.add_argument('--out-dir',type=Path,default=Path('reports/specteach_c13_three_way'))
    compare.add_argument('--require-209',action='store_true',help='Fail unless exactly 209 common molecules')
    compare.set_defaults(func=run_compare)
    return parser


if __name__=='__main__':
    args=build_parser().parse_args()
    args.func(args)
