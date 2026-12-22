#!/usr/bin/env python3
"""Extract a deterministic v3.4 held-out validation cohort (synthetic variant 0).
No conformer coordinates, reference bonds, or 3D geometry are passed to inference.
Source: selections/benchmark_molecule_disjoint_v1/val.npy, not the old split.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import tempfile
import shutil
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor

SEED = 20261103
EXCLUDE_VAL = (292058, 295115)
DEFAULT_N_TRAIN = 100
DEFAULT_N_VAL = 100
CANON_DECODER = None  # read from source, do not assume element order


def checksum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def decode(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def pick_frozen_cohort(split_dir: Path, n: int, metadata_path: Path | None = None):
    """New independent cohort from current v3.4 validation population.

    NEVER reuse strict_clean_conformers_v1/val: many members of that historical
    population could be included in the v3.4 continuation training population.
    """
    train_file = split_dir / 'train.npy'
    val_file = split_dir / 'val.npy'
    train = np.load(train_file, allow_pickle=False)
    val = np.load(val_file, allow_pickle=False)
    manifest_file = split_dir / 'manifest.json'
    manifest = json.loads(manifest_file.read_text())
    expected = (int(manifest['train_molecules']), int(manifest['validation_molecules']))
    if (len(train), len(val)) != expected:
        raise RuntimeError(f'Current split sizes inconsistent: {(len(train),len(val))} != {expected}')
    if manifest.get('selection_name') != 'benchmark_molecule_disjoint_v1':
        raise RuntimeError('Not the v3.4 benchmark_molecule_disjoint_v1 selection')
    if expected != (127481, 14165):
        raise RuntimeError(f'Unexpected v3.4 train/validation population {expected}')
    for split, arr, path in [('train',train,train_file),('val',val,val_file)]:
        if checksum(path) != manifest['split_file_sha256'][split]:
            raise RuntimeError(f'{split} split hash differs from frozen campaign')
        if arr.ndim != 1 or arr.dtype.kind not in 'iu' or len(np.unique(arr))!=len(arr):
            raise RuntimeError(f'{split} split contains invalid/duplicate IDs')
    if np.intersect1d(train, val).size:
        raise RuntimeError('Current train/validation overlap')
    if any(manifest.get('audit',{}).get(k)!=0 for k in (
        'benchmark_exact_structure_overlap_train',
        'benchmark_exact_structure_overlap_val',
        'train_val_structure_identity_overlap',
        'previously_trained_validation_overlap')):
        raise RuntimeError('Current benchmark leakage audit failed')
    if not (1 <= n <= len(val)):
        raise ValueError(f'Expected 1..{len(val)} validation molecules; got {n}')
    rng = np.random.default_rng(SEED)
    # The source array is frozen; keep seed and pool hash in audit.
    chosen = sorted(int(x) for x in rng.choice(val, size=n, replace=False))
    if set(chosen).intersection(set(map(int,train))):
        raise RuntimeError('Sample unexpectedly contains a training molecule')
    return chosen, manifest, True

def extract_one(group: h5py.Group, mid: int, position: int, target_dir: Path, expected_decoder):
    if 'spectra/h_10k' not in group or 'spectra/c_80' not in group:
        raise RuntimeError(f'{mid}: missing original ChefNMR spectral arrays')
    hds, cds = group['spectra/h_10k'], group['spectra/c_80']
    if hds.ndim != 2 or hds.shape[1] != 10000 or hds.shape[0] < 1:
        raise RuntimeError(f'{mid}: unexpected proton spectra shape {hds.shape}')
    if cds.ndim != 2 or cds.shape[1] != 80 or cds.shape[0] != hds.shape[0]:
        raise RuntimeError(f'{mid}: unexpected carbon spectra shape {cds.shape}')
    h = np.asarray(hds[0], dtype=np.float32)
    c = np.asarray(cds[0], dtype=np.float32)
    af = group['atom_features']
    atom_mask = np.asarray(af['atom_mask'][()], dtype=np.float32)
    onehot = np.asarray(af['atom_one_hot'][()], dtype=np.float32)
    decoder = [decode(x) for x in af['atom_decoder'][()]]
    if expected_decoder is not None and decoder != expected_decoder:
        raise RuntimeError(f'{mid}: atom decoder differs from prior molecule: {decoder} vs {expected_decoder}')
    if not (onehot.ndim == 2 and onehot.shape[1] == len(decoder) and
            atom_mask.shape == (onehot.shape[0],)):
        raise RuntimeError(f'{mid}: incompatible atom feature arrays')
    if not (np.isfinite(h).all() and np.isfinite(c).all() and np.isfinite(onehot).all()
            and np.isfinite(atom_mask).all()):
        raise RuntimeError(f'{mid}: nonfinite source values')
    if not (np.isin(c,[0,1]).all() and np.isin(atom_mask,[0,1]).all()):
        raise RuntimeError(f'{mid}: invalid carbon encoding or mask')
    if not np.allclose(onehot[atom_mask.astype(bool)].sum(axis=1), 1.,atol=1e-6):
        raise RuntimeError(f'{mid}: invalid one-hot atom features')
    native_symbols = [decoder[int(i)] for i in np.argmax(onehot[atom_mask.astype(bool)], axis=1)]
    if not (0 < len(native_symbols) <= 59 and set(native_symbols).issubset({'C','H','N','O'})):
        raise RuntimeError(f'{mid}: incompatible atom features {native_symbols}')
    smiles = decode(group.attrs['smiles'])
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise RuntimeError(f'{mid}: invalid source SMILES {smiles}')
    molh = Chem.AddHs(mol)
    from collections import Counter
    expected_formula = Counter(a.GetSymbol() for a in molh.GetAtoms())
    actual_formula = Counter(native_symbols)
    if actual_formula != expected_formula:
        raise RuntimeError(f'{mid}: source atom features do not match reference molecular formula: {actual_formula} != {expected_formula}')
    # Chemically valid graph reference only; 2D drawing coordinates are NOT model inputs.
    rdDepictor.Compute2DCoords(mol)
    sdf_path = target_dir / 'structures' / f'{mid:07d}.sdf'
    writer = Chem.SDWriter(str(sdf_path))
    writer.write(mol)
    writer.close()
    checkmol = Chem.MolFromMolFile(str(sdf_path), removeHs=False)
    if checkmol is None or Chem.MolToSmiles(checkmol,isomericSmiles=False) != Chem.MolToSmiles(mol,isomericSmiles=False):
        raise RuntimeError(f'{mid}: SDF roundtrip mismatch')
    return h,c,decoder,dict(
        pilot_position=position,
        dataset_row=int(mid),
        dataset_id=f'{mid:07d}',
        smiles=smiles,
        canonical_smiles=Chem.MolToSmiles(mol,isomericSmiles=False),
        reference_structure=f'structures/{mid:07d}.sdf',
        atom_symbols_training_order_json=json.dumps(native_symbols,separators=(',',':')),
        atom_decoder_source_json=json.dumps(decoder,separators=(',',':')),
        source_variant_index=0,
        frozen_split='benchmark_molecule_disjoint_v1/val',
        n_atoms_with_h=len(native_symbols),
        h1_maxabs=float(np.max(np.abs(h))),
        c13_occupied_bins=int(np.count_nonzero(c)),
    )


def run(args):
    base = args.base.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else (base / 'data/external_evaluation/stageA_disjoint_val100_v1').resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists, refusing overwrite: {output}')
    split_dir = base / 'selections/benchmark_molecule_disjoint_v1'
    selected, selection_manifest, validated = pick_frozen_cohort(split_dir,args.n)
    h5path = base/'data/molecules.h5'
    if not h5path.is_file():
        raise FileNotFoundError(h5path)
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.synthetic_val_build_',dir=output.parent))
    done = False
    try:
        for name in ('spectra','structures','validation'):
            (work/name).mkdir()
        hs,cs,records=[],[],[]
        decoder0=None
        with h5py.File(h5path,'r',swmr=True) as h5:
            for pos,mid in enumerate(selected):
                key=f'{mid:07d}'
                if key not in h5:
                    raise KeyError(f'Frozen validation ID missing in master HDF5: {key}')
                h,c,decoder,rec=extract_one(h5[key],mid,pos,work,decoder0)
                if decoder0 is None:
                    decoder0=decoder
                hs.append(h);cs.append(c);records.append(rec)
                if pos<5 or pos+1==len(selected) or (pos+1)%25==0:
                    print(f'{pos+1:3d}/{len(selected)} ID={key} H={h.shape} Cbins={rec["c13_occupied_bins"]} atoms={rec["n_atoms_with_h"]}',flush=True)
        h_arr=np.stack(hs).astype(np.float32)
        c_arr=np.stack(cs).astype(np.float32)
        cond=np.concatenate([h_arr,c_arr],axis=1)
        np.save(work/'spectra/h1_10000.npy',h_arr,allow_pickle=False)
        np.save(work/'spectra/c13_80.npy',c_arr,allow_pickle=False)
        np.save(work/'spectra/condition_10080.npy',cond,allow_pickle=False)
        with (work/'manifest.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
        report={
            'schema':'stageA_disjoint_synthetic_validation_chefnmr_graph_v1',
            'created_utc':datetime.now(timezone.utc).isoformat(),
            'frozen_selection':'benchmark_molecule_disjoint_v1',
            'train_count':127481,'val_count':14165,
            'n_molecules':len(records),'seed':SEED,
            'validation_split_sha256':checksum(split_dir/'val.npy'),
            'train_split_sha256':checksum(split_dir/'train.npy'),
            'split_manifest_sha256':checksum(split_dir/'manifest.json'),
            'split_audit':selection_manifest['audit'],
            'source_hdf5':str(h5path),
            'source_reference_variant_index':0,
            'source_atom_decoder':decoder0,
            'source_group_keys': [f'{mid:07d}' for mid in selected],
            'prohibited_source_data':'atom_features/atom_coords not opened; SDF 2D only for graph scoring',
            'source_arrays':['spectra/h_10k[0]','spectra/c_80[0]','atom_features/atom_one_hot','atom_features/atom_mask','atom_features/atom_decoder','attrs/smiles'],
            'native_atom_order':'The manifest preserves exact HDF5 atom-feature order; Stage A evaluator must consume atom_symbols_training_order_json',
            'benchmark_role':'v3.4 current molecule-disjoint validation; used to select checkpoints, not an independent test set',
            'checks':dict(split_membership=True,source_spectra_finite=True,source_c13_binary=True,
                          source_formula_atom_features_agree=True,graph_sdf_roundtrip=True),
        }
        (work/'validation/extraction_audit.json').write_text(json.dumps(report,indent=2)+'\n')
        (work/'README.md').write_text(
            '# ChefNMR-S synthetic validation graph identification benchmark\n\n'
            'Frozen cohort from benchmark_molecule_disjoint_v1/val.npy, seed 20261103, variant 0.\n'
            'No 3D reference coordinates have been exported or opened.\n'
            'The manifest contains atom_symbols_training_order_json for exact training-atom ordering.\n'
            "Run with the Stage A evaluator, which consumes this column.\n"
            'Validation cohort; not an independent test partition. Do not substitute the historical strict_clean validation sample.\n'
        )
        with (work/'checksums.sha256').open('w') as f:
            for path in sorted(x for x in work.rglob('*') if x.is_file() and x.name!='checksums.sha256'):
                f.write(f'{checksum(path)}  {path.relative_to(work).as_posix()}\n')
        if args.dry_run:
            print('DRY RUN: all source checks and conversion passed; temporary outputs discarded.',flush=True)
        else:
            work.rename(output)
            done=True
            print(f'OUTPUT: {output}',flush=True)
            print(f'H1 {h_arr.shape} C13 {c_arr.shape} condition {cond.shape}',flush=True)
            print('SYNTHETIC VALIDATION EXTRACTION PASS',flush=True)
    finally:
        if not done:
            shutil.rmtree(work,ignore_errors=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=Path.home()/'spec2mol-chefnmr')
    p.add_argument('--output',type=Path)
    p.add_argument('--n',type=int,default=100,help='Reproducible random sample from current held-out v3.4 validation population')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    run(args)


if __name__=='__main__':
    main()
