#!/usr/bin/env python3
"""CPU-only validation of full-read versus selected-variant ChefNMR HDF5 loading.
Run from ~/spec2mol-chefnmr after applying the patch.
"""
import multiprocessing
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str((ROOT / 'chefnmr').resolve()))

from src.data.factory.factory import MoleculeFactory
from src.data.datamodule import NMRDataset

DATA_DIR = ROOT / 'data'
FILE = DATA_DIR / 'molecules.h5'
assert FILE.is_file(), FILE

with h5py.File(FILE, 'r') as file:
    ids = sorted(k for k in file.keys() if k.isdigit())[:3]
assert len(ids) == 3, ids

factory = MoleculeFactory(datadir=DATA_DIR, mode='r')

print('=== FACTORY FULL VS SELECTIVE READS ===')
for mid in ids:
    full = factory.get_molecule_data_by_idx(mid, include_skeleton_smiles=False)
    specs = full['spectra']
    assert specs['h_10k'].shape == (11, 10000), specs['h_10k'].shape
    assert specs['c_80'].shape == (11, 80), specs['c_80'].shape
    assert isinstance(full['smiles'], str)
    for v in range(11):
        sample = factory.get_molecule_data_by_idx(
            mid, include_skeleton_smiles=False, spectral_variant_idx=v,
        )
        assert set(sample['spectra']) == {'h_10k', 'c_80'}
        for key, width in [('h_10k', 10000), ('c_80', 80)]:
            arr = sample['spectra'][key]
            assert arr.shape == (1, width)
            assert np.array_equal(arr[0], specs[key][v]), (mid, v, key)
        assert sample['smiles'] == full['smiles']
    print('PASS:', mid, 'all 11 paired variants match exactly')

print('=== UNMODIFIED LEGACY FULL READ ===')
legacy = factory.get_molecule_data_by_idx(ids[0], include_skeleton_smiles=False)
assert legacy['spectra']['h_10k'].shape == (11, 10000)
assert legacy['spectra']['c_80'].shape == (11, 80)
print('PASS: legacy reads still contain all variants')

# Verify that NMRDataset.__getitem__ forwards the selected variant index.
class EchoInputGenerator:
    def forward(self, mol):
        return mol

print('=== NMRDataset SELECTOR INTEGRATION ===')
for mode in ['reference', 'paired_cyclic', 'paired_expanded', 'paired_random']:
    ds = NMRDataset.__new__(NMRDataset)
    ds.data_indices = np.array([int(ids[0])], dtype=np.int32)
    ds.spectral_variant_mode = mode
    ds.spectral_variant_count = 11
    ds.spectral_variant_seed = 42
    ds._spectral_epoch = multiprocessing.Value('i', 0)
    ds.data_manager = factory
    ds._data_manager_pid = __import__('os').getpid()
    ds._data_dir_for_worker = DATA_DIR
    ds.input_generator = EchoInputGenerator()
    variants_to_check = range(11) if mode == 'paired_expanded' else range(30)
    full = factory.get_molecule_data_by_idx(ids[0], include_skeleton_smiles=False)
    observed = set()
    for idx in variants_to_check:
        idx = idx if mode == 'paired_expanded' else 0
        selected = ds[idx]['spectra']
        assert selected['h_10k'].shape == (1, 10000)
        assert selected['c_80'].shape == (1, 80)
        matches = [i for i in range(11)
                   if np.array_equal(selected['h_10k'][0], full['spectra']['h_10k'][i])
                   and np.array_equal(selected['c_80'][0], full['spectra']['c_80'][i])]
        assert matches, ('no matching H1-C13 pair', mode)
        if mode == 'reference':
            assert 0 in matches
        if mode == 'paired_expanded':
            assert idx in matches
        observed.update(matches)
    print('PASS:', mode, 'matched stored paired variants', sorted(observed))

try:
    factory.get_molecule_data_by_idx(ids[0], spectral_variant_idx=11)
except IndexError:
    print('PASS: out-of-range variant rejected')
else:
    raise AssertionError('out-of-range variant was not rejected')

factory.close()
print('ALL SELECTIVE HDF5 TESTS PASS; no data modified')
