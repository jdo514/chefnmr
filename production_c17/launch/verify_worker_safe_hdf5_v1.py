#!/usr/bin/env python3
"""CPU-only test: parallel and serial ChefNMR validation conditions match exactly.

Run from ~/spec2mol-chefnmr. Requires torch, h5py, numpy, Lightning and OmegaConf.
Does not modify data, checkpoints or training configurations.
"""
import os
import sys
from pathlib import Path

ROOT=Path.cwd()
CHEFNMR=ROOT/'chefnmr'
os.environ.setdefault('CHEFNMR_DIR',str(CHEFNMR))
sys.path.insert(0,str(CHEFNMR))

import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from src.data.datamodule import NMRDataModule

class ConditionProbe(Dataset):
    def __init__(self,source,count):
        self.source=source
        self.count=count
    def __len__(self):
        return self.count
    def __getitem__(self,i):
        (inputs,smiles),_ = self.source[i]
        return {
            'worker_pid':os.getpid(),
            'smiles':smiles,
            'condition':inputs['condition'],
            'atom_mask':inputs['atom_mask'],
            'atom_one_hot':inputs['atom_one_hot'],
        }

def flatten(iterator):
    return [
        {
          'smiles':batch['smiles'][j],
          'condition':batch['condition'][j].numpy().copy(),
          'atom_mask':batch['atom_mask'][j].numpy().copy(),
          'atom_one_hot':batch['atom_one_hot'][j].numpy().copy(),
          'pid':int(batch['worker_pid'][j]),
        }
        for batch in iterator for j in range(len(batch['smiles']))
    ]

cfg_path=ROOT/'logs/full_augmented_2222972.0/.hydra/config.yaml'
if not cfg_path.exists():
    raise FileNotFoundError(f'Frozen Hydra config missing: {cfg_path}')
cfg=OmegaConf.load(cfg_path)
module=NMRDataModule(cfg.dataset_args)
module.prepare_data()
module.setup('fit')
source=module._val_set
assert source.spectral_variant_mode=='reference',source.spectral_variant_mode
assert source.data_manager is None, 'HDF5 handle opened in dataset parent process'
assert module.mol_factory is None, 'HDF5 handle opened in DataModule parent process'
n=min(8,len(source))
probe=ConditionProbe(source,n)

# IMPORTANT: start worker processes BEFORE reading anything in the parent.
parallel_loader=DataLoader(probe,batch_size=2,num_workers=2,shuffle=False,
                           persistent_workers=False)
parallel=flatten(parallel_loader)
assert source.data_manager is None, 'Parent acquired HDF5 handle while workers ran'
assert len({r['pid'] for r in parallel})>=2, 'Expected two worker processes'

serial_loader=DataLoader(probe,batch_size=2,num_workers=0,shuffle=False)
serial=flatten(serial_loader)
assert len(serial)==len(parallel)==n
for j,(a,b) in enumerate(zip(parallel,serial)):
    assert a['smiles']==b['smiles'],f'SMILES mismatch at row {j}'
    for key in ('condition','atom_mask','atom_one_hot'):
        assert np.array_equal(a[key],b[key]),f'{key} mismatch at row {j}'
    assert a['condition'].shape==(10080,),a['condition'].shape

print(f'CPU TEST PASS: {n} molecules, two worker PIDs, exact serial/parallel condition agreement')
print('Worker PIDs:', sorted({r['pid'] for r in parallel}))
print('Validation used fixed reference spectral pairs; HDF5 dataset read-only')
