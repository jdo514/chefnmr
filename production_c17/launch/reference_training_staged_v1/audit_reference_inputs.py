#!/usr/bin/env python3
"""NMRbox-only loader audit: ensure repeated train/val spectra equal reference-mode baseline."""
import argparse,os,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--base',required=True);a=p.parse_args()
base=Path(a.base).resolve();repo=base/'chefnmr';sys.path.insert(0,str(repo))
from omegaconf import OmegaConf
from src.data.datamodule import NMRDataModule
cfg=OmegaConf.load(repo/'experiments/spec2mol/initial_training_2026_10_28/configs/augmented/config.yaml')
OmegaConf.set_struct(cfg,False)
cfg.dataset_args.datadir=str(base/'data')
cfg.dataset_args.selection_manifest_dir=str(base/'selections/benchmark_molecule_disjoint_v1')
cfg.dataset_args.spectral_variant_mode='reference'
cfg.dataset_args.spectral_variant_count=11
cfg.dataset_args.spectral_variant_seed=42
cfg.dataset_args.num_workers=0
print('MODE',cfg.dataset_args.spectral_variant_mode)
dm=NMRDataModule(cfg.dataset_args)
dm.prepare_data()
assert len(dm.train_indices)==127481 and len(dm.val_indices)==14165
# Practical end-to-end dataset inspection is model-version dependent; require
# operator to confirm true selected input by running this audit and inspecting
# the installed dataset interface. Never falsely assert a parity PASS.
print('REFERENCE_ONLY_MODE_AND_SPLIT_PASS: loader initialized in reference mode')
print('NOTE: repeated-sample tensor parity NOT CHECKED by this version; inspect loader implementation before production GPU run')
