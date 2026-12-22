#!/usr/bin/env python3
"""Conservative reversible patch: per-worker lazy HDF5 handles for ChefNMR NMRDataset.

Run from spec2mol-chefnmr repository root. Does not touch molecules.h5.
Usage: --dry-run | --apply | --revert
"""
import argparse
import shutil
from pathlib import Path

PATH = Path('chefnmr/src/data/datamodule.py')
SUFFIX = '.before_worker_safe_hdf5_v1.bak'


def change_once(s, old, new, label):
    n=s.count(old)
    if n!=1:
        raise RuntimeError(f'{label}: expected exactly one match, found {n}. No edits applied.')
    return s.replace(old,new,1)


def patched(original):
    s=original
    s=change_once(s, 'import pathlib\n', 'import os\nimport pathlib\n', 'os import')
    s=change_once(s,
        "        self.data_manager = MoleculeFactory(datadir=datadir, mode='r')",
        """        # The dataset is constructed in the parent process. Do not open HDF5
        # until __getitem__ runs inside the actual DataLoader worker.
        self._data_dir_for_worker = pathlib.Path(datadir)
        self.data_manager = None
        self._data_manager_pid = None""",
        'NMRDataset lazy handle initialization')
    s=change_once(s,
        "        mol_dict = self.data_manager.get_molecule_data_by_idx(",
        """        # Every worker gets its own HDF5 handle; never reuse a handle after fork.
        current_pid = os.getpid()
        if self.data_manager is None or self._data_manager_pid != current_pid:
            self.data_manager = MoleculeFactory(
                datadir=self._data_dir_for_worker, mode='r'
            )
            self._data_manager_pid = current_pid

        mol_dict = self.data_manager.get_molecule_data_by_idx(""",
        'NMRDataset __getitem__ lazy open')
    if s.count('self.mol_factory') != 2:
        raise RuntimeError('DataModule has additional self.mol_factory users; inspect before patching.')
    s=change_once(s,
        "        self.mol_factory = MoleculeFactory(datadir=self.datadir, mode='r')",
        """        # Only open a file temporarily inside prepare_data; this avoids
        # passing an open parent HDF5 handle to forked DataLoader workers.
        self.mol_factory = None""",
        'DataModule parent handle')
    s=change_once(s,
        "        split_dict = self.mol_factory.get_split(",
        """        with MoleculeFactory(datadir=self.datadir, mode='r') as factory:
            split_dict = factory.get_split(""",
        'DataModule split loader context manager')
    # Sanity: original three logical loader calls (train/val/test) get
    # persistent workers when num_workers > 0. Reuse workers across epochs.
    needle='            num_workers=self.datacfg.num_workers,\n'
    count=s.count(needle)
    if count!=3:
        raise RuntimeError(f'DataLoader worker configuration: expected 3 occurrences, got {count}.')
    s=s.replace(needle,
      needle+'            persistent_workers=(int(self.datacfg.num_workers) > 0),\n')
    compile(s,str(PATH),'exec')
    return s


def main():
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    for option in ('dry-run','apply','revert'):
        g.add_argument('--'+option,action='store_true')
    args=ap.parse_args()
    if not PATH.exists():
        raise FileNotFoundError(PATH)
    backup=Path(str(PATH)+SUFFIX)
    if args.revert:
        if not backup.exists():
            raise FileNotFoundError(f'Cannot revert: {backup} missing')
        shutil.copy2(backup,PATH)
        print('REVERT PASS:', PATH)
        return
    original=PATH.read_text()
    changed=patched(original)
    if args.dry_run:
        print('DRY RUN PASS:',PATH)
        print('Changes: lazy per-process HDF5 opening, no parent handle, persistent workers')
        print('No files changed')
        return
    if backup.exists():
        raise FileExistsError(f'Backup already exists: {backup}')
    shutil.copy2(PATH,backup)
    try:
        PATH.write_text(changed)
    except BaseException:
        shutil.copy2(backup,PATH)
        raise
    print('PATCH PASS:',PATH)
    print('Backup:',backup)
    print('molecules.h5 untouched')

if __name__=='__main__':
    main()
