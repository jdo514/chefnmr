#!/usr/bin/env python3
"""Conservative, reversible text patch for ChefNMR paired spectral-row HDF5 reads.

Usage:
    python apply_selective_hdf5_v1.py --dry-run
    python apply_selective_hdf5_v1.py --apply
    python apply_selective_hdf5_v1.py --revert

Run from ~/spec2mol-chefnmr. It patches code only, never changes molecules.h5.
"""
import argparse
from pathlib import Path
import shutil

ROOT = Path.cwd()
PATHS = {
    'storage': ROOT / 'chefnmr/src/data/factory/storage.py',
    'factory': ROOT / 'chefnmr/src/data/factory/factory.py',
    'datamodule': ROOT / 'chefnmr/src/data/datamodule.py',
}
SUFFIX = '.before_selective_hdf5_v1.bak'


def replace_once(data, old, new, label):
    n = data.count(old)
    if n != 1:
        raise RuntimeError(f'{label}: expected one match but found {n}; no files were changed')
    return data.replace(old, new, 1)


def prepare_storage(s):
    old = '''    def load_molecule_data(self, mol_idx: str, include_skeleton_smiles: bool = True,
                          include_spectra: bool = True, include_atom_features: bool = True) -> Dict[str, Any]:'''
    new = '''    def load_molecule_data(self, mol_idx: str, include_skeleton_smiles: bool = True,
                          include_spectra: bool = True, include_atom_features: bool = True,
                          spectral_variant_idx: Optional[int] = None) -> Dict[str, Any]:'''
    s = replace_once(s, old, new, 'storage signature')
    old = '''        if include_spectra and 'spectra' in mol_group:
            result['spectra'] = {}
            spectra_group = mol_group['spectra']
            for key in ['h_10k', 'h_28k', 'h_100', 'h_solvent', 'c_80', 'c_10k', 'c_solvent']:
                if key in spectra_group:
                    if key.endswith('solvent'):
                        result['spectra'][key] = [self._read_str(s) for s in spectra_group[key][()]]
                    else:
                        result['spectra'][key] = spectra_group[key][()]'''
    new = '''        if include_spectra and 'spectra' in mol_group:
            result['spectra'] = {}
            spectra_group = mol_group['spectra']
            if spectral_variant_idx is None:
                # Backward-compatible path: preserve existing complete reads.
                for key in ['h_10k', 'h_28k', 'h_100', 'h_solvent', 'c_80', 'c_10k', 'c_solvent']:
                    if key in spectra_group:
                        if key.endswith('solvent'):
                            result['spectra'][key] = [self._read_str(s) for s in spectra_group[key][()]]
                        else:
                            result['spectra'][key] = spectra_group[key][()]
            else:
                # Select exactly one paired H1/C13 variant before decompression.
                # Keep the leading singleton dimension expected by NMRInputGenerator.
                variant = int(spectral_variant_idx)
                if variant != spectral_variant_idx or variant < 0:
                    raise ValueError(f"Invalid spectral_variant_idx: {spectral_variant_idx}")
                for key, width in (('h_10k', 10000), ('c_80', 80)):
                    if key not in spectra_group:
                        raise KeyError(f"{mol_idx}: missing required {key}")
                    dataset = spectra_group[key]
                    if dataset.ndim != 2 or dataset.shape[1] != width:
                        raise ValueError(
                            f"{mol_idx}/{key}: unexpected HDF5 shape {dataset.shape}"
                        )
                    if variant >= dataset.shape[0]:
                        raise IndexError(
                            f"{mol_idx}/{key}: variant {variant} outside {dataset.shape}"
                        )
                    result['spectra'][key] = dataset[variant:variant + 1, :]'''
    return replace_once(s, old, new, 'storage spectral reading')


def prepare_factory(s):
    old = '''    def get_molecule_data_by_idx(self, mol_idx: Union[int, str], include_skeleton_smiles: bool = True,
                          include_spectra: bool = True, include_atom_features: bool = True) -> Dict[str, Any]:
        """Get molecule data by index."""'''
    new = '''    def get_molecule_data_by_idx(self, mol_idx: Union[int, str], include_skeleton_smiles: bool = True,
                          include_spectra: bool = True, include_atom_features: bool = True,
                          spectral_variant_idx: Optional[int] = None) -> Dict[str, Any]:
        """Get molecule data by index."""'''
    s = replace_once(s, old, new, 'factory signature')
    old = '''        mol_data = self.storage.load_molecule_data(mol_idx, include_skeleton_smiles,
                                                   include_spectra, include_atom_features)'''
    new = '''        mol_data = self.storage.load_molecule_data(
            mol_idx, include_skeleton_smiles, include_spectra, include_atom_features,
            spectral_variant_idx=spectral_variant_idx,
        )'''
    return replace_once(s, old, new, 'factory loader forwarding')


def prepare_datamodule(s):
    old = '''        mol_dict = self.data_manager.get_molecule_data_by_idx(
            mol_idx=self.data_indices[position],
            include_skeleton_smiles=False,
            include_spectra=True,
            include_atom_features=True,
        )
        
        if variant is not None:
            mol_dict = select_paired_spectra(
                mol_dict, variant, self.spectral_variant_count
            )
        return self.input_generator.forward(mol_dict)'''
    new = '''        mol_dict = self.data_manager.get_molecule_data_by_idx(
            mol_idx=self.data_indices[position],
            include_skeleton_smiles=False,
            include_spectra=True,
            include_atom_features=True,
            spectral_variant_idx=variant,  # None keeps legacy full-read behavior.
        )
        return self.input_generator.forward(mol_dict)'''
    return replace_once(s, old, new, 'NMRDataset __getitem__')


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--dry-run', action='store_true')
    group.add_argument('--apply', action='store_true')
    group.add_argument('--revert', action='store_true')
    args = parser.parse_args()

    for path in PATHS.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    if args.revert:
        for path in PATHS.values():
            if not Path(str(path) + SUFFIX).is_file():
                raise FileNotFoundError(f'Missing backup for {path}')
        for path in PATHS.values():
            shutil.copy2(str(path) + SUFFIX, path)
            print('Restored:', path)
        print('REVERT PASS; no HDF5 data modified')
        return

    current = {name: path.read_text() for name, path in PATHS.items()}
    patched = {
        'storage': prepare_storage(current['storage']),
        'factory': prepare_factory(current['factory']),
        'datamodule': prepare_datamodule(current['datamodule']),
    }
    for name, code in patched.items():
        compile(code, str(PATHS[name]), 'exec')

    if args.dry_run:
        for name, path in PATHS.items():
            print('READY:', path.relative_to(ROOT))
        print('DRY RUN PASS; no files modified')
        return

    # Do not clobber a prior backup. All checks happen before any edits.
    for path in PATHS.values():
        backup = Path(str(path) + SUFFIX)
        if backup.exists():
            raise FileExistsError(f'Backup already exists: {backup}')

    for name, path in PATHS.items():
        shutil.copy2(path, str(path) + SUFFIX)
    try:
        for name, path in PATHS.items():
            path.write_text(patched[name])
    except BaseException:
        for path in PATHS.values():
            shutil.copy2(str(path) + SUFFIX, path)
        raise

    for name, path in PATHS.items():
        print('PATCHED:', path.relative_to(ROOT))
    print('PATCH PASS; molecules.h5 untouched; backups retained')


if __name__ == '__main__':
    main()
