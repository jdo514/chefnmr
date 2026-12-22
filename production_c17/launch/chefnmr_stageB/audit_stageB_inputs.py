#!/usr/bin/env python3
"""Read-only BMRB100 Stage B input audit. Does not run GPU inference."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',type=Path,required=True)
    args=ap.parse_args()
    base=args.base.expanduser().resolve()
    root=base/'data/external_evaluation/bmrb100_chefnmr_pilot_v1'
    if not root.is_dir():
        raise FileNotFoundError(f'{root}\nRe-transfer frozen experimental BMRB100 dataset from laptop (README).')
    for f in ['checksums.sha256','manifest.csv','spectra/h1_10000.npy','spectra/c13_80.npy','spectra/condition_10080.npy']:
        if not (root/f).is_file(): raise FileNotFoundError(root/f)
    sys.path.insert(0,str(base/'launch/chefnmr_stageA'))
    import run_structure_identification_stageA as evaluator
    loaded=evaluator.load_datasets([('bmrb100',root)])
    if len(loaded)!=20: raise RuntimeError(f'Expected frozen 20-molecule BMRB100 pilot, found {len(loaded)}')
    with (root/'manifest.csv').open(newline='') as f: records=list(csv.DictReader(f))
    if len({x['dataset_id'] for x in records})!=20: raise RuntimeError('Duplicate IDs')
    meta=root/'conversion_config.json'
    if meta.is_file():
        md=json.loads(meta.read_text())
        schema=md.get('schema','')
        if schema != 'bmrb100_chefnmr_experimental_pilot_v1':
            raise RuntimeError(f'Unexpected dataset schema {schema!r}')
        if md.get('no_experimental_augmentation') is not True:
            raise RuntimeError('Experimental spectra may have been augmented unexpectedly')
        if md.get('no_jdx_used') is not True:
            raise RuntimeError('Unverified spectral source: simulated JDX may have been used')
    else: raise FileNotFoundError(meta)
    h=np.load(root/'spectra/h1_10000.npy',allow_pickle=False)
    c=np.load(root/'spectra/c13_80.npy',allow_pickle=False)
    print('STAGE_B_INPUT_AUDIT_PASS')
    print(f'Experimental panel: {len(loaded)} molecules')
    print(f'1H: {h.shape}, intensity range [{h.min():.3f}, {h.max():.3f}]')
    print(f'13C: {c.shape}, occupied bins range [{(c>0).sum(axis=1).min()}, {(c>0).sum(axis=1).max()}]')
    flagged=[]
    report=root/'validation/conversion_audit.csv'
    if report.is_file():
        with report.open(newline='') as f:
            flagged=[r for r in csv.DictReader(f) if r.get('h1_signal_gt10ppm_review_flag')=='1']
    print('1H >10ppm flagged molecules:', [r.get('dataset_id') for r in flagged])
    print('NOTE: BMRB100 previously informed augmentation calibration: experimental pilot, not untouched independent test.')
    print('NOTE: The pre-existing split-exclusion audit must be retained in the thesis; this script validates input integrity, not train/test leakage.')

if __name__=='__main__': main()
