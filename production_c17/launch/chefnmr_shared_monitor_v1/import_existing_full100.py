#!/usr/bin/env python3
"""Import completed Stage A full100, without rerunning inference or touching training.

Only the two extended AUGMENTED model checkpoints from segments 01/02 are
imported; the old 11-epoch reference checkpoint belongs to a different
training population and must not be mislabeled as new reference campaign.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--monitor-config',type=Path,required=True)
    ap.add_argument('--stagea-dir',default='logs/stageA_full100_2228052.0')
    ap.add_argument('--apply',action='store_true',help='Actually append records; otherwise print dry-run')
    a=ap.parse_args()
    repo=a.repo.resolve(strict=True)
    monitor=(Path(__file__).resolve().parent/'monitor.py')
    cfg=a.monitor_config.resolve(strict=True)
    root=(repo/a.stagea_dir).resolve(strict=True)
    csv_path=root/'analysis_guidance2'/'stageA_summary.csv'
    if not csv_path.is_file():raise RuntimeError(f'Missing completed Stage A full100: {csv_path}')
    with csv_path.open(newline='') as f:rows=list(csv.DictReader(f))
    labels={r['model'] for r in rows}
    print('STAGE_A_AVAILABLE_MODEL_LABELS',','.join(sorted(labels)))
    prepared=[]
    for num in (1,2):
        folder=repo/'logs/extended_augmented_disjoint_staged_v34_20261030'/f'segment_{num:02d}'
        res=json.loads((folder/'result.json').read_text())
        epoch=int(res['epoch']);global_step=int(res['global_step'])
        checkpoint=folder/'last.ckpt'
        if not checkpoint.is_file():raise RuntimeError(f'Checkpoint missing {checkpoint}')
        label=f'stage2_epoch{epoch}'
        matches=[r for r in rows if r['model']==label]
        if not matches:raise RuntimeError(f'Expected CSV model {label} not found. Actual={sorted(labels)}; do not guess')
        if any(int(r['n_molecules'])!=100 for r in matches):raise RuntimeError('Expected 100-molecule full evaluation')
        cmd=[sys.executable,str(monitor),'ingest','--config',str(cfg),
             '--campaign','augmented','--checkpoint',str(checkpoint),
             '--global-step',str(global_step),'--epoch',str(epoch),
             '--panel','stageA_disjoint_val100_pilot',
             '--guidance','2','--n-candidates','10','--diffusion-steps','50',
             '--seed','-1',  # NOT provided explicitly by historical full100 run.
             '--n-molecules-override','100',
             '--model-label',label,str(csv_path)]
        prepared.append(cmd)
        print(f'IMPORT_READY segment={num} epoch={epoch} step={global_step} rows={len(matches)} ckpt={checkpoint}')
    if not a.apply:
        print('DRY_RUN_ONLY: add --apply to import. No modifications made.')
        return
    for cmd in prepared:
        p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        print(p.stdout)
        if p.returncode:raise RuntimeError(f'Import command exited {p.returncode}')
    print('HISTORICAL_FULL100_IMPORT_PASS: synthetic-only, seed unknown, pilot panel; cannot trigger stopping')

if __name__=='__main__':
    main()
