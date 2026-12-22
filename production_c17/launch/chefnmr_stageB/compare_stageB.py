#!/usr/bin/env python3
"""Stage B BMRB100 paired inference evaluation; sample unit is molecule.

Reports first-generated candidate accuracy, oracle Top-5/10, complete graph
validity, first/best Tanimoto; bootstrap CI for within-molecule contrasts.
"""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

METRICS=('top1_exact','oracle_top5','oracle_top10','valid_fraction','first_tanimoto','best_tanimoto')
SEED=20261104

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def calculate(path,out,expected_candidates=10):
    with path.open(newline='') as f: raw=list(csv.DictReader(f))
    if not raw:raise RuntimeError('Empty candidates CSV')
    by_key=defaultdict(list)
    for x in raw:
        k=(x['dataset'],x['molecule_id'],x['model'],x['condition'],x['atom_order'])
        by_key[k].append(x)
    molecule=[]
    for (dataset,mid,model,condition,order),rows in sorted(by_key.items()):
        rows.sort(key=lambda x:int(x['candidate']))
        if [int(x['candidate']) for x in rows]!=list(range(1,expected_candidates+1)):
            raise RuntimeError(f'Incomplete candidates: {dataset}/{mid}/{model}/{condition}/{order}')
        y=np.array([int(x['exact_graph_match']) for x in rows])
        v=np.array([int(x['valid_full']) for x in rows])
        t=np.array([float(x['tanimoto']) for x in rows])
        molecule.append(dict(dataset=dataset,molecule_id=mid,model=model,condition=condition,atom_order=order,
            n_candidates=len(rows),top1_exact=int(y[0]),oracle_top5=int(y[:5].any()),
            oracle_top10=int(y[:10].any()),valid_fraction=float(v.mean()),
            first_tanimoto=float(t[0]),best_tanimoto=float(t.max())))
    unique_molecules={r['molecule_id'] for r in molecule}
    if len(unique_molecules)!=20:raise RuntimeError(f'Expected 20 experimental molecules, found {len(unique_molecules)}')
    models=sorted({r['model'] for r in molecule})
    conditions=sorted({r['condition'] for r in molecule})
    orders=sorted({r['atom_order'] for r in molecule})
    expected_cells=len(unique_molecules)*len(models)*len(conditions)*len(orders)
    if len(molecule)!=expected_cells:raise RuntimeError('Missing model/condition/order combinations')
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'stageB_per_molecule.csv',molecule)
    groups=defaultdict(list)
    for x in molecule:groups[(x['dataset'],x['model'],x['condition'],x['atom_order'])].append(x)
    summary=[]
    for (dataset,model,condition,order),vs in sorted(groups.items()):
        r=dict(dataset=dataset,model=model,condition=condition,atom_order=order,n_molecules=len(vs))
        r.update({k:float(np.mean([x[k] for x in vs])) for k in METRICS})
        summary.append(r)
    write_csv(out/'stageB_summary.csv',summary)
    by_id={(r['dataset'],r['molecule_id'],r['model'],r['condition'],r['atom_order']):r for r in molecule}
    rng=np.random.default_rng(SEED)
    comparisons=[]
    def delta(left,right,label,comparison,order):
        ids=sorted(unique_molecules)
        for metric in METRICS:
            dif=np.array([float(by_id[left(mid,order)][metric])-float(by_id[right(mid,order)][metric]) for mid in ids])
            boot=dif[rng.integers(0,len(dif),(3000,len(dif)))].mean(axis=1)
            comparisons.append(dict(comparison_type=label,comparison=comparison,atom_order=order,metric=metric,
                                    n_molecules=len(ids),mean_delta=float(dif.mean()),
                                    ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975))))
    dataset=next(iter({r['dataset'] for r in molecule}))
    if not {'experimental','zero'}.issubset(conditions):raise RuntimeError('Full/zero condition contrast required')
    for m in models:
        for order in orders:
            delta(lambda mid,ord:(dataset,mid,m,'experimental',ord),
                  lambda mid,ord:(dataset,mid,m,'zero',ord),
                  'conditioning',f'{m}:experimental_minus_zero',order)
    if 'stage2_epoch1406' in models and 'stage2_epoch723' in models:
        for condition in conditions:
            for order in orders:
                delta(lambda mid,ord:(dataset,mid,'stage2_epoch1406',condition,ord),
                      lambda mid,ord:(dataset,mid,'stage2_epoch723',condition,ord),
                      'training_progress',f'epoch1406_minus_epoch723:{condition}',order)
    write_csv(out/'stageB_paired_effects.csv',comparisons)
    report=dict(dataset='BMRB100 experimental 20-molecule pilot',n_molecules=20,n_candidate_rows=len(raw),
      models=models,conditions=conditions,atom_orders=orders,summary=summary,paired_effects=comparisons,
      notes=[
          'Experimental 1H/13C, as measured and converted; no simulated replacement.',
          'BMRB100 contributed to earlier augmentation calibration; this is NOT an untouched independent test.',
          'All checkpoints were trained excluding exact benchmark molecular identities; check stored split audit.',
          'Known atom types and counts; connectivity reconstruction, stereochemistry ignored.',
          'Oracle Top-K is not a learned ranking; first-candidate is the first stochastic sample.',
          'Native atom ordering may carry information: shuffled is the preferred sensitivity control.',
          'The 20 molecules form a small fixed pilot; do not tune model or guidance to them.'
      ])
    (out/'stageB_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'STAGE_B_COMPARISON_PASS candidate_rows={len(raw)} groups={len(molecule)} comparisons={len(comparisons)}')
    for x in summary:
        print(f"{x['model']:>18} {x['condition']:>12} {x['atom_order']:>8} n={x['n_molecules']:>3} first={x['top1_exact']:.1%} oracle10={x['oracle_top10']:.1%} valid={x['valid_fraction']:.1%}")
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--candidates',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    calculate(a.candidates,a.output)
