#!/usr/bin/env python3
"""Summarise paired formula-constrained ChefNMR graph-reconstruction experiments.

Primary outcomes: first-generated exact-graph match, oracle@10 (NOT ranked
retrieval), valid full graph, and best Tanimoto. Bootstrap resamples molecules.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

COLS=('top1_exact','oracle_top5','oracle_top10','valid_fraction','first_tanimoto','best_tanimoto')
LABELS=('stage1_reference','stage1_augmented','stage2_epoch723','stage2_epoch1406')
SEED=20261103


def write_csv(path,rows):
    if not rows: return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def calculate(results, out):
    with open(results,newline='') as f: raw=list(csv.DictReader(f))
    if not raw: raise RuntimeError('No candidate rows')
    grouped=defaultdict(list)
    for r in raw:
        key=(r['dataset'],r['molecule_id'],r['model'],r['condition'],r['atom_order'])
        grouped[key].append(r)
    molecules=[]
    for (dataset,mid,model,cond,order),rows in sorted(grouped.items()):
        rows.sort(key=lambda x:int(x['candidate']))
        ks=[int(r['candidate']) for r in rows]
        if ks != list(range(1,len(ks)+1)):
            raise RuntimeError(f'Invalid candidate indices for {dataset}/{mid}/{model}/{cond}/{order}: {ks}')
        if len(rows)<10:
            raise RuntimeError('Oracle Top-10 requires at least 10 candidates per cell')
        exact=np.array([int(r['exact_graph_match']) for r in rows],dtype=int)
        tan=np.array([float(r['tanimoto']) for r in rows],dtype=float)
        valid=np.array([int(r['valid_full']) for r in rows],dtype=int)
        molecules.append(dict(dataset=dataset,molecule_id=mid,model=model,condition=cond,atom_order=order,
                              n_candidates=len(rows),top1_exact=int(exact[0]),oracle_top5=int(exact[:5].any()),
                              oracle_top10=int(exact[:10].any()),valid_fraction=float(valid.mean()),
                              first_tanimoto=float(tan[0]),best_tanimoto=float(tan.max())))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'stageA_per_molecule.csv',molecules)
    per=defaultdict(list)
    for m in molecules: per[(m['dataset'],m['model'],m['condition'],m['atom_order'])].append(m)
    summary=[]
    for (dataset,model,cond,order),items in sorted(per.items()):
        d=dict(dataset=dataset,model=model,condition=cond,atom_order=order,n_molecules=len(items))
        d.update({k:float(np.mean([float(r[k]) for r in items])) for k in COLS})
        summary.append(d)
    write_csv(out/'stageA_summary.csv',summary)
    index={(r['dataset'],r['molecule_id'],r['model'],r['condition'],r['atom_order']):r for r in molecules}
    comparisons=[]
    rng=np.random.default_rng(SEED)
    def effect(kind,left,right,cond,order):
        if kind=='models':
            ids=sorted(set((r['dataset'],r['molecule_id']) for r in molecules
                           if r['model']==left and r['condition']==cond and r['atom_order']==order))
        else:
            ids=sorted(set((r['dataset'],r['molecule_id']) for r in molecules
                           if r['model']==cond and r['condition']==left and r['atom_order']==order))
        d=[]
        for ds,mid in ids:
            if kind=='models':
                lk=(ds,mid,left,cond,order); rk=(ds,mid,right,cond,order)
            else:
                lk=(ds,mid,cond,left,order);rk=(ds,mid,cond,right,order)
            if lk in index and rk in index:d.append((index[lk],index[rk]))
        if not d:return
        for metric in COLS:
            delta=np.asarray([float(l[metric])-float(r[metric]) for l,r in d],dtype=float)
            boots=delta[rng.integers(0,len(delta),size=(2000,len(delta)))].mean(axis=1)
            comparisons.append(dict(type=kind,comparison=f'{left}_minus_{right}',condition_or_model=cond,
                                    atom_order=order,metric=metric,n_molecules=len(d),
                                    mean_delta=float(delta.mean()),ci95_low=float(np.quantile(boots,.025)),
                                    ci95_high=float(np.quantile(boots,.975))))
    for cond in ('experimental','zero'):
        for order in ('shuffled','native'):
            for left,right in [('stage1_augmented','stage1_reference'),
                               ('stage2_epoch723','stage1_augmented'),
                               ('stage2_epoch1406','stage1_augmented'),
                               ('stage2_epoch1406','stage2_epoch723')]:
                effect('models',left,right,cond,order)
    for order in ('shuffled','native'):
        for model in LABELS:
            effect('conditions','experimental','zero',model,order)
    write_csv(out/'stageA_paired_effects.csv',comparisons)
    (out/'stageA_report.json').write_text(json.dumps(dict(rows=len(raw),groups=len(molecules),
            summary=summary,comparisons=comparisons,limitations=[
            'Chemical formula and number of atoms are known to all models.',
            'Top-10 is oracle candidate inclusion, not independently ranked performance.',
            'v3.4 validation was used in checkpoint selection; not independent held-out test.',
            'Changing training population plus training duration confounds epoch-10 vs extended effects.',
            'Native atom order may encode some structural information; shuffled is primary.'
            ]),indent=2)+'\n')
    print('STAGE_A_COMPARISON_PASS',f'candidate_rows={len(raw)} groups={len(molecules)} comparisons={len(comparisons)}')
    for s in summary:
        print(f"{s['model']:>20} {s['condition']:>12} {s['atom_order']:>8} n={s['n_molecules']:>3} first={s['top1_exact']:.1%} oracle10={s['oracle_top10']:.1%} valid={s['valid_fraction']:.1%}")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    calculate(a.candidates,a.output)
