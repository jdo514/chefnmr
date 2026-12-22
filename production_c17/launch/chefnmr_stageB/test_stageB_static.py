#!/usr/bin/env python3
"""Offline/CPU checks for Stage B comparator and launcher file conventions."""
import csv, tempfile, pathlib, subprocess, sys
from compare_stageB import calculate
root=pathlib.Path(__file__).resolve().parent
shell=root/'run_stageB_exp20.sh'
res=subprocess.run(['bash','-n',str(shell)],capture_output=True,text=True)
assert res.returncode==0,res.stderr
subs=(root/'stageB_exp20.sub.in').read_text()
assert '__REPO_ROOT__' in subs and 'request_gpus = 1' in subs
s=shell.read_text()
for token in ('--limit 20','--candidates 10','--steps 50','--guidance "$G"','stage2_epoch723','stage2_epoch1406','STAGE_B_EXP20_PASS'):
    assert token in s, token
with tempfile.TemporaryDirectory() as d:
    d=pathlib.Path(d)
    raw=d/'candidates.csv'
    fieldnames=['dataset','molecule_id','model','condition','atom_order','candidate','exact_graph_match','valid_full','tanimoto']
    with raw.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader()
        for mid in range(20):
            for model in ('stage2_epoch723','stage2_epoch1406'):
                for cond in ('experimental','zero'):
                    for order in ('native','shuffled'):
                        for candidate in range(1,11):
                            hit= int(model=='stage2_epoch1406' and cond=='experimental' and candidate==1)
                            w.writerow(dict(dataset='bmrb100',molecule_id=f'MOL{mid:02d}',model=model,condition=cond,atom_order=order,
                              candidate=candidate,exact_graph_match=hit,valid_full=1,tanimoto=float(hit)))
    report=calculate(raw,d/'analysis')
    assert report['n_candidate_rows']==1600
    rows=list(csv.DictReader((d/'analysis/stageB_summary.csv').open()))
    assert len(rows)==8
    val=[r for r in rows if r['model']=='stage2_epoch1406' and r['condition']=='experimental' and r['atom_order']=='shuffled'][0]
    assert float(val['top1_exact'])==1.0 and float(val['oracle_top10'])==1.0
print('STAGE_B_STATIC_TEST_PASS')
