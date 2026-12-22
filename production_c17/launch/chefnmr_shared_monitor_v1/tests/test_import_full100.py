#!/usr/bin/env python3
import csv,json,subprocess,sys,tempfile
from pathlib import Path
src=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as t:
    repo=Path(t)/'repo';repo.mkdir()
    monitor=Path(t)/'monitor.json'
    subprocess.run([sys.executable,str(src/'monitor.py'),'init','--repo',str(repo),'--output',str(monitor)],capture_output=True,check=True)
    for i,epoch,step in [(1,723,741888),(2,1406,1422156)]:
        folder=repo/'logs/extended_augmented_disjoint_staged_v34_20261030'/f'segment_{i:02d}'
        folder.mkdir(parents=True)
        (folder/'result.json').write_text(json.dumps({'epoch':epoch,'global_step':step}))
        (folder/'last.ckpt').write_bytes(b'fixture')
    pilot=repo/'logs/stageA_full100_2228052.0/analysis_guidance2';pilot.mkdir(parents=True)
    with (pilot/'stageA_summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('dataset model condition atom_order n_molecules top1_exact oracle_top5 oracle_top10 valid_fraction first_tanimoto best_tanimoto'.split())
        for model in ('stage2_epoch723','stage2_epoch1406'):
            for mode in ('experimental','zero'):
                for order in ('shuffled','native'):
                    w.writerow(['stageA_val100',model,mode,order,100,.8,.9,1,.99,.84,1])
    cmd=[sys.executable,str(src/'import_existing_full100.py'),'--repo',str(repo),'--monitor-config',str(monitor)]
    run=subprocess.run(cmd,capture_output=True,text=True)
    assert run.returncode==0,run.stderr
    assert 'DRY_RUN_ONLY' in run.stdout
    assert not (Path(t)/'measurements.jsonl').exists()
    apply=subprocess.run(cmd+['--apply'],capture_output=True,text=True)
    assert apply.returncode==0,apply.stdout+apply.stderr
    ledger=monitor.parent/'measurements.jsonl'
    records=[json.loads(x) for x in ledger.read_text().splitlines()]
    assert len(records)==8
    assert {r['global_step'] for r in records}=={741888,1422156}
    assert all(r['inference_seed']==-1 and r['panel_id']=='stageA_disjoint_val100_pilot' for r in records)
    again=subprocess.run(cmd+['--apply'],capture_output=True,text=True)
    assert again.returncode==0,again.stdout+again.stderr
    assert len(ledger.read_text().splitlines())==8
    subprocess.run([sys.executable,str(src/'monitor.py'),'report','--config',str(monitor)],capture_output=True,check=True)
    r=json.loads((monitor.parent/'reports/convergence_report.json').read_text())
    assert r['campaigns']['augmented']['state']=='NO_EVALUATIONS'
print('SHARED_FULL100_IMPORT_TEST_PASS: dry-run, genuine synthetic refs, no duplicate, no false stop')
