#!/usr/bin/env python3
import json,os,subprocess,sys,tempfile
from pathlib import Path
SRC=Path(__file__).resolve().parents[1]
APP=SRC/'stageA_adapter.py'; MON=SRC/'monitor.py'
with tempfile.TemporaryDirectory() as td:
    temp=Path(td); repo=temp/'repo';repo.mkdir()
    cfg=temp/'monitor.json'
    subprocess.run([sys.executable,str(MON),'init','--repo',str(repo),'--output',str(cfg)],check=True,capture_output=True)
    # user-configured Stage A commands fixture: a CSV writer in one executable
    writer=temp/'writer.py'
    writer.write_text('''import csv,sys
from pathlib import Path
out=Path(sys.argv[1]);out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
 w=csv.writer(f); w.writerow('dataset model condition atom_order n_molecules top1_exact oracle_top5 oracle_top10 valid_fraction first_tanimoto best_tanimoto'.split()); w.writerow(['stageA',sys.argv[2],'experimental','shuffled',500,.8,.9,.98,1,.82,.99])
''')
    adapter_cfg=temp/'adapter.json'
    adapter_cfg.write_text(json.dumps({'schema_version':1,'steps':[{'label':'write fixture','argv':[sys.executable,str(writer),'{outdir}/summary.csv','{model_label}']}],
       'summary_files':['{outdir}/summary.csv']}))
    ckpt=temp/'ckpt.ckpt';ckpt.write_bytes(b'checkpoint')
    out=temp/'run';out.mkdir()
    j={'adapter_config':str(adapter_cfg),'outdir':str(out),'repo_root':str(repo),'checkpoint':str(ckpt),
       'model_label':'reference_model','panel_id':'shared_synthetic_reference_v1','panel_sha256':'abc',
       'campaign':'reference','guidance':2.,'random_seed':20261104,'n_candidates':10,
       'n_inference_steps':50,'epoch':800,'global_step':820000,'monitor_config':str(cfg),
       'records_path':str(temp/'records.jsonl')}
    job=out/'job.json';job.write_text(json.dumps(j))
    result=subprocess.run([sys.executable,str(APP),str(job)],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'SHARED_STAGE_A_ADAPTER_PASS' in result.stdout
    data=[json.loads(line) for line in (temp/'records.jsonl').read_text().splitlines()]
    assert len(data)==1 and data[0]['campaign']=='reference' and data[0]['metrics']['top1_exact']==.8
    assert json.loads((out/'adapter_progress.json').read_text())['status']=='pass'
print('SHARED_ADAPTER_TEST_PASS: evaluated configured argv, captured output, imported CSV, no training interaction')
