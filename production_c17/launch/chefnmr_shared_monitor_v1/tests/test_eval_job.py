#!/usr/bin/env python3
"""Exercise submit-file generator without submitting any HTCondor job."""
import json, subprocess, sys, tempfile
from pathlib import Path
P=Path(__file__).resolve().parents[1]
MON=P/'monitor.py';ADAPTER=P/'stageA_adapter.py'
with tempfile.TemporaryDirectory() as d:
    t=Path(d);repo=t/'repo';repo.mkdir();ckpt=t/'safe.ckpt';ckpt.write_bytes(b'fixture')
    cfg=t/'monitor.json';adapter_config=t/'steps.json'
    adapter_config.write_text(json.dumps({'schema_version':1,'steps':[{'argv':['/bin/true']}],'summary_files':['{outdir}/output.csv']}))
    subprocess.run([sys.executable,str(MON),'init','--repo',str(repo),'--output',str(cfg)],check=True,capture_output=True)
    command=[sys.executable,str(MON),'make-eval-job','--repo',str(repo),'--adapter',str(ADAPTER),
      '--adapter-config',str(adapter_config),'--monitor-config',str(cfg),
      '--checkpoint',str(ckpt),'--outdir',str(t/'gpu_eval'),
      '--campaign','reference','--model-label','ref_current',
      '--global-step','820000','--epoch','800','--panel','shared_synthetic_reference_v1',
      '--panel-sha256','panelhash','--seed','123','--guidance','2',
      '--min-checkpoint-mb','0']
    p=subprocess.run(command,capture_output=True,text=True)
    assert p.returncode==0,p.stdout+p.stderr
    j=json.loads((t/'gpu_eval/job.json').read_text())
    assert j['adapter_config']==str(adapter_config) and j['global_step']==820000
    assert j['campaign']=='reference' and j['model_label']=='ref_current'
    sub=(t/'gpu_eval/eval.sub').read_text()
    assert 'request_gpus = 1' in sub and 'request_disk = 50GB' in sub
    assert 'condor_rm' not in sub and 'MaxRuntime' in sub
    again=subprocess.run(command,capture_output=True,text=True)
    assert again.returncode!=0 and 'exists' in again.stderr
print('SHARED_EVAL_JOB_TEST_PASS: separate GPU job creation, fail-closed overwrite, no Condor submission')
