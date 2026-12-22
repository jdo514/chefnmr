#!/usr/bin/env python3
"""Exercise exact 2026-11-04 Stage A command shape without using a GPU."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

MONROOT=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as d:
    t=Path(d)
    repo=t/'repo';repo.mkdir()
    (repo/'venv/bin').mkdir(parents=True)
    # IMPORTANT: Do not symlink a Python executable into a fake venv!
    # Python determines virtual-environment prefixes from the executable path
    # and nearby pyvenv.cfg. A symlink under temp/repo/venv/bin can silently
    # switch back to /usr/bin/python3 and its broken/incompatible distro NumPy.
    # A shell shim preserves the genuine NMRbox venv interpreter location.
    wrapper=repo/'venv/bin/python'
    wrapper.write_text('#!/bin/sh\nexec '+__import__('shlex').quote(sys.executable)+' "$@"\n')
    wrapper.chmod(0o755)
    fake_python=repo/'chefnmr';fake_python.mkdir()
    (fake_python/'torch.py').write_text('''def manual_seed(seed): pass
class cuda:
 @staticmethod
 def is_available(): return False
''')
    src=repo/'launch/chefnmr_stageA'; src.mkdir(parents=True)
    dst=repo/'launch/chefnmr_shared_monitor_v1'; dst.mkdir(parents=True)
    for fname in ('run_seeded_stageA.py',):
        (dst/fname).symlink_to(MONROOT/fname)
    script=src/'run_structure_identification_stageA.py'
    script.write_text('''import argparse,csv,random,sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--base',required=True);p.add_argument('--dataset',required=True)
p.add_argument('--checkpoint',action='append',required=True)
p.add_argument('--limit',type=int,required=True)
p.add_argument('--modes',required=True);p.add_argument('--atom-orders',required=True)
p.add_argument('--candidates',type=int,required=True);p.add_argument('--steps',type=int,required=True)
p.add_argument('--preflight',action='store_true');p.add_argument('--guidance',type=float)
p.add_argument('--output');p.add_argument('--save-coordinates',action='store_true')
a=p.parse_args()
assert len(a.checkpoint)==1 and len(a.dataset.split('=',1))==2
assert Path(a.dataset.split('=',1)[1]).is_dir()
assert a.modes=='experimental,zero' and a.atom_orders=='shuffled'
assert a.limit==10 and a.candidates==10 and a.steps==50
if a.preflight:
    print('STAGE_A_PREFLIGHT_PASS')
else:
    o=Path(a.output);o.mkdir(parents=True)
    with (o/'candidates.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','condition','random_check'])
        for mode in a.modes.split(','):
            w.writerow([a.checkpoint[0].split('=',1)[0],mode,random.random()])
    print('STAGE_A_INFERENCE_PASS')
''')
    analysis=src/'compare_stageA.py'
    analysis.write_text('''import argparse,csv
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--candidates',required=True);p.add_argument('--output',required=True);a=p.parse_args()
o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
with Path(a.candidates).open() as f:rows=list(csv.DictReader(f))
with (o/'stageA_summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('dataset model condition atom_order n_molecules top1_exact oracle_top5 oracle_top10 valid_fraction first_tanimoto best_tanimoto'.split())
 for r in rows:w.writerow(['stageA_monitor',r['model'],r['condition'],'shuffled',10,.8,.9,1,.96,.85,1])
print('STAGE_A_COMPARE_PASS')
''')
    dataset=t/'dataset';dataset.mkdir()
    checkpoint=t/'checkpoint.ckpt';checkpoint.write_bytes(b'not_real_ckpt')
    config=t/'monitor.json';out=t/'gpu';out.mkdir()
    p=subprocess.run([sys.executable,str(MONROOT/'monitor.py'),'init','--repo',str(repo),'--output',str(config)],text=True,capture_output=True)
    assert p.returncode==0,p.stderr
    j={'adapter_config':str(MONROOT/'adapter_config_STAGE_A_VERIFIED_v1_1.json'),
        'repo_root':str(repo),'checkpoint':str(checkpoint),'outdir':str(out),
        'dataset_dir':str(dataset),'dataset_name':'stageA_monitor','limit':10,
        'model_label':'ref_sample','panel_id':'stageA_disjoint_val100_pilot','panel_sha256':None,
        'campaign':'reference','guidance':2,'random_seed':20261104,'n_candidates':10,
        'n_inference_steps':50,'epoch':800,'global_step':820000,
        'monitor_config':str(config),'records_path':str(t/'records.jsonl')}
    job=out/'job.json';job.write_text(json.dumps(j))
    p=subprocess.run([sys.executable,str(MONROOT/'stageA_adapter.py'),str(job)],text=True,capture_output=True,timeout=100)
    assert p.returncode==0,p.stdout+p.stderr+"\n"+(out/"adapter_01.log").read_text()
    assert 'SHARED_STAGE_A_ADAPTER_PASS' in p.stdout
    rows=[json.loads(x) for x in (t/'records.jsonl').read_text().splitlines()]
    assert len(rows)==2,rows
    assert {r['condition'] for r in rows}=={'synthetic_reference','zero_spectra'}
    assert all(r['n_molecules']==10 and r['inference_seed']==20261104 for r in rows)
    assert all(r['model_in_csv']=='ref_sample' for r in rows)
    checks=[]
    for i in (1,2):
        txt=(out/f'adapter_{i:02d}.log').read_text()
        assert 'STAGE_A_SEED_WRAPPER_INIT' in txt and 'seed=20261104' in txt
        checks.append(txt)
    assert (out/'guidance2/candidates.csv').exists()
    assert (out/'analysis_guidance2/stageA_summary.csv').exists()
    assert json.loads((out/'adapter_progress.json').read_text())['status']=='pass'
    # Proposed template must fail if wrong dataset path rather than incorrectly scoring a panel.
    bad=dict(j);bad['dataset_dir']=str(t/'missing');badout=t/'bad';badout.mkdir();bad['outdir']=str(badout)
    badjob=badout/'job.json';badjob.write_text(json.dumps(bad))
    p=subprocess.run([sys.executable,str(MONROOT/'stageA_adapter.py'),str(badjob)],text=True,capture_output=True)
    assert p.returncode!=0
    assert 'No such file' in p.stderr or 'does not exist' in p.stderr
print('STAGE_A_VERIFIED_CLI_INTEGRATION_PASS: exact flags, explicit seed, chemistry metrics, two condition rows, dataset guard, no GPU')
