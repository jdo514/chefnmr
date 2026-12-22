#!/usr/bin/env python3
import csv, hashlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path

SRC=Path(__file__).resolve().parents[1]
APP=SRC/'monitor.py'

def run(*args,ok=True):
    p=subprocess.run([sys.executable,str(APP),*map(str,args)],capture_output=True,text=True)
    if ok and p.returncode!=0:raise AssertionError(f'{p.args}\nSTDOUT {p.stdout}\nSTDERR {p.stderr}')
    if not ok and p.returncode==0:raise AssertionError('Expected failure')
    return p

def csv_summary(p, label='current', val=.8, n=500):
    with p.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('dataset model condition atom_order n_molecules top1_exact oracle_top5 oracle_top10 valid_fraction first_tanimoto best_tanimoto'.split())
        w.writerow(['stageA',label,'experimental','shuffled',n,val,max(val,.9),1.,.96,val,.99])

def make_input(tmp):
    p=tmp/'config.json';root=tmp/'repo';root.mkdir()
    run('init','--repo',root,'--output',p)
    c=json.loads(p.read_text());c['evaluation']['minimum_separation_global_steps']=100
    (p).write_text(json.dumps(c))
    return p

with tempfile.TemporaryDirectory() as t:
    temp=Path(t);cfg=make_input(temp)
    root=temp/'repo'
    for camp,name in (('augmented','extended_augmented_disjoint_staged_v34_20261030'),
                      ('reference','reference_only_disjoint_smoke_20261104')):
        d=root/'logs'/name/'segment_01'
        d.mkdir(parents=True)
        (d/'last.ckpt').write_bytes(b'placeholder')
        # sufficient min_mb=0 and stable_seconds=0
        result=dict(epoch=800,global_step=820000,checkpoint_sha256='00')
        (d/'result.json').write_text(json.dumps(result))
    out=temp/'inventory.json'
    run('scan','--config',cfg,'--out',out,'--min-mb','0','--stable-seconds','0')
    inv=json.loads(out.read_text())
    assert len(inv['campaigns']['reference']['checkpoints'])==1
    assert inv['campaigns']['reference']['checkpoints'][0]['global_step']==820000
    records=temp/'measurements.jsonl'
    for camp in ('augmented','reference'):
        checkpoint=temp/f'{camp}.ckpt';checkpoint.write_bytes(b'dummy')
        for idx,step in enumerate([100,200,300,400,500,600]):
            f=temp/f'{camp}_{idx}.csv'
            csv_summary(f,val=(.80 + (.001 if camp=='augmented' else 0)),n=500)
            args=['ingest','--config',cfg,'--out',records,'--campaign',camp,'--checkpoint',checkpoint,
              '--global-step',step,'--panel','shared_synthetic_reference_v1','--panel-sha256','fixedhash',
              '--guidance',2,'--model-label','current',f]
            p=run(*args)
            assert 'STAGE_A_ROWS_IMPORTED 1' in p.stdout
            # Repeat import with same source file => idempotent
            assert 'NOTHING_IMPORTED' in run(*args).stdout
    rows=[json.loads(x) for x in records.read_text().splitlines()]
    assert len(rows)==12 and all(r['condition']=='synthetic_reference' for r in rows)
    out=temp/'reports'
    run('report','--config',cfg,'--records',records,'--output',out,'--tolerance-steps','0')
    rep=json.loads((out/'convergence_report.json').read_text())
    assert rep['campaigns']['reference']['state']=='POSSIBLE_PLATEAU',rep
    assert rep['campaigns']['augmented']['state']=='POSSIBLE_PLATEAU',rep
    assert rep['matched_pairs']==6
    assert (out/'matched_step_comparisons.csv').exists()
    # Import 100-molecule pilot under separate panel: should not count for stopping.
    f=temp/'pilot.csv';csv_summary(f,n=100)
    run('ingest','--config',cfg,'--out',records,'--campaign','augmented','--checkpoint',temp/'augmented.ckpt',
      '--global-step',700,'--panel','stageA_disjoint_val100_v1','--guidance','2','--model-label','current',f)
    run('report','--config',cfg,'--records',records,'--output',out)
    rep=json.loads((out/'convergence_report.json').read_text())
    assert rep['campaigns']['augmented']['total_primary_evaluations']==6
    # wrong labels must fail closed (do not silently report successful import)
    wrong=run('ingest','--config',cfg,'--out',records,'--campaign','augmented',
      '--checkpoint',temp/'augmented.ckpt','--global-step',500,'--panel','shared_synthetic_reference_v1',
      '--guidance','2','--model-label','wrong',f,ok=False)
    assert 'No Stage A summary rows matched' in wrong.stderr
    # CSV with incorrect probability => reject
    bad=temp/'bad.csv';csv_summary(bad,val=1.1)
    run('ingest','--config',cfg,'--out',records,'--campaign','augmented','--checkpoint',temp/'augmented.ckpt',
      '--global-step',800,'--panel','shared_synthetic_reference_v1','--guidance','2','--model-label','current',bad,ok=False)
    # missing panel checksum must not give false confidence
    bad_records=temp/'unverified.jsonl';tmp_row=rows[0].copy();tmp_row['panel_sha256']=None
    bad_records.write_text(json.dumps(tmp_row)+'\n')
    run('report','--config',cfg,'--records',bad_records,'--output',temp/'bad_report')
    assert json.loads((temp/'bad_report/convergence_report.json').read_text())['campaigns']['augmented']['state']=='INSUFFICIENT_EVIDENCE'
    # Distinct false-protocol matching must not be written to matched comparison
    mismatched=temp/'mismatch.jsonl'
    aa=rows[0].copy();bb=rows[6].copy();bb['panel_sha256']='other_hash'
    mismatched.write_text(json.dumps(aa)+'\n'+json.dumps(bb)+'\n')
    run('report','--config',cfg,'--records',mismatched,'--output',temp/'mismatch_report','--tolerance-steps','0')
    with (temp/'mismatch_report/matched_step_comparisons.csv').open() as f:
        assert len(list(csv.reader(f)))==1
    # Simulated reference-only early stop = no automatic scheduling action
    assert not any('condor_rm' in x.read_text() for x in SRC.glob('*.py'))
    assert not any('condor_release' in x.read_text() for x in SRC.glob('*.py'))
print('SHARED_MONITOR_TEST_PASS: discovery, idempotent ingest, pilot exclusion, data safety, matched steps, plateau logic')
