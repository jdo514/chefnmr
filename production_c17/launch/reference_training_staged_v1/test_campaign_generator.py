#!/usr/bin/env python3
"""CPU-only integration checks using fake split files / test Git repo."""
import json, hashlib, os, subprocess, sys, tempfile
from pathlib import Path
here=Path(__file__).resolve().parent
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
with tempfile.TemporaryDirectory() as d:
    base=Path(d)/'spec2mol-chefnmr'; repo=base/'chefnmr'; repo.mkdir(parents=True)
    launch=base/'launch/reference_training_staged_v1'; launch.mkdir(parents=True)
    for name in ('make_campaign.py','train_reference.py','run_reference.sh','control.py','stage_hdf5.py'):
        (launch/name).write_bytes((here/name).read_bytes())
    sel=base/'selections/benchmark_molecule_disjoint_v1';sel.mkdir(parents=True)
    old=base/'selections/strict_clean_conformers_v1/train.npy';old.parent.mkdir(parents=True);old.write_bytes(b'old')
    for name in ('train','val','test'): (sel/f'{name}.npy').write_bytes(name.encode())
    m={'audit':{'benchmark_exact_structure_overlap_train':0,'benchmark_exact_structure_overlap_val':0,'train_val_structure_identity_overlap':0,'previously_trained_validation_overlap':0},
       'benchmarks':{'BMRB100':{'rows':100},'SpecTeach':{'rows':238}},
       'train_molecules':127481,'validation_molecules':14165,
       'previous_training_ids_sha256':sha(old),'split_file_sha256':{n:sha(sel/f'{n}.npy') for n in ('train','val','test')}}
    (sel/'manifest.json').write_text(json.dumps(m))
    subprocess.run(['git','init','-q',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'config','user.name','Test'],check=True)
    subprocess.run(['git','-C',str(repo),'config','user.email','test@example.invalid'],check=True)
    (repo/'README').write_text('fake git repo')
    subprocess.run(['git','-C',str(repo),'add','.'],check=True)
    subprocess.run(['git','-C',str(repo),'commit','-qm','test'],check=True)
    cp=subprocess.run([sys.executable,str(launch/'make_campaign.py'),'--base',str(base),'--segments','3','--hours','1'],text=True,capture_output=True)
    assert cp.returncode==0,cp.stdout+cp.stderr
    root=base/'logs/reference_only_disjoint_v1_20261104';meta=json.loads((root/'campaign.json').read_text())
    assert meta['original_checkpoint'] is None and meta['fresh_initialization'] is True
    assert meta['training_mode']=='reference' and meta['stop_patience_epochs']==500
    assert 'reference_training_staged_v1' in (root/'condor/S01_1.sub').read_text()
    dag=(root/'campaign.dag').read_text()
    assert dag.count('JOB S0')==6
    sys.path.insert(0,str(here));import control
    # build fake valid checkpoint and result to test stopping; small test stub for result validator
    from unittest.mock import patch
    (root/'segment_01').mkdir(parents=True)
    (root/'segment_01/result.json').write_text(json.dumps({'early_stopped':True,'epoch':12,'segment':1}))
    with patch.object(control,'validated_result',side_effect=lambda root,n:{'segment':n,'early_stopped':True,'epoch':12} if n==1 else None):
        assert control.pre(root,2)==control.SKIP
        assert control.pre(root,3)==control.SKIP
    print('REFERENCE_ONLY_CAMPAIGN_TEST_PASS')
