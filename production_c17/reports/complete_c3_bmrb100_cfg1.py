#!/usr/bin/env python3
"""Complete *only* the missing C3 BMRB100 CFG=1 evaluations.

Run from ~/spec2mol-chefnmr on NMRbox indium:
    ./venv/bin/python reports/complete_c3_bmrb100_cfg1.py inspect
    ./venv/bin/python reports/complete_c3_bmrb100_cfg1.py prepare
    ./venv/bin/python reports/complete_c3_bmrb100_cfg1.py submit
    ./venv/bin/python reports/complete_c3_bmrb100_cfg1.py status
    ./venv/bin/python reports/complete_c3_bmrb100_cfg1.py make-figure-script

Only 'submit' creates a new HTCondor job. No existing DAG, archived
checkpoint, SpecTeach evaluation, scheduler or training job is modified.
Requires the existing, already-validated benchmark launcher.
"""
from __future__ import annotations
import argparse
import json
import re
import subprocess
from pathlib import Path

SOURCE_RUN = 'aug1984_ref2006_step1998743_experimental_full_v1'
LABEL = 'c3_bmrb100_cfg1_completion_20261112'
LAUNCHER = 'launch/chefnmr_stageB/chefnmr_experimental_benchmark_sequential.py'
PLOT_SCRIPT = 'reports/make_chefnmr_c1_c3_rebinned_figures.py'
SCHEDD = 'condor-ap-lts.nmrbox.org'
EXPECTED = {'augmented': (1984, 1997844), 'reference': (2006, 1998743)}


def run(args, cwd, capture=False):
    print('COMMAND:', ' '.join(str(i) for i in args), flush=True)
    return subprocess.run([str(x) for x in args], cwd=cwd, text=True,
                          check=True, capture_output=capture)


def get_paths(root):
    source = root / 'logs/experimental_comparisons' / SOURCE_RUN / 'run_manifest.json'
    if not source.is_file():
        raise RuntimeError('Historical C3 manifest missing: ' + str(source))
    manifest = json.loads(source.read_text())
    params = manifest.get('parameters', {})
    for key, expected in [('seed', 42), ('candidates',10), ('steps',50)]:
        if int(params.get(key, -1)) != expected:
            raise RuntimeError(f'Historical C3 input mismatch: {key}={params.get(key)}')
    if int(manifest['datasets']['bmrb100']['n_molecules']) != 79:
        raise RuntimeError('Historical C3 BMRB100 did not use 79 molecules')
    if 'experimental' not in params.get('modes',[]) or 'zero' not in params.get('modes',[]):
        raise RuntimeError('Historical C3 conditions do not match')
    paths={}
    for model, (epoch, step) in EXPECTED.items():
        info=manifest['checkpoints'][model]
        observed=(int(info['epoch']),int(info['global_step']))
        if observed != (epoch, step):
            raise RuntimeError(f'Historical C3 {model} checkpoint mismatch: {observed}')
        path=Path(info['path'])
        if not path.is_absolute(): path=root/path
        path=path.resolve()
        if not path.is_file() or path.stat().st_size < 100_000_000:
            raise RuntimeError(f'Historical C3 {model} checkpoint missing/suspicious: {path}')
        paths[model]=path
        print(f'CHECKED {model}: epoch={epoch} step={step} checkpoint={path}')
    return paths


def validate_prepared(root, paths):
    directory=root/'logs/experimental_comparisons'/LABEL
    manifest_path=directory/'run_manifest.json'
    if not manifest_path.is_file():
        raise RuntimeError('New run not prepared: '+str(manifest_path))
    obj=json.loads(manifest_path.read_text())
    if set(obj['datasets'])!={'bmrb100'} or int(obj['datasets']['bmrb100']['n_molecules'])!=79:
        raise RuntimeError('New run not restricted to BMRB100 (n=79)')
    p=obj['parameters']
    for key, value in [('seed',42),('candidates',10),('steps',50),('max_parallel',1)]:
        if int(p.get(key,-1))!=value:raise RuntimeError(f'New {key} mismatch')
    if [float(x) for x in p.get('guidance',[])] != [1.]:
        raise RuntimeError('New run does not use CFG=1 only')
    if sorted(p.get('modes',[]))!=['experimental','zero']:
        raise RuntimeError('New run has different conditioning modes')
    for model in EXPECTED:
        info=obj['checkpoints'][model]
        if (int(info['epoch']),int(info['global_step'])) != EXPECTED[model]:
            raise RuntimeError(f'{model} epoch/step differs')
        if Path(info['path']).resolve()!=paths[model]:
            raise RuntimeError(f'{model} checkpoint path differs')
        job=directory/'jobs'/f'bmrb100_{model}_cfg1.sh'
        if not job.is_file(): raise RuntimeError(f'Missing benchmark job: {job}')
    if len(obj['jobs'])!=2:
        raise RuntimeError(f'Expected exactly two job entries, got {len(obj["jobs"])}')
    print('PASS: prepared only the 2 required C3 BMRB100 CFG1 evaluations')
    return directory


def prepare(root, paths):
    directory=root/'logs/experimental_comparisons'/LABEL
    if directory.exists():
        print('Existing completion directory found; will validate, not overwrite.')
        return validate_prepared(root, paths)
    py=root/'venv/bin/python'
    launcher=root/LAUNCHER
    run([py,launcher,'run','--label',LABEL,'--datasets','bmrb100',
         '--augmented',paths['augmented'],'--reference',paths['reference'],
         '--specteach','data/external_evaluation/specteach_chefnmr_graph_rebinned_v1',
         '--bmrb','data/external_evaluation/bmrb100_chefnmr_full_v1',
         '--seed','42','--guidance','1','--candidates','10','--steps','50',
         '--modes','experimental,zero','--max-parallel','1','--prepare-only'],root)
    return validate_prepared(root, paths)


def write_exact(path, data, executable=False):
    if path.exists():
        if path.read_text()!=data:raise RuntimeError(f'Will not replace modified existing file: {path}')
    else:
        path.write_text(data)
    if executable:path.chmod(0o750)


def submit(root, paths):
    directory=validate_prepared(root, paths)
    jobs=directory/'jobs'
    receipt=jobs/'c3_bmrb_cfg1_submission.json'
    if receipt.exists():raise RuntimeError(f'Submission receipt already exists: {receipt} (not resubmitting)')
    wrapper=jobs/'c3_bmrb_cfg1_sequential.sh'
    sub=jobs/'c3_bmrb_cfg1_sequential.sub'
    body='\n'.join(['#!/usr/bin/env bash','set -euo pipefail',
                    f'cd {root}',
                    f'bash {jobs / "bmrb100_augmented_cfg1.sh"}',
                    f'bash {jobs / "bmrb100_reference_cfg1.sh"}',
                    f'{root / "venv/bin/python"} {root / LAUNCHER} aggregate --run-dir {directory}',
                    f'test -s {directory / "comparison/finished.json"}',
                    'echo C3_BMRB100_CFG1_COMPLETE'])+'\n'
    subtext=f'''universe = vanilla
executable = /bin/bash
arguments = {wrapper}
initialdir = {root}
should_transfer_files = NO
transfer_executable = FALSE
request_gpus = 1
gpus_minimum_memory = 6000
request_cpus = 2
request_memory = 8GB
request_disk = 8GB
requirements = (TARGET.Machine =!= "compute-1.bmrb.io") && (TARGET.Machine =!= "compute-2.bmrb.io")
+MaxRuntime = 172800
output = {jobs}/c3_bmrb_cfg1.$(Cluster).out
error = {jobs}/c3_bmrb_cfg1.$(Cluster).err
log = {jobs}/c3_bmrb_cfg1.$(Cluster).log
queue 1
'''
    write_exact(wrapper,body,executable=True)
    write_exact(sub,subtext)
    receipt.write_text(json.dumps({'state':'reserved','label':LABEL,'submit_file':str(sub)},indent=2)+'\n')
    print('SUBMIT FILE:',sub)
    try:
        p=run(['condor_submit','-name',SCHEDD,sub],root,capture=True)
    except Exception:
        print('Submission may have failed. Review receipt and condor_q before any retry.')
        raise
    print(p.stdout)
    match=re.search(r'cluster\s+(\d+)',p.stdout)
    receipt.write_text(json.dumps({'state':'submitted','label':LABEL,'cluster_id':match.group(1) if match else None,
                                   'submit_file':str(sub)},indent=2)+'\n')
    print('Submitted standalone CFG1 completion job; existing scheduler was not changed.')


def status(root):
    directory=root/'logs/experimental_comparisons'/LABEL
    if not directory.exists():
        print('Not prepared yet.');return
    for model in EXPECTED:
        file=directory/'results'/f'bmrb100_{model}_cfg1'/'summary.csv'
        print(model, 'PASS' if file.is_file() and file.stat().st_size>0 else 'NOT FINISHED')
    marker=directory/'comparison/finished.json'
    print('AGGREGATED:',marker.is_file())
    if marker.is_file():print(marker.read_text())
    receipt=directory/'jobs/c3_bmrb_cfg1_submission.json'
    if receipt.is_file():
        print(receipt.read_text())
        cluster=json.loads(receipt.read_text()).get('cluster_id')
        if cluster:
            p=subprocess.run(['condor_q','-name',SCHEDD,str(cluster)+'.0'],cwd=root,text=True,capture_output=True)
            print(p.stdout if p.stdout.strip() else 'No matching job in current HTCondor queue')


def make_figure_script(root):
    directory=root/'logs/experimental_comparisons'/LABEL
    if not (directory/'comparison/finished.json').is_file():
        raise RuntimeError('C3 BMRB100 CFG1 has not finished/aggregated')
    script=root/PLOT_SCRIPT
    original=script.read_text(encoding='utf-8')
    anchor="    ('C3','bmrb100',2): 'aug1984_ref2006_step1998743_experimental_full_v1',"
    if original.count(anchor)!=1:
        raise RuntimeError('Original figures script differs from expected version')
    updated=original.replace(anchor,
             "    ('C3','bmrb100',1): '"+LABEL+"',\n"+anchor)
    updated=updated.replace('BMRB100 C3 CFG1 is deliberately unavailable and NEVER interpolated.',
                            'BMRB100 C3 CFG1 uses the separately completed two-job evaluation (never interpolated).')
    updated=updated.replace('BMRB100 C3 CFG1 is unavailable and intentionally omitted; no values are fabricated.',
                            'BMRB100 C3 CFG1 is evaluated separately with the same archived checkpoints; no values are fabricated.')
    newscript=root/'reports/make_chefnmr_c1_c3_rebinned_figures_COMPLETE.py'
    if newscript.exists() and newscript.read_text()!=updated:
        raise RuntimeError('Figure script already exists with different contents: '+str(newscript))
    newscript.write_text(updated,encoding='utf-8')
    print('Created',newscript)
    print('NEXT (read-only): ./venv/bin/python',newscript.relative_to(root),'--check-only')
    print('NEXT (render new output): ./venv/bin/python',newscript.relative_to(root),
          '--out reports/experimental_C1_C3_rebinned_BMRB_CFG1_20261112 --bootstrap 20000')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('inspect','prepare','submit','status','make-figure-script'))
    p.add_argument('--root',type=Path,default=Path.cwd())
    a=p.parse_args()
    root=a.root.expanduser().resolve()
    if not (root/'venv/bin/python').is_file() or not (root/LAUNCHER).is_file():
        raise RuntimeError('Run from ~/spec2mol-chefnmr; missing launcher/venv')
    if a.action=='status':status(root);return
    if a.action=='make-figure-script':make_figure_script(root);return
    paths=get_paths(root)
    if a.action=='inspect':
        print('PASS: original C3/BMRB100 checkpoints and evaluation protocol verified. No changes.')
    elif a.action=='prepare':prepare(root,paths)
    else:submit(root,paths)


if __name__=='__main__':main()
