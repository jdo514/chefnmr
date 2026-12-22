#!/usr/bin/env python3
"""Auditable Stage A GPU adapter: runs exact commands copied from working Stage A launch script.

No guessed CLI flags. All commands are argv arrays; no shell interpolation. Writes
logs and imports Stage A summaries into shared read-only monitor after successful run.
"""
import json,os,subprocess,sys,time,csv
from pathlib import Path


def format_arg(s,vars):
    # str.format fails closed on unsupported placeholders
    return s.format_map(vars)

def main():
    if len(sys.argv)!=2:raise SystemExit('usage: stageA_adapter.py /absolute/path/to/job.json')
    job=Path(sys.argv[1]).resolve(strict=True)
    j=json.loads(job.read_text())
    src=j.get('adapter_config')
    if not src:raise RuntimeError('job.json lacks adapter_config: use make-eval-job --adapter-config PATH')
    cfg=json.loads(Path(src).read_text())
    if cfg.get('schema_version')!=1 or not cfg.get('steps') or not cfg.get('summary_files'):
        raise ValueError('adapter config must include schema_version=1, steps and summary_files')
    out=Path(j['outdir']).resolve()
    dataset_dir=Path(j['dataset_dir']).resolve(strict=True) if j.get('dataset_dir') else None
    if dataset_dir is not None and not dataset_dir.is_dir():raise RuntimeError('Stage A dataset_dir must be directory')
    if j.get('limit') is not None and (not isinstance(j['limit'],int) or j['limit']<=0):
        raise RuntimeError('Invalid evaluated molecule count')
    if j.get('random_seed',-1)<0:
        raise RuntimeError('Explicit non-negative sampling seed is required for NEW evaluations')
    vars={
      'repo_root':str(Path(j['repo_root']).resolve()),'checkpoint':str(Path(j['checkpoint']).resolve()),
      'outdir':str(out),'model_label':j['model_label'],
      'panel_id':j['panel_id'],'campaign':j['campaign'],
      'guidance':str(j['guidance']),'seed':str(j['random_seed']),
      'n_candidates':str(j['n_candidates']), 'diffusion_steps':str(j['n_inference_steps']),
      'epoch':str(j['epoch']), 'global_step':str(j['global_step']),
      'dataset_dir':str(dataset_dir) if dataset_dir else '',
      'dataset_name':str(j.get('dataset_name','stageA_monitor')),
      'limit':str(j['limit']) if j.get('limit') else '',
      'guidance_cli':(str(int(j['guidance'])) if float(j['guidance']).is_integer() else str(j['guidance'])),
    }
    progress={'started':time.time(),'steps':[],'job_manifest':str(job),'status':'running'}
    (out/'adapter_progress.json').write_text(json.dumps(progress,indent=2))
    for idx,step in enumerate(cfg['steps']):
        if not isinstance(step.get('argv'),list) or not step['argv']:
            raise ValueError(f'Adapter step {idx} lacks argv list')
        if step.get('shell'):
            raise ValueError('No shell evaluation; supply an executable and argument array')
        argv=[format_arg(str(q),vars) for q in step['argv']]
        # Fail closed on placeholder instructions.
        if any('__FILL_' in q for q in argv):raise RuntimeError('Adapter template has not been customized from working StageA script')
        workdir=Path(format_arg(step.get('cwd','{repo_root}'),vars)).resolve()
        label=step.get('label',f'step{idx+1}')
        logfile=out/f'adapter_{idx+1:02d}.log'
        env=os.environ.copy()
        env['PYTHONPATH']=(str(Path(j['repo_root'])/'chefnmr') +
                           ((':'+env['PYTHONPATH']) if env.get('PYTHONPATH') else ''))
        env['CHEFNMR_DIR']=str(Path(j['repo_root'])/'chefnmr')
        env['PYTHONHASHSEED']=str(j['random_seed'])
        env['OMP_NUM_THREADS']='4';env['OPENBLAS_NUM_THREADS']='4'
        with logfile.open('w') as f:
            f.write('COMMAND_ARGV: '+json.dumps(argv)+'\n');f.flush()
            p=subprocess.run(argv,cwd=workdir,env=env,stdout=f,stderr=subprocess.STDOUT,check=False)
        progress['steps'].append({'label':label,'exit_code':p.returncode,'log':str(logfile)})
        (out/'adapter_progress.json').write_text(json.dumps(progress,indent=2))
        if p.returncode!=0:
            raise RuntimeError(f'Failed Stage A step {label}: exit {p.returncode}; check {logfile}')
    csvs=[Path(format_arg(x,vars)).resolve() for x in cfg['summary_files']]
    for path in csvs:
        if not path.is_file():raise RuntimeError(f'Stage A summary not produced: {path}')
        with path.open(newline='') as f:
            csv_rows=list(csv.DictReader(f))
        if not csv_rows:raise RuntimeError(f'Stage A summary has no rows: {path}')
        if dataset_dir and any(r.get('dataset')!=j.get('dataset_name') for r in csv_rows):
            raise RuntimeError('Stage A reported unexpected dataset name; refuse import')
    # Scientific integrity: explicit exact model label mandatory, otherwise a 4-model
    # summary could silently attribute another checkpoint to the new campaign.
    script=Path(__file__).with_name('monitor.py')
    cmd=[sys.executable,str(script),'ingest','--config',j['monitor_config'],
      '--out',j['records_path'],'--campaign',j['campaign'],
      '--checkpoint',j['checkpoint'],'--global-step',str(j['global_step']),
      '--panel',j['panel_id'],'--guidance',str(j['guidance']),
      '--n-candidates',str(j['n_candidates']),
      '--diffusion-steps',str(j['n_inference_steps']),
      '--seed',str(j['random_seed']),
      '--model-label',j['model_label']]
    if j['epoch'] is not None:cmd+=['--epoch',str(j['epoch'])]
    if j.get('limit'):cmd+=['--n-molecules-override',str(j['limit'])]
    if j['panel_sha256']:cmd+=['--panel-sha256',j['panel_sha256']]
    if j.get('condition_name'):cmd+=['--condition-name',j['condition_name']]
    if j.get('field_bin'):cmd+=['--field-bin',j['field_bin']]
    if j.get('variant_index') is not None:cmd+=['--variant-index',str(j['variant_index'])]
    cmd += [str(p) for p in csvs]
    p=subprocess.run(cmd,capture_output=True,text=True)
    (out/'ingest.log').write_text('COMMAND: '+json.dumps(cmd)+'\nSTDOUT:\n'+p.stdout+'\nSTDERR:\n'+p.stderr)
    if p.returncode!=0:raise RuntimeError('Stage A completed, but import failed; see ingest.log')
    if 'STAGE_A_ROWS_IMPORTED' not in p.stdout:
        raise RuntimeError('Stage A completed, but no rows imported. Check model_label and CSV output.')
    progress['status']='pass';progress['finished']=time.time()
    (out/'adapter_progress.json').write_text(json.dumps(progress,indent=2))
    print('SHARED_STAGE_A_ADAPTER_PASS',job)

if __name__=='__main__':
    try:main()
    except Exception as ex:
        print(f'SHARED_STAGE_A_ADAPTER_FAIL {type(ex).__name__}: {ex}',file=sys.stderr)
        raise
