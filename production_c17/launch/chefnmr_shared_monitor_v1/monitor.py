#!/usr/bin/env python3
"""Read-only ChefNMR cross-campaign Stage-A evaluator index / convergence monitor.

This tool does not modify training scripts, model checkpoints, DAGs, or data.
GPU inference is intentionally an external adapter to the already proven Stage A
scripts: never assert an unknown Stage A command-line interface.
"""
from __future__ import annotations
import argparse, csv, datetime as dt, fcntl, hashlib, json, os, re, shutil, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
from statistics import mean

FIELDS=('top1_exact','oracle_top5','oracle_top10','valid_fraction','first_tanimoto','best_tanimoto')
REQUIRED=('dataset','model','condition','atom_order','n_molecules') + FIELDS
DEFAULT_CAMPAIGNS={
    'augmented':'logs/extended_augmented_disjoint_staged_v34_20261030',
    'reference':'logs/reference_only_disjoint_smoke_20261104',
}

def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')

def readjson(p):
    with Path(p).open() as f:return json.load(f)

def atomicjson(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
    os.replace(temp,p)

def sha256(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def loadcfg(p):
    c=readjson(p)
    assert c['schema_version']==1
    assert set(c['campaigns'])=={'augmented','reference'}
    return c

def safe_abs(path,base):
    p=Path(path).expanduser()
    return (p if p.is_absolute() else Path(base)/p).resolve()

def init_cmd(a):
    dest=Path(a.output).expanduser().resolve()
    if dest.exists() and not a.force:
        raise RuntimeError(f'{dest} exists, refusing overwrite (use --force to replace only the config)')
    data={
        'schema_version':1,
        'created_at_utc':utc(),
        'repo_root':str(Path(a.repo).expanduser().resolve()),
        'campaigns':DEFAULT_CAMPAIGNS,
        'evaluation':{
            'primary_panel':'shared_synthetic_reference_v1',
            'primary_condition':'synthetic_reference',
            'primary_atom_order':'shuffled',
            'primary_guidance':2.0,
            'primary_n_candidates':10,
            'min_molecules_for_plateau':250,
            'stop_patience_evaluations':5,
            'stop_min_improvement_fraction':0.01,
            'minimum_separation_global_steps':200000,
            'max_epochs':10000,
            'minimum_non_decreasing_fraction':0.98,
        },
        'known_condition_labels':{'experimental':'synthetic_reference',
                                  'zero':'zero_spectra', 'matched':'matched_synthetic'},
        'notes':['The Stage A label experimental refers to synthetic reference NMR, not experimental data.',
                 'Historical augmented warm-up and split changes are a comparison caveat.',
                 'No automatic job cancellation; stopping is advisory only.'],
    }
    atomicjson(dest,data)
    print('CONFIG_CREATED',dest)
    print('EDIT before use if the actual campaign root differs; never edit training DAGs.')

def audit_campaign(p):
    root=Path(p)
    meta={}
    mp=root/'campaign.json'
    if mp.is_file():
        try:meta=readjson(mp)
        except Exception as e:meta={'error':str(e)}
    return meta

def parse_ckpt_epoch(path):
    name=path.name
    for regex in (r'epoch[=_-]?(\d+)',r'epoch(\d+)',r'ep[_-]?(\d+)'):
        m=re.search(regex,name,re.IGNORECASE)
        if m:return int(m.group(1))
    return None

def discover(root,stable_seconds=300,min_mb=100):
    root=Path(root)
    found=[]; seen=set()
    patterns=['best/**/*.ckpt','segment_*/last.ckpt','segment_*/hourly/last.ckpt',
              'segment_*/best/**/*.ckpt','segment_*/checkpoints/**/*.ckpt']
    for pat in patterns:
        for p in root.glob(pat):
            if not p.is_file():continue
            try:s=p.stat()
            except FileNotFoundError:continue
            if s.st_size<min_mb*1024**2 or dt.datetime.now().timestamp()-s.st_mtime<stable_seconds:continue
            key=str(p.resolve())
            if key in seen:continue
            seen.add(key)
            m=re.search(r'(segment_\d+)',str(p))
            segnum=int(m.group(1).split('_')[-1]) if m else None
            rfile=(root/f'segment_{segnum:02d}'/'result.json') if segnum is not None else None
            res={}
            if rfile and rfile.exists():
                try:res=readjson(rfile)
                except (OSError,ValueError):pass
            is_final=(p.name=='last.ckpt' and m is not None and '/hourly/' not in str(p))
            # For final segment ckpts only, result.json provides exact global_step.
            epoch=res.get('epoch') if is_final and res else parse_ckpt_epoch(p)
            gs=res.get('global_step') if is_final and res else None
            loss_match=re.search(r'loss[=_-]?([0-9]+(?:\.[0-9]+)?)',p.name, re.I)
            found.append({
                'path':key,'epoch':epoch,'global_step':gs,
                'val_loss_filename':float(loss_match.group(1)) if loss_match else None,
                'segment':segnum,'kind':('segment_final' if is_final else
                   'hourly' if '/hourly/' in str(p) else 'best'),
                'size_bytes':s.st_size,'mtime_ns':s.st_mtime_ns,
                'stability': 'size_and_mtime_only',
                'checkpoint_sha256':res.get('checkpoint_sha256') if is_final else None,
                'complete_segment':bool(is_final and res),
            })
    return sorted(found,key=lambda x:(x['global_step'] if x['global_step'] is not None else -1,
                                        x['epoch'] if x['epoch'] is not None else -1, x['path']))

def scan_cmd(a):
    cfg=loadcfg(a.config);repo=Path(cfg['repo_root'])
    out=Path(a.out).resolve() if a.out else Path(a.config).resolve().parent/'inventory.json'
    inv={'created_at_utc':utc(),'schema_version':1,'campaigns':{}}
    for label,p in cfg['campaigns'].items():
        root=safe_abs(p,repo)
        items=discover(root,a.stable_seconds,a.min_mb)
        inv['campaigns'][label]={'root':str(root),'exists':root.exists(),
            'campaign_metadata':audit_campaign(root),'checkpoints':items}
        print(f'{label.upper()}: {len(items)} stable checkpoint(s); root={root}')
        for r in items[-a.last:]:
            print('  ',r['kind'],'epoch',r['epoch'],'step',r['global_step'],r['path'])
        if not root.exists():print('  WARNING: directory does not exist yet')
    atomicjson(out,inv)
    print('INVENTORY_WRITTEN',out)

def maybe_model(r,label):
    return r['model']==label or label=='*'

def csv_rows(path):
    with Path(path).open(newline='') as f:
        rd=csv.DictReader(f)
        missing=[k for k in REQUIRED if k not in (rd.fieldnames or [])]
        if missing:raise ValueError(f'{path}: missing Stage A CSV columns: {missing}; got {rd.fieldnames}')
        return list(rd)

def import_stage_a(a):
    cfg=loadcfg(a.config)
    out=Path(a.out).resolve() if a.out else Path(a.config).resolve().parent/'measurements.jsonl'
    seen=set()
    condition_map=cfg.get('known_condition_labels',{})
    added=[]
    for path in a.csv_files:
        rp=Path(path).expanduser().resolve(strict=True)
        checksum=sha256(rp)
        for n,r in enumerate(csv_rows(rp)):
            if not maybe_model(r,a.model_label):continue
            if a.only_condition and r['condition']!=a.only_condition:continue
            if a.only_atom_order and r['atom_order']!=a.only_atom_order:continue
            if a.n_molecules_override and int(r['n_molecules'])!=a.n_molecules_override:
                raise ValueError('Molecule count mismatch; do not silently mix evaluation panels')
            clean={}
            for key in FIELDS:
                num=float(r[key]);
                if not 0<=num<=1:raise ValueError(f'{rp}:{key}={num} outside [0,1]')
                clean[key]=num
            count=int(r['n_molecules'])
            if count<=0:raise ValueError('n_molecules must be positive')
            if a.step is None:
                raise ValueError('--global-step must be the exact checkpoint global_step; not inferred from epochs')
            ident=hashlib.sha256(json.dumps([a.campaign,a.step,a.panel,a.guidance,
                 a.candidates,r['model'],r['condition'],r['atom_order'],checksum,
                 a.condition_name,a.field_bin,a.variant_index],sort_keys=True).encode()).hexdigest()
            val={
                'id':ident,'timestamp_utc':utc(),
                'campaign':a.campaign,'checkpoint':str(Path(a.checkpoint).expanduser().resolve()),
                'global_step':a.step,'epoch':a.epoch,'panel_id':a.panel,
                'panel_sha256':a.panel_sha256,
                'guidance':a.guidance,'n_candidates':a.candidates,
                'model_in_csv':r['model'],'condition_in_csv':r['condition'],
                'condition':(a.condition_name or condition_map.get(r['condition'],r['condition'])),
                'field_bin':a.field_bin, 'variant_index':a.variant_index,
                'atom_order':r['atom_order'],'n_molecules':count,
                'metrics':clean,'csv_path':str(rp),'csv_sha256':checksum,
                'inference_seed':a.seed,'inference_steps':a.diffusion_steps,
                'provenance':'stageA_summary_csv','candidate_level_results_available':False,
            }
            added.append(val)
    if not added:
        raise ValueError(f'No Stage A summary rows matched --model-label={a.model_label!r}; check exact label before import')
    out.parent.mkdir(parents=True,exist_ok=True)
    # Lock the actual JSONL ledger for atomic concurrent GPU-job imports on Linux.
    # O_APPEND alone is not sufficient to protect NFS read/dedup/write races.
    with out.open('a+') as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.seek(0)
            for ln in f:
                if ln.strip():seen.add(json.loads(ln)['id'])
            added=[row for row in added if row['id'] not in seen]
            if added:
                f.seek(0,os.SEEK_END)
                f.write(''.join(json.dumps(row,sort_keys=True)+'\n' for row in added))
                f.flush();os.fsync(f.fileno())
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    if not added:
        print('NOTHING_IMPORTED (check --model-label, --only-condition and existing records)')
        return
    print('STAGE_A_ROWS_IMPORTED',len(added),'INTO',out)
    print('WARNING: only aggregate Stage A metrics available; no molecule-level CI can be computed from them.')

def wilson95(rate,n):
    # Normal-score binomial interval for a SINGLE checkpoint; no paired uncertainty.
    # Stage A top1 is a Bernoulli success per molecule.
    if n<=0:return None
    z=1.959963984540054
    den=1+z*z/n
    center=(rate+z*z/(2*n))/den
    half=z*((rate*(1-rate)/n+z*z/(4*n*n))**0.5)/den
    return [round(max(0,center-half),6),round(min(1,center+half),6)]

def metrics_from_log(path):
    if not Path(path).exists():return []
    rows=[]
    for ln in Path(path).read_text().splitlines():
        if ln.strip():
            try:rows.append(json.loads(ln))
            except ValueError:continue
    return rows

def select_primary(rows,cfg):
    ev=cfg['evaluation']
    # Eliminate mismatches: using 100-molecule pilot must never give stop signal.
    valid=[r for r in rows if r.get('panel_id')==ev['primary_panel']
       and r['condition']==ev['primary_condition']
       and r['atom_order']==ev['primary_atom_order']
       and r['guidance']==ev['primary_guidance']
       and r['n_candidates']==ev['primary_n_candidates']]
    # Identical checkpoint CSV imported twice should not provide false independent observations.
    d={}
    for r in valid:
        key=(r['campaign'],r['global_step'])
        if key in d:
            first=d[key]
            if (first['metrics']!=r['metrics'] or first['n_molecules']!=r['n_molecules'] or
                first['panel_sha256']!=r['panel_sha256'] or first['inference_seed']!=r['inference_seed'] or
                first['inference_steps']!=r['inference_steps']):
                raise ValueError(f'Conflicting primary evaluation at {key}: refuse selection')
        else:d[key]=r
    groups=defaultdict(list)
    for v in d.values():groups[v['campaign']].append(v)
    for v in groups.values():v.sort(key=lambda k:k['global_step'])
    return groups

def plateau(rows,ev):
    """Conservative advisory: multiple full-panel runs, same seed/panel/hash, step spacing.

    This is a stability *flag*, not a statistical equivalence / saturation proof.
    """
    if not rows:return {'state':'NO_EVALUATIONS','recommendation':'Do not stop.'}
    nmin=ev['min_molecules_for_plateau']
    good=[r for r in rows if r['n_molecules']>=nmin and r.get('panel_sha256') and r.get('inference_seed', -1)>=0]
    if len(good)<ev['stop_patience_evaluations']+1:
        return {'state':'INSUFFICIENT_EVIDENCE','n_evaluations':len(good),
                'needed_evaluations':ev['stop_patience_evaluations']+1,
                'recommendation':'Continue; too few verified fixed-panel evaluations to flag plateau.'}
    meta={(r['panel_sha256'],r['inference_seed'],r['inference_steps'],r['n_molecules']) for r in good}
    if len(meta)!=1:
        return {'state':'INCOMPARABLE_EVALUATIONS',
                'recommendation':'Fix panel checksum, seeds, diffusion steps and molecule count first.'}
    short=good[-(ev['stop_patience_evaluations']+1):]
    gap=ev['minimum_separation_global_steps']
    if any(b['global_step']-a['global_step']<gap for a,b in zip(short,short[1:])):
        return {'state':'TOO_CLOSE_IN_TRAINING','recommendation':f'Evaluate >= {gap} steps apart.'}
    y=[r['metrics']['top1_exact'] for r in short]
    base=y[0];best=max(y)
    gain=best-base
    # Early stopping must not be decided when performance is still rising
    # meaningfully at any point in the window; compare to preceding best too.
    past=max(r['metrics']['top1_exact'] for r in good[:-ev['stop_patience_evaluations']])
    recent_best=max(r['metrics']['top1_exact'] for r in good[-ev['stop_patience_evaluations']:])
    improvement=max(0.,recent_best-past)
    window_range=max(y)-min(y)
    min_delta=ev['stop_min_improvement_fraction']
    if improvement>=min_delta:
        return {'state':'IMPROVING','improvement':round(improvement,5),
                'top1_range_last_window':round(window_range,5),
                'recommendation':'Continue; observed meaningful improvement.'}
    if window_range>2*min_delta:
        return {'state':'UNSTABLE','improvement':round(improvement,5),
                'top1_range_last_window':round(window_range,5),
                'recommendation':'Continue; evaluation variability exceeds plateau tolerance.'}
    return {'state':'POSSIBLE_PLATEAU','improvement':round(improvement,5),
            'top1_range_last_window':round(window_range,5),
            'recommendation':'Review Stage A robustness, confidence intervals and current training logs manually. DO NOT auto-cancel.'}

def closest_pairs(a,b,tolerance):
    """One-to-one sorted nearest step matching; avoid reusing same checkpoint."""
    unused={r['global_step']:r for r in b}
    pairs=[]
    for x in a:
        choices=[(abs(x['global_step']-k),k) for k in unused if abs(x['global_step']-k)<=tolerance]
        if not choices:continue
        _,k=min(choices)
        pairs.append((x,unused.pop(k)))
    return pairs

def report(a):
    cfg=loadcfg(a.config)
    log=Path(a.records).resolve() if a.records else Path(a.config).resolve().parent/'measurements.jsonl'
    raw=metrics_from_log(log)
    groups=select_primary(raw,cfg)
    out=Path(a.output).resolve() if a.output else Path(a.config).resolve().parent/'reports'
    out.mkdir(parents=True,exist_ok=True)
    ev=cfg['evaluation']
    rec={}
    for campaign in ('augmented','reference'):
        rows=groups.get(campaign,[])
        rec[campaign]=plateau(rows,ev)
        rec[campaign]['total_primary_evaluations']=len(rows)
        if rows:
            rec[campaign]['latest_top1_wilson95']=wilson95(rows[-1]['metrics']['top1_exact'],rows[-1]['n_molecules'])
            rec[campaign]['latest_top1']=rows[-1]['metrics']['top1_exact']
        print(campaign.upper(),rec[campaign]['state'],rec[campaign]['recommendation'])
    # Historical 100-molecule Stage A full run can be inspected immediately,
    # but must NEVER be used as convergence evidence or as a verified matched-seed comparison.
    pilot=[r for r in raw if r['panel_id']=='stageA_disjoint_val100_pilot'
           and r['condition']=='synthetic_reference' and r['atom_order']=='shuffled'
           and r['guidance']==2 and r['n_molecules']==100]
    with (out/'exploratory_full100_learning_curve.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['campaign','epoch','global_step','n_molecules','top1_exact','oracle_top10',
                    'valid_fraction','first_tanimoto','model_label','seed_verified','CAUTION'])
        for r in sorted(pilot,key=lambda x:(x['campaign'],x['global_step'])):
            w.writerow([r['campaign'],r['epoch'],r['global_step'],r['n_molecules'],
                        r['metrics']['top1_exact'],r['metrics']['oracle_top10'],
                        r['metrics']['valid_fraction'],r['metrics']['first_tanimoto'],
                        r['model_in_csv'],r['inference_seed']>=0,
                        'PILOT ONLY; not valid for early stopping'])
    if pilot:
        print('EXPLORATORY_FULL100_RESULTS',len(pilot),
              'primary convergence evaluation remains separate')
    pairs=closest_pairs(groups.get('augmented',[]),groups.get('reference',[]),a.tolerance_steps)
    with (out/'primary_learning_curves.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['campaign','global_step','epoch','n_molecules','top1_exact','oracle_top5','oracle_top10','valid_fraction','first_tanimoto','best_tanimoto','panel_sha256'])
        for camp,seq in groups.items():
            for r in seq:
                w.writerow([camp,r['global_step'],r['epoch'],r['n_molecules']]+[r['metrics'][k] for k in FIELDS]+[r['panel_sha256'] or ''])
    with (out/'matched_step_comparisons.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['augmented_step','reference_step','step_difference','augmented_top1','reference_top1','delta_aug_minus_reference','panel_match','seed_match','molecule_count_match'])
        for x,y in pairs:
            same_panel=(x['panel_sha256'] and x['panel_sha256']==y['panel_sha256'])
            same_seed=(x['inference_seed']>=0 and x['inference_seed']==y['inference_seed'] and x['inference_steps']==y['inference_steps'])
            same_n=x['n_molecules']==y['n_molecules']
            same_sampling=(x['guidance']==y['guidance'] and x['n_candidates']==y['n_candidates'] and x['atom_order']==y['atom_order'])
            if not all((same_panel,same_seed,same_n,same_sampling)):
                print(f'WARNING unmatched protocol at global steps {x["global_step"]}, {y["global_step"]}; DO NOT infer augmentation effect')
                continue
            w.writerow([x['global_step'],y['global_step'],abs(x['global_step']-y['global_step']),x['metrics']['top1_exact'],y['metrics']['top1_exact'],
                round(x['metrics']['top1_exact']-y['metrics']['top1_exact'],6),bool(same_panel),same_seed,same_n])
    # Side-by-side robustness table: every recorded evaluation, not only primary.
    # Only a descriptive table; comparisons need matched steps, panel, seed and samples.
    with (out/'robustness_by_condition.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['campaign','global_step','epoch','panel_id','panel_sha256','condition','field_bin','variant_index','atom_order','guidance','n_candidates','n_molecules','top1_exact','top1_wilson95_low','top1_wilson95_high','oracle_top10','valid_fraction','first_tanimoto'])
        for r in sorted(raw,key=lambda x:(x['campaign'],x['global_step'],x['condition'])):
            ci=wilson95(r['metrics']['top1_exact'],r['n_molecules'])
            w.writerow([r['campaign'],r['global_step'],r['epoch'],r['panel_id'],r.get('panel_sha256'),r['condition'],r.get('field_bin'),r.get('variant_index'),r['atom_order'],r['guidance'],r['n_candidates'],r['n_molecules'],r['metrics']['top1_exact'],*(ci or [None,None]),r['metrics']['oracle_top10'],r['metrics']['valid_fraction'],r['metrics']['first_tanimoto']])
    overview={'created_at_utc':utc(),'source_records':str(log),'primary_filter':ev,
              'campaigns':rec,'matched_pairs':len(pairs),
              'exploratory_full100_rows':len(pilot),
              'limitations':['Wilson CI is an unpaired per-checkpoint interval; Summary metrics alone cannot yield molecule-level paired bootstrap confidence intervals.',
              'Stage A experimental label means synthetic reference spectra.',
              'Results from different checkpoint initialization histories do not isolate augmentation.',
              'No automatic stopping or DAG modification.']}
    atomicjson(out/'convergence_report.json',overview)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(9,5))
        plotted=False
        for campaign in ('augmented','reference'):
            seq=groups.get(campaign,[])
            if not seq:continue
            plotted=True
            ax.plot([r['global_step'] for r in seq],[100*r['metrics']['top1_exact'] for r in seq],marker='o',label=campaign)
        if plotted:
            ax.set(xlabel='Optimizer steps',ylabel='First-candidate exact graph recovery (%)',title='Frozen Stage A synthetic reference validation')
            ax.set_ylim(0,100);ax.grid(alpha=.2);ax.legend();fig.tight_layout()
            fig.savefig(out/'top1_learning_curve.png',dpi=170)
        else:print('PLOT_SKIPPED (no primary-panel measurements)')
        plt.close(fig)
    except ImportError:print('PLOT_SKIPPED (matplotlib not installed)')
    print('REPORT_WRITTEN',out)

def freeze_panel(a):
    try:import numpy as np
    except ImportError:raise RuntimeError('numpy required to freeze panel; use NMRbox venv')
    vals=np.load(a.validation_indices,allow_pickle=False)
    if vals.ndim!=1:raise ValueError('validation indices must be one-dimensional')
    if len(vals)<a.count:raise ValueError('requested count exceeds validation population')
    rng=np.random.default_rng(a.seed)
    chosen=np.sort(rng.choice(vals,size=a.count,replace=False))
    panel=[]
    for mol in chosen:
        # one always-reference and K deterministic distinct augmentations, independently sampled per molecule
        variants=[0]
        if a.aug_variants:
            variants += [int(x) for x in rng.choice(np.arange(1,11),size=a.aug_variants,replace=False)]
        for v in variants:panel.append({'molecule_id':int(mol),'variant_index':v,
            'condition':('synthetic_reference' if v==0 else 'augmented_synthetic'),
            'field_mhz':None})
    dest=Path(a.output).resolve()
    if dest.exists() and not a.force:raise RuntimeError(f'Panel already exists: {dest}; refusing overwrite')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=('molecule_id','variant_index','condition','field_mhz'))
        w.writeheader();w.writerows(panel)
    hashed=sha256(dest)
    manifest={'created_at_utc':utc(),'sha256':hashed,'csv':str(dest),
       'validation_indices':str(Path(a.validation_indices).resolve()),
       'validation_indices_sha256':sha256(a.validation_indices),
       'n_unique_molecules':len(chosen),'n_pairs':len(panel),
       'reference_pairs':len(chosen),'augmented_pairs':len(chosen)*a.aug_variants,
       'seed':a.seed,'variant_policy':'reference 0 plus fixed random distinct indices from 1..10',
       'field_policy':'unknown until verified per-variant acquisition metadata is provided',
       'important':'Frozen pair manifest only; Stage A evaluator must consume EXACT same molecule and variant IDs. Original Stage A val100 extraction is only 100 reference spectra.'}
    atomicjson(dest.with_suffix('.manifest.json'),manifest)
    print('FROZEN_PANEL_CREATED',dest,'SHA256',hashed,'PAIRS',len(panel))
    print('IMPORTANT: Stage A must explicitly consume this exact panel; a manifest alone is not proof of evaluator parity.')


def checkpoint_meta(a):
    try:import torch
    except ImportError:raise RuntimeError('PyTorch required to inspect ckpt; run with ChefNMR venv')
    p=Path(a.checkpoint).expanduser().resolve(strict=True)
    # NMRbox user checkpoints only; arbitrary untrusted pickles are not safe.
    obj=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
    print(json.dumps({'checkpoint':str(p),'epoch':obj.get('epoch'),
      'global_step':obj.get('global_step'),'keys':sorted(obj.keys()),
      'warning':'torch.load(weights_only=False) should only be used with trusted local checkpoints.'},indent=2))


def make_eval_job(a):
    """Generate an independent GPU HTCondor job using an explicit existing Stage-A adapter command.

    There is no secret hard-coded StageA CLI guess: operator supplies a smoke-tested command template
    whose placeholders are substituted by Python and executed in one separate Condor job.
    """
    p=Path(a.checkpoint).expanduser().resolve(strict=True)
    if not p.name.endswith('.ckpt'):raise ValueError('checkpoint must be .ckpt')
    if p.stat().st_size<a.min_checkpoint_mb*1024**2:raise ValueError('checkpoint undersized')
    adapter=Path(a.adapter).expanduser().resolve(strict=True)
    if not os.access(adapter,os.X_OK):raise RuntimeError('adapter must be executable')
    repo=Path(a.repo).expanduser().resolve(strict=True)
    out=Path(a.outdir).expanduser().resolve()
    if a.limit is not None and a.limit <= 0:raise ValueError('--limit must be >0')
    if a.dataset_dir and not Path(a.dataset_dir).expanduser().resolve().is_dir():
        raise ValueError(f'--dataset-dir does not exist: {a.dataset_dir}')
    if (a.dataset_dir is None) != (a.limit is None):
        raise ValueError('Give both --dataset-dir and --limit, or neither for legacy test')
    if out.exists():raise RuntimeError(f'{out} exists, avoiding duplicated inference: choose new --outdir')
    out.mkdir(parents=True)
    job={
        'checkpoint':str(p),'checkpoint_size_bytes':p.stat().st_size,
        'checkpoint_mtime_ns':p.stat().st_mtime_ns,
        'checkpoint_sha256':sha256(p) if a.hash_checkpoint else None,
        'adapter':str(adapter),'repo_root':str(repo),
        'adapter_config':str(Path(a.adapter_config).expanduser().resolve(strict=True)) if a.adapter_config else None,
        'model_label':a.model_label, 'condition_name':a.condition_name,
        'field_bin':a.field_bin, 'variant_index':a.variant_index,
        'monitor_config':str(Path(a.monitor_config).expanduser().resolve(strict=True)),
        'records_path':str(Path(a.records).expanduser().resolve()) if a.records else str((Path(a.monitor_config).expanduser().resolve().parent/'measurements.jsonl')),
        'outdir':str(out),'campaign':a.campaign,'panel_id':a.panel,
        'panel_sha256':a.panel_sha256,'global_step':a.step,'epoch':a.epoch,
        'expected_conditions':['synthetic_reference'],
        'n_inference_steps':a.diffusion_steps,'n_candidates':a.candidates,
        'guidance':a.guidance,'random_seed':a.seed,'atom_order':'shuffled',
        'created_at_utc':utc(),
        'dataset_dir':str(Path(a.dataset_dir).expanduser().resolve(strict=True)) if a.dataset_dir else None,
        'dataset_name':a.dataset_name, 'limit':a.limit,
        'warning':'Validate Stage A seed wrapper repeatability. A synthetic-reference Stage A dataset is not experimental NMR.'
    }
    atomicjson(out/'job.json',job)
    # Use execve-safe argv; avoid user-supplied bash interpolation.
    launcher=out/'execute.sh'
    launcher.write_text('''#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${1:?repo required}"
exec "${2:?adapter required}" "${3:?job manifest required}"
''')
    launcher.chmod(0o750)
    lines=[
      'universe = vanilla','executable = '+str(launcher),
      'arguments = '+str(repo)+' '+str(adapter)+' '+str(out/'job.json'),
      'initialdir = '+str(repo),'request_gpus = 1',
      'request_cpus = '+str(a.cpus),'request_memory = '+str(a.memory_mb)+'MB',
      'request_disk = '+str(a.disk_gb)+'GB',
      '+MaxRuntime = '+str(a.runtime_seconds),
      'output = '+str(out/'condor.out'),'error = '+str(out/'condor.err'),
      'log = '+str(out/'condor.log'),
      'getenv = true','queue 1',
    ]
    (out/'eval.sub').write_text('\n'.join(lines)+'\n')
    print('EVAL_JOB_GENERATED',out)
    print('Do not run a GPU evaluation on the login node. Inspect the job manifest and Condor dry-run first.')
    print('Then:',f'  condor_submit -dry-run /tmp/eval_check.ad {out/"eval.sub"}')
    print('  condor_submit',out/'eval.sub')


def plan(a):
    cfg=loadcfg(a.config)
    state=Path(a.inventory).resolve() if a.inventory else Path(a.config).resolve().parent/'inventory.json'
    if not state.exists():raise ValueError('Inventory missing; run monitor.py scan first')
    inv=readjson(state)
    log=Path(a.records).resolve() if a.records else Path(a.config).resolve().parent/'measurements.jsonl'
    records=metrics_from_log(log)
    completed={(r['campaign'],r['global_step'],r['panel_id']) for r in records}
    proposals=[]
    for label,c in inv['campaigns'].items():
        # Only segment-final full checkpoints with result.json: training must have exited
        # successfully, so step+epoch metadata cannot be assigned to an in-progress file.
        ckpts=sorted([r for r in c['checkpoints'] if r['kind']=='segment_final'
              and r['complete_segment'] and r['global_step'] is not None],
              key=lambda r:r['global_step'],reverse=True)
        last_eval=max((r['global_step'] for r in records if r['campaign']==label
                       and r['panel_id']==a.panel),default=0)
        options=[x for x in ckpts if (label,x['global_step'],a.panel) not in completed
                and x['global_step']>last_eval+a.minimum_step_gap]
        if options:
            ckp=options[-1] if a.oldest_first else options[0]
            rec={'campaign':label,'global_step':ckp['global_step'],
                 'epoch':ckp['epoch'],'checkpoint':ckp['path'],'panel':a.panel,
                 'note':'EVALUATION_PROPOSAL_ONLY; no Condor job submitted'}
            proposals.append(rec)
            print('PROPOSE',json.dumps(rec,sort_keys=True))
        else:
            print('NO_NEW_SEGMENT_FINAL_EVALUATION',label)
    out=Path(a.out).resolve() if a.out else Path(a.config).resolve().parent/'evaluation_proposals.json'
    atomicjson(out,{'created_at_utc':utc(),'proposals':proposals})
    print('PROPOSALS_WRITTEN',out)

def tick(a):
    # Convenience command for user-managed cron or a foreground loop.
    from types import SimpleNamespace
    scan_cmd(SimpleNamespace(config=a.config,out=None,stable_seconds=300,min_mb=100,last=2))
    report(SimpleNamespace(config=a.config,records=None,output=None,tolerance_steps=a.tolerance_steps))
    print('MONITOR_TICK_PASS',utc())


def watch_cmd(a):
    if a.interval<60:raise ValueError('Polling interval must be >=60 seconds')
    i=0
    try:
        while a.iterations==0 or i<a.iterations:
            tick(a);i+=1
            if a.iterations==0 or i<a.iterations:time.sleep(a.interval)
    except KeyboardInterrupt:
        print('MONITOR_WATCH_INTERRUPTED_SAFELY')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='cmd',required=True)
    p=subs.add_parser('init');p.add_argument('--repo',default=str(Path.home()/'spec2mol-chefnmr'));p.add_argument('--output',default='shared_monitor/config.json');p.add_argument('--force',action='store_true');p.set_defaults(fn=init_cmd)
    p=subs.add_parser('scan');p.add_argument('--config',default='shared_monitor/config.json');p.add_argument('--out');p.add_argument('--stable-seconds',type=int,default=300);p.add_argument('--min-mb',type=int,default=100);p.add_argument('--last',type=int,default=8);p.set_defaults(fn=scan_cmd)
    p=subs.add_parser('ingest');p.add_argument('--config',default='shared_monitor/config.json');p.add_argument('--out');p.add_argument('--campaign',choices=('augmented','reference'),required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--global-step',dest='step',required=True,type=int);p.add_argument('--epoch',type=int)
    p.add_argument('--panel',required=True);p.add_argument('--panel-sha256');p.add_argument('--guidance',type=float,required=True)
    p.add_argument('--n-candidates',dest='candidates',type=int,default=10);p.add_argument('--seed',type=int,default=20261104)
    p.add_argument('--diffusion-steps',type=int,default=50);p.add_argument('--model-label',required=True);p.add_argument('--only-condition');p.add_argument('--only-atom-order')
    p.add_argument('--n-molecules-override',type=int);p.add_argument('--condition-name');p.add_argument('--field-bin');p.add_argument('--variant-index',type=int);p.add_argument('csv_files',nargs='+');p.set_defaults(fn=import_stage_a)
    p=subs.add_parser('report');p.add_argument('--config',default='shared_monitor/config.json');p.add_argument('--records');p.add_argument('--output');p.add_argument('--tolerance-steps',type=int,default=30000);p.set_defaults(fn=report)
    p=subs.add_parser('plan');p.add_argument('--config',default='shared_monitor/config.json');p.add_argument('--inventory');p.add_argument('--records');p.add_argument('--out');p.add_argument('--panel',default='shared_synthetic_reference_v1');p.add_argument('--minimum-step-gap',type=int,default=200000);p.add_argument('--oldest-first',action='store_true');p.set_defaults(fn=plan)
    p=subs.add_parser('tick');p.add_argument('--config',default='shared_monitor/config.json');p.add_argument('--tolerance-steps',type=int,default=30000);p.set_defaults(fn=tick)
    p=subs.add_parser('watch');p.add_argument('--config',default='shared_monitor/config.json');p.add_argument('--interval',type=int,default=900);p.add_argument('--iterations',type=int,default=0);p.add_argument('--tolerance-steps',type=int,default=30000);p.set_defaults(fn=watch_cmd)
    p=subs.add_parser('freeze-panel');p.add_argument('--validation-indices',type=Path,required=True);p.add_argument('--count',type=int,default=500);p.add_argument('--aug-variants',type=int,default=3);p.add_argument('--seed',type=int,default=20261104);p.add_argument('--output',type=Path,required=True);p.add_argument('--force',action='store_true');p.set_defaults(fn=freeze_panel)
    p=subs.add_parser('checkpoint-meta');p.add_argument('checkpoint');p.set_defaults(fn=checkpoint_meta)
    p=subs.add_parser('make-eval-job');p.add_argument('--repo',required=True);p.add_argument('--adapter',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--outdir',required=True);p.add_argument('--campaign',choices=('augmented','reference'),required=True)
    p.add_argument('--panel',required=True);p.add_argument('--panel-sha256');p.add_argument('--global-step',dest='step',type=int,required=True);p.add_argument('--epoch',type=int)
    p.add_argument('--guidance',type=float,default=2);p.add_argument('--n-candidates',dest='candidates',type=int,default=10);p.add_argument('--diffusion-steps',type=int,default=50);p.add_argument('--seed',type=int,default=20261104)
    p.add_argument('--cpus',type=int,default=4);p.add_argument('--memory-mb',type=int,default=16384);p.add_argument('--disk-gb',type=int,default=50);p.add_argument('--runtime-seconds',type=int,default=21600);p.add_argument('--min-checkpoint-mb',type=int,default=100)
    p.add_argument('--hash-checkpoint',action='store_true');p.add_argument('--adapter-config');p.add_argument('--dataset-dir');p.add_argument('--dataset-name',default='stageA_monitor');p.add_argument('--limit',type=int);p.add_argument('--model-label',required=True);p.add_argument('--condition-name');p.add_argument('--field-bin');p.add_argument('--variant-index',type=int);p.add_argument('--monitor-config',default='shared_monitor/config.json');p.add_argument('--records');p.set_defaults(fn=make_eval_job)
    a=parser.parse_args()
    try:a.fn(a)
    except (RuntimeError,ValueError,OSError,AssertionError,KeyError) as ex:
        print(f'ERROR: {type(ex).__name__}: {ex}',file=sys.stderr);sys.exit(2)
if __name__=='__main__':main()
