#!/usr/bin/env python3
"""Read validated C1-Cn input_manifest.csv; CPU-only structural diversity audit."""
import argparse, hashlib, json, os, re, sys
from pathlib import Path
from functools import lru_cache
from itertools import combinations
from datetime import datetime, timezone
from collections import Counter
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='2'
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

DS={'bmrb100':79,'specteach':213}; ARMS=['augmented','reference']; MODES=['experimental','zero']; CFG=[0,1,2]
METRICS=['unique_valid','valid_count','duplicate_fraction_valid','pairwise_tanimoto','effective_unique_valid','target_hits','top1','oracle10','additional_recovery','valid_fraction']
UNITS={m:('fraction' if m in ('duplicate_fraction_valid','top1','oracle10','additional_recovery','valid_fraction') else 'similarity' if m=='pairwise_tanimoto' else 'count') for m in METRICS}
FPG=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)

def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
@lru_cache(maxsize=100000)
def structure(s):
    m=Chem.MolFromSmiles(s)
    if m is None or m.GetNumAtoms()==0: raise ValueError(f'Valid-full candidate cannot be parsed: {s!r}')
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m,canonical=True,isomericSmiles=False), FPG.GetFingerprint(m)

def molecule(g):
    g=g.sort_values('candidate')
    check(g.candidate.tolist()==list(range(1,11)), 'Expected exactly candidate ranks 1..10')
    v=g.valid_full.to_numpy(); hit=g.exact_graph_match.to_numpy()
    valid=g.loc[g.valid_full==1,'predicted_smiles'].tolist()
    check(all(s.strip() for s in valid),'Empty SMILES marked valid_full=1')
    entries=[structure(s) for s in valid]; counts=Counter(x[0] for x in entries); n=len(entries); u=len(counts)
    # Compare all valid sampled pairs, including repetitions; do not use target-vs-prediction similarity.
    sim=[DataStructs.TanimotoSimilarity(a[1],b[1]) for a,b in combinations(entries,2)]
    probs=np.array(list(counts.values()),float)/n if n else np.array([])
    eff=float(np.exp(-np.sum(probs*np.log(probs)))) if n else 0.
    return dict(unique_valid=u,valid_count=n,duplicate_fraction_valid=(n-u)/n if n else np.nan,
                pairwise_tanimoto=float(np.mean(sim)) if sim else np.nan,effective_unique_valid=eff,
                target_hits=int(hit.sum()),top1=int(hit[0]),oracle10=int(hit.max()),
                additional_recovery=int(hit.max()-hit[0]),valid_fraction=float(v.mean()),oracle5=int(hit[:5].max()))

def read_inputs(args):
    base=args.input.resolve(); mf=base/'input_manifest.csv'; a=pd.read_csv(mf,dtype=str,keep_default_na=False)
    col='path' if 'path' in a else 'predictions'; check(col in a,'No source path column in manifest')
    a['cfg']=a.cfg.astype(int); check(not a.duplicated(['stage','dataset','cfg','model']).any(),'Duplicate source configuration')
    stages=sorted(a.stage.unique(),key=lambda s:int(s[1:])); check(stages==[f'C{i}' for i in range(1,len(stages)+1)],'Noncontiguous stages')
    check(not args.require_stage or args.require_stage in stages,'Required stage missing')
    expected={(s,d,c,m) for s in stages for d in DS for c in CFG for m in ARMS}
    check(set(a[['stage','dataset','cfg','model']].itertuples(index=False,name=None))==expected,'Incomplete/unexpected source grid')
    rows=[]; inputs=[]; identities={}; seeds={}; mismatches=0
    for r in a.itertuples(index=False):
        p=Path(getattr(r,col)); p=p if p.is_absolute() else args.root/p
        if not p.is_file() and 'logs' in p.parts: p=args.root/Path(*p.parts[p.parts.index('logs'):])
        check(p.is_file(),f'Missing candidate source: {p}')
        digest=sha(p); check(digest==r.sha256,f'Source checksum mismatch: {p}')
        x=pd.read_csv(p,dtype=str,keep_default_na=False)
        needed={'molecule_id','condition','candidate','valid_full','exact_graph_match','predicted_smiles','target_canonical','seed','dataset','guidance','steps','atom_order'}
        check(needed<=set(x),f'Missing columns {needed-set(x)} in {p}')
        for c in ['candidate','valid_full','exact_graph_match','steps','guidance']: x[c]=pd.to_numeric(x[c],errors='raise')
        check(set(x.dataset)=={r.dataset} and set(x.guidance)=={r.cfg} and set(x.steps)=={50} and set(x.atom_order)=={'shuffled'},f'Protocol mismatch: {p}')
        check(set(x.condition)==set(MODES) and set(x.valid_full)<= {0,1} and set(x.exact_graph_match)<= {0,1},f'Invalid flags/conditions: {p}')
        n=DS[r.dataset] if not args.test_n else int(r.n_molecules)
        check(len(x)==n*20 and x.molecule_id.nunique()==n and not x.duplicated(['condition','molecule_id','candidate']).any(),f'Incomplete candidates: {p}')
        for mode,z in x.groupby('condition'):
            ids={}
            for mid,g in z.groupby('molecule_id'):
                targets=set(g.target_canonical); check(len(targets)==1 and '' not in targets,f'Target mismatch: {p} {mid}'); ids[mid]=next(iter(targets))
                ss=set(g.seed); check(len(ss)==1 and '' not in ss,f'Seed mismatch within candidate set: {p} {mid}')
                sk=(r.dataset,mid); sv=next(iter(ss))
                if sk in seeds and seeds[sk]!=sv: mismatches+=1
                seeds.setdefault(sk,sv)
                try: vals=molecule(g)
                except Exception as e: raise ValueError(f'{p}, {mid}, {mode}: {e}') from e
                rows.append(dict(stage=r.stage,dataset=r.dataset,cfg=r.cfg,model=r.model,mode=mode,molecule_id=mid,**vals))
            check(len(ids)==n,f'Condition coverage mismatch: {p} {mode}')
            check(r.dataset not in identities or identities[r.dataset]==ids,f'Molecule identities differ: {p} {mode}')
            identities.setdefault(r.dataset,ids)
        inputs.append(dict(stage=r.stage,dataset=r.dataset,cfg=r.cfg,model=r.model,path=str(p),sha256=digest,rows=len(x)))
        print(f'PASS {r.stage} {r.dataset} {r.model} CFG{r.cfg}',flush=True)
    if mismatches: print(f'WARNING: {mismatches} candidate sets differ from first recorded per-molecule seed; paired inference is molecule-paired, not necessarily common-random-number paired.',file=sys.stderr)
    data=pd.DataFrame(rows)
    # Exact recovery and valid fraction must reproduce the already accepted analysis.
    ref=pd.read_csv(base/'absolute_metrics.csv'); keys=['stage','dataset','cfg','model','mode','metric']
    obs=data.groupby(keys[:-1])[['top1','oracle5','oracle10','valid_fraction']].mean().stack().rename('reconstructed').reset_index().rename(columns={'level_5':'metric'})
    obs.columns=keys+['reconstructed']; ref=ref[ref.metric.isin(['top1','oracle5','oracle10','valid_fraction'])]
    comp=obs.merge(ref[keys+['mean']],on=keys,validate='one_to_one'); check(len(comp)==len(obs)==len(ref),'Missing absolute-metrics parity records')
    check(np.max(abs(comp.reconstructed-comp['mean']))<=2e-6,'Absolute metric parity failure')
    print(f'PARITY PASS: {len(comp)} recovery/validity aggregates',flush=True)
    return data,pd.DataFrame(inputs),stages,mismatches

def bootstrap(x,B,seed,alpha=.05):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]; n=len(x)
    if not n: return n,np.nan,np.nan,np.nan,np.nan,np.nan
    rng=np.random.default_rng(seed); b=np.concatenate([x[rng.integers(n,size=(min(1000,B-i),n))].mean(axis=1) for i in range(0,B,1000)])
    lo,hi=np.quantile(b,[.025,.975]); adj=np.quantile(b,[alpha/2,1-alpha/2]); return n,float(x.mean()),lo,hi,*adj

def stats(data,stages,B,seed):
    group=['stage','dataset','model','mode','cfg']; summary=[]; contrasts=[]; interactions=[]; family=4*len(stages)
    for key,g in data.groupby(group):
        g=g.sort_values('molecule_id'); base=dict(zip(group,key))
        for metric in METRICS:
            n,m,l,h,_,_=bootstrap(g[metric],B,seed)
            summary.append(dict(**base,metric=metric,unit=UNITS[metric],n_total=len(g),n_defined=n,mean=m,ci95_low=l,ci95_high=h))
    for key,g in data.groupby(group[:-1]):
        base=dict(zip(group[:-1],key))
        for metric in METRICS:
            w=g.pivot(index='molecule_id',columns='cfg',values=metric).sort_index()
            for a,b in [(0,1),(0,2),(1,2)]:
                designated=metric=='unique_valid' and base['mode']=='experimental' and (a,b)==(0,2)
                n,m,l,h,al,ah=bootstrap(w[b]-w[a],B,seed,.05/family if designated else .05)
                contrasts.append(dict(**base,metric=metric,unit=UNITS[metric],cfg_from=a,cfg_to=b,n_total=len(w),n_paired=n,delta=m,ci95_low=l,ci95_high=h,
                    designated_family=designated,bonferroni_low=al if designated else np.nan,bonferroni_high=ah if designated else np.nan))
    for key,g in data.groupby(['stage','dataset','mode']):
        base=dict(zip(['stage','dataset','mode'],key))
        for metric in METRICS:
            w=g.pivot(index='molecule_id',columns=['model','cfg'],values=metric).sort_index()
            for a,b in [(0,1),(0,2),(1,2)]:
                v=(w['augmented',b]-w['augmented',a])-(w['reference',b]-w['reference',a]); n,m,l,h,_,_=bootstrap(v,B,seed)
                interactions.append(dict(**base,metric=metric,unit=UNITS[metric],cfg_from=a,cfg_to=b,n_total=len(w),n_paired=n,delta=m,ci95_low=l,ci95_high=h))
    return pd.DataFrame(summary),pd.DataFrame(contrasts),pd.DataFrame(interactions)

def plot(summary,contrasts,stages,out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    colors={'augmented':'#087E8B','reference':'#29323C'}; titles={'unique_valid':'Unique valid structures / 10','pairwise_tanimoto':'Mean valid-pair Tanimoto','duplicate_fraction_valid':'Duplicate fraction among valid','top1':'Top-1 recovery','oracle10':'Oracle Top-10 recovery','valid_fraction':'Valid candidate fraction'}
    def save(fig,name):
        for ext in ('pdf','svg','png'): fig.savefig(out/f'{name}.{ext}',dpi=220,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    latest=stages[-1]
    for mode in MODES:
        for mets,tag in [(['unique_valid','pairwise_tanimoto','duplicate_fraction_valid'],'diversity'),(['top1','oracle10','valid_fraction'],'recovery')]:
            fig,axes=plt.subplots(2,3,figsize=(13,6.8),sharex=True)
            for i,ds in enumerate(DS):
                for j,metric in enumerate(mets):
                    ax=axes[i,j]; sub=summary[(summary.stage==latest)&(summary.dataset==ds)&(summary['mode']==mode)&(summary.metric==metric)]
                    for arm in ARMS:
                        z=sub[sub.model==arm].sort_values('cfg'); y=z['mean'].to_numpy(); low=z.ci95_low.to_numpy(); high=z.ci95_high.to_numpy()
                        ax.errorbar(z.cfg,y,yerr=[np.maximum(y-low,0),np.maximum(high-y,0)],color=colors[arm],marker='o',mfc=colors[arm] if arm=='augmented' else 'white',ls='-' if arm=='augmented' else '--',capsize=3,label=arm)
                    ax.set_title(titles[metric]); ax.set_xticks(CFG); ax.grid(axis='y',alpha=.2); ax.set_xlabel('CFG'); ax.set_ylabel(('BMRB100' if ds=='bmrb100' else 'SpecTeach') if j==0 else '')
                    if metric=='unique_valid': ax.set_ylim(0,10)
                    else: ax.set_ylim(0,1)
            h,l=axes[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.93),ncol=2,frameon=False); fig.suptitle(f'{latest} | {tag.capitalize()} by guidance · {mode}',fontweight='bold'); fig.tight_layout(rect=(0,0,1,.88)); save(fig,f'{tag}_{latest}_{mode}')
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for i,ds in enumerate(DS):
        for j,metric in enumerate(['unique_valid','pairwise_tanimoto']):
            ax=axes[i,j]
            for arm in ARMS:
                z=contrasts[(contrasts.dataset==ds)&(contrasts.model==arm)&(contrasts['mode']=='experimental')&(contrasts.metric==metric)&(contrasts.cfg_from==0)&(contrasts.cfg_to==2)].set_index('stage').loc[stages]
                y=z.delta.to_numpy(); ax.errorbar(range(len(stages)),y,yerr=[np.maximum(y-z.ci95_low.to_numpy(),0),np.maximum(z.ci95_high.to_numpy()-y,0)],color=colors[arm],marker='o',mfc=colors[arm] if arm=='augmented' else 'white',ls='-' if arm=='augmented' else '--',capsize=3,label=arm)
            ax.axhline(0,color='#777777',lw=1); ax.grid(axis='y',alpha=.2); ax.set_title(f'{ds} · {titles[metric]}'); ax.set_ylabel('CFG2 − CFG0'); ax.set_xticks(range(len(stages)),stages,rotation=30 if len(stages)>10 else 0)
    h,l=axes[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.93),ncol=2,frameon=False); fig.suptitle('Guidance effect on candidate diversity across training',fontweight='bold'); fig.tight_layout(rect=(0,0,1,.88)); save(fig,'diversity_guidance_progression')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,required=True); p.add_argument('--root',type=Path,default=Path('.')); p.add_argument('--out',type=Path,required=True); p.add_argument('--require-stage'); p.add_argument('--bootstrap',type=int,default=20000); p.add_argument('--seed',type=int,default=20261201); p.add_argument('--no-figures',action='store_true'); p.add_argument('--test-n',action='store_true',help='Synthetic tests only'); a=p.parse_args(); check(a.bootstrap>=1000,'Need at least 1000 resamples'); check(not a.out.exists() or not any(a.out.iterdir()),'Output exists and is not empty')
    data,manifest,stages,mismatch=read_inputs(a); summary,contrasts,interactions=stats(data,stages,a.bootstrap,a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    for name,table in [('per_molecule_diversity',data),('diversity_summary',summary),('guidance_contrasts',contrasts),('augmentation_guidance_interactions',interactions),('input_manifest',manifest)]: table.to_csv(a.out/f'{name}.csv',index=False)
    if not a.no_figures: plot(summary,contrasts,stages,a.out)
    meta=dict(stages=stages,created_utc=datetime.now(timezone.utc).isoformat(),source_manifest_sha256=sha(a.input/'input_manifest.csv'),source_absolute_metrics_sha256=sha(a.input/'absolute_metrics.csv'),script_sha256=sha(Path(__file__)),rdkit_version=rdBase.rdkitVersion,bootstrap=a.bootstrap,seed=a.seed,seed_mismatch_count=mismatch,designated_family_size=4*len(stages),synthetic_test=a.test_n,
        notes=['Exploratory, post hoc analysis; designated family: supplied-spectrum unique-valid count CFG2 minus CFG0 across all stages, both datasets and arms; Bonferroni percentile intervals. Other intervals pointwise.', 'Count valid full structures only; canonical SMILES without stereochemistry; no fragment substitution. Duplicate fraction (valid count - unique valid count)/valid count; undefined if no valid candidates.', 'Pairwise Tanimoto uses all sampled valid pairs including duplicates, Morgan radius 2, 2048 bits, no chirality; undefined below two valid candidates. Paired contrasts exclude only undefined pairs; see n_paired.', 'Bootstrap unit molecule, not candidate or training replicate. Each contrast uses common molecule draws for compared outcomes; undefined outcomes complete-case. No causal mechanism established.'])
    (a.out/'analysis_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    view=summary[(summary.stage==stages[-1])&(summary['mode']=='experimental')&summary.metric.isin(['unique_valid','pairwise_tanimoto','duplicate_fraction_valid','valid_count','target_hits','top1','oracle10'])].pivot(index=['dataset','model','cfg'],columns='metric',values='mean')
    print('\nLATEST STAGE: '+stages[-1]); print(view.round(4).to_string()); print('\nCFG2 MINUS CFG0: UNIQUE VALID, SUPPLIED SPECTRA'); print(contrasts[(contrasts.stage==stages[-1])&contrasts.designated_family][['dataset','model','n_paired','delta','ci95_low','ci95_high','bonferroni_low','bonferroni_high']].round(4).to_string(index=False)); print(f'PASS: {len(stages)} stages; {len(data)} molecule-condition records; output {a.out}')
if __name__=='__main__':
    try: main()
    except Exception as e: sys.exit(f'FAIL: {e}')
