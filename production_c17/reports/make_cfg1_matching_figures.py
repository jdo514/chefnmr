#!/usr/bin/env python3
"""Reproduce ChefNMR C1/C2 six-panel reference-style figures for CFG=1.

Input: completed run outputs on indium; NO GPU is required.
  python make_cfg1_matching_figures.py --root ~/spec2mol-chefnmr \
    --out ~/spec2mol-chefnmr/reports/cfg1_figures

Will FAIL (rather than synthesize values) if any of the 8 summary.csv files or
one of the 6 reported metrics is missing. The --preview flag instead uses only
Top-1/Oracle10 values explicitly confirmed in the chat; these are labelled
as two-metric previews and never presented as six-metric figures.
"""
from __future__ import annotations
import argparse,csv,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

TEAL='#087E8B'; DARK='#29323C'; CONNECT='#A9B3BB'; GRID='#E5EAED'; MUTED='#647078'; WHITE='#FFFFFF'; ORANGE='#B86128'
ROOT_DIRS={'C1':'aug723_ref728_cfg1_added_20261110','C2':'aug1406_ref1423_cfg1_added_20261110'}
N={'bmrb100':79,'specteach':213}
METRICS=[('top1_exact','Top-1 exact structure match'),('oracle_top10','Oracle Top-10 coverage'),('oracle_top5','Oracle Top-5 coverage'),('first_tanimoto','First-candidate Tanimoto similarity'),('best_tanimoto','Best-of-10 Tanimoto similarity'),('valid_fraction','Chemically valid generated candidates')]
CHECKPOINT={'C1':{'augmented':(723,741888),'reference':(728,725089)},'C2':{'augmented':(1406,1422156),'reference':(1423,1417756)}}
# These are *rounded* values exactly as pasted in the conversation; only used in explicit preview mode.
PREVIEW={
('C1','bmrb100','augmented'):(.342,.544),('C1','bmrb100','reference'):(.177,.380),
('C1','specteach','augmented'):(.700,.869),('C1','specteach','reference'):(.531,.690),
('C2','bmrb100','augmented'):(.380,.544),('C2','bmrb100','reference'):(.215,.418),
('C2','specteach','augmented'):(.704,.854),('C2','specteach','reference'):(.531,.685),
}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11.2,'axes.titlesize':14.3,'axes.titleweight':'bold','axes.labelsize':12,'ytick.labelsize':11.5,'figure.facecolor':WHITE,'axes.facecolor':WHITE,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':WHITE,'axes.spines.top':False,'axes.spines.right':False})

def load(root,preview=False):
    vals={}
    for cp,directory in ROOT_DIRS.items():
      for ds in N:
       for model in ('augmented','reference'):
        if preview:
            top,oracle=PREVIEW[cp,ds,model]
            vals[cp,ds,model]={'top1_exact':round(top*N[ds])/N[ds],'oracle_top10':round(oracle*N[ds])/N[ds]}
            continue
        path=root/'logs'/'experimental_comparisons'/directory/'results'/f'{ds}_{model}_cfg1'/'summary.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Missing original CFG=1 source summary: {path}\nRun this on indium, where the completed evaluation outputs reside.')
        with path.open(newline='') as f:rows=list(csv.DictReader(f))
        matches=[r for r in rows if r.get('condition')=='experimental' and r.get('atom_order')=='shuffled']
        if len(matches)!=1:raise ValueError(f'{path}: expected one supplied-spectrum/shuffled row; found {len(matches)}')
        r=matches[0]
        if int(r['n_molecules'])!=N[ds]:raise ValueError(f'{path}: unexpected molecule count')
        metrics={}
        for metric,_ in METRICS:
            col='valid_candidate_fraction' if metric=='valid_fraction' and 'valid_fraction' not in r else metric
            if col not in r:raise ValueError(f'{path}: missing metric {col}')
            x=float(r[col])
            if not math.isfinite(x) or not 0<=x<=1:raise ValueError(f'{path}: invalid {col}={x}')
            metrics[metric]=x
        # Audit against the aggregate values supplied directly in the conversation.
        for k,rounded in zip(('top1_exact','oracle_top10'),PREVIEW[cp,ds,model]):
            if abs(metrics[k]-rounded)>.0011:raise ValueError(f'{path}: {k}={metrics[k]} conflicts with confirmed result {rounded}')
        if metrics['top1_exact']>metrics['oracle_top5']+1e-9 or metrics['oracle_top5']>metrics['oracle_top10']+1e-9:
            raise ValueError(f'{path}: Top-1 / Oracle5 / Oracle10 inconsistent')
        vals[cp,ds,model]=metrics
        print('VERIFIED',cp,ds,model,':',path)
    return vals

def panel(ax,entries,title,letter,metric,legend_kind):
    # Entries: (label, first_value, second_value); values in 0-1.
    ys=[3.20,2.24,.70,-.26] if len(entries)==4 else [2.24,.70]
    for y,(label,a,b) in zip(ys,entries):
        a*=100;b*=100;delta=b-a;near=abs(delta)<2.4
        ya=y+.065 if near else y;yb=y-.065 if near else y
        ax.plot([a,b],[ya,yb],color=CONNECT,lw=3,zorder=2,solid_capstyle='round')
        ax.scatter([a],[ya],s=110,facecolors=WHITE,edgecolors=DARK,lw=2,zorder=4)
        ax.scatter([b],[yb],s=110,facecolors=TEAL,edgecolors=TEAL,lw=0,zorder=5)
        unit='pts' if 'tanimoto' in metric else 'pp'
        ax.annotate(f'{delta:+.1f} {unit}',(max(a,b),y),xytext=(8,0),textcoords='offset points',ha='left',va='center',fontsize=10.5,fontweight='bold',color=TEAL if delta>1e-8 else DARK if delta<-1e-8 else MUTED,clip_on=False)
    ax.axhline(1.46 if len(entries)==4 else 1.46,color=GRID,lw=1.2)
    ax.set_xlim(0,123);ax.set_ylim((-.85,3.84) if len(entries)==4 else (.0,2.9))
    ax.set_yticks(ys,[e[0] for e in entries]);ax.xaxis.set_major_locator(FixedLocator([0,20,40,60,80,100]));ax.grid(axis='x',color=GRID,lw=1.05);ax.set_axisbelow(True)
    for side in ('top','right','left'):ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#D0D9DE');ax.tick_params(axis='both',length=0,pad=7,colors=DARK)
    ax.set_title(f'{letter}   {title}',loc='left',pad=22,fontsize=14.3,color='#000000')
    ax.set_xlabel('Mean Tanimoto similarity (×100)' if 'tanimoto' in metric else 'Performance (%)',labelpad=14,color='#15181A')

def make(vals,out,kind,cp=None,model=None,preview=False):
    metrics=METRICS[:2] if preview else METRICS
    rows=1 if preview else 3
    fig,axes=plt.subplots(rows,2,figsize=(17.4,8.2 if preview else 15.4))
    fig.subplots_adjust(left=.18,right=.965,bottom=.19 if preview else .088,top=.74 if preview else .863,wspace=.55,hspace=.77)
    for i,(ax,(key,name)) in enumerate(zip(axes.flat,metrics)):
        if kind=='comparison':
            entries=[(ds.upper() if ds=='bmrb100' else 'SpecTeach',vals[cp,ds,'reference'][key],vals[cp,ds,'augmented'][key]) for ds in N]
        else:
            entries=[(ds.upper() if ds=='bmrb100' else 'SpecTeach',vals['C1',ds,model][key],vals['C2',ds,model][key]) for ds in N]
        panel(ax,entries,name,chr(65+i),key,kind)
    if kind=='comparison':
        label=f'{cp}: reference-only vs augmented training'
        context=f'CFG 1   |   Reference epoch {CHECKPOINT[cp]["reference"][0]} ({CHECKPOINT[cp]["reference"][1]:,} steps)   ·   Augmented epoch {CHECKPOINT[cp]["augmented"][0]} ({CHECKPOINT[cp]["augmented"][1]:,} steps)'
        legend_labels=('Reference-only','Augmented')
        stem=f'Fig_{cp}_CFG1_Reference_vs_Augmented_{"Top1_Oracle10_PREVIEW" if preview else "all6"}'
        delta='Augmented − reference-only'
    else:
        label=f'{"Reference-only" if model=="reference" else "Augmented"} training | C1 to C2'
        context=f'CFG 1   |   C1 epoch {CHECKPOINT["C1"][model][0]} ({CHECKPOINT["C1"][model][1]:,} steps)  →  C2 epoch {CHECKPOINT["C2"][model][0]} ({CHECKPOINT["C2"][model][1]:,} steps)'
        legend_labels=('C1 (earlier checkpoint)','C2 (later checkpoint)')
        stem=f'Fig_{model.title()}_CFG1_C1_vs_C2_{"Top1_Oracle10_PREVIEW" if preview else "all6"}'
        delta='C2 − C1'
    fig.suptitle(label,x=.058,y=.99,ha='left',fontsize=20.3,fontweight='bold',color=DARK)
    fig.text(.058,.912,context,fontsize=11.5,color=DARK)
    fig.text(.058,.867,'Supplied NMR spectra   |   BMRB100: experimental (n=79)   ·   SpecTeach: synthetic (n=213)',fontsize=11.3,color=MUTED)
    handles=[Line2D([],[],marker='o',linestyle='none',markerfacecolor=WHITE,markeredgecolor=DARK,markeredgewidth=2,markersize=10,label=legend_labels[0]),Line2D([],[],marker='o',linestyle='none',markerfacecolor=TEAL,markeredgecolor=TEAL,markersize=10,label=legend_labels[1])]
    fig.legend(handles=handles,ncol=2,loc='upper right',bbox_to_anchor=(.969,.965),frameon=False,columnspacing=2.5,handletextpad=.9,fontsize=12)
    fig.text(.058,.079 if preview else .037,f'Signed labels: {delta}. Accuracy and validity in percentage points; Tanimoto multiplied by 100 (score points).',fontsize=9.05,color=MUTED)
    fig.text(.058,.050 if preview else .021,('PREVIEW: Top-1 and Oracle Top-10 only; counts inferred from the reported results and molecule totals.' if preview else '10 candidates; 50 diffusion steps; shuffled atom order. Descriptive differences, not tests of significance.'),fontsize=9.05,color=MUTED)
    for ext in ('pdf','png','svg'):fig.savefig(out/f'{stem}.{ext}',dpi=190,facecolor=WHITE)
    plt.close(fig);print('CREATED',out/f'{stem}.pdf')

def save_csv(vals,out,preview):
    with (out/('CFG1_source_top1_oracle10_preview.csv' if preview else 'CFG1_all6_source_data.csv')).open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['checkpoint','dataset','model','cfg','n_molecules','metric','value','source'])
        for (cp,ds,model),metrics in sorted(vals.items()):
            for key,value in metrics.items():wr.writerow([cp,ds,model,1,N[ds],key,value,'integer counts uniquely inferred from rounded conversation summary' if preview else 'original evaluation summary.csv'])

def latex(out,preview):
    suffix='Top1_Oracle10_PREVIEW' if preview else 'all6'
    lines=['% Add \\usepackage{graphicx} to your preamble.','% Move PDF figures to your Overleaf figures/ folder.','% Supplied spectra only; CFG = 1, 10 candidates, 50 denoising steps.']
    for cp in ('C1','C2'):
      name=f'Fig_{cp}_CFG1_Reference_vs_Augmented_{suffix}'
      lines.extend(['\\begin{figure}[htbp]','  \\centering',f'  \\includegraphics[width=\\textwidth]{{figures/{name}.pdf}}',f'  \\caption{{ChefNMR {cp} reference-only versus augmented performance at CFG = 1 on BMRB100 ($n=79$) and SpecTeach ($n=213$), using supplied spectra, shuffled atom order, 10 generated candidates and 50 diffusion steps. Labels indicate augmented minus reference-only; Oracle Top-10 is target-aware coverage.}}',f'  \\label{{fig:{cp.lower()}_cfg1_comparison}}','\\end{figure}',''])
    for model in ('reference','augmented'):
      name=f'Fig_{model.title()}_CFG1_C1_vs_C2_{suffix}'
      lines.extend(['\\begin{figure}[htbp]','  \\centering',f'  \\includegraphics[width=\\textwidth]{{figures/{name}.pdf}}',f'  \\caption{{{model.title()} ChefNMR training progression from C1 to C2 at CFG = 1. Signed labels indicate C2 minus C1. Observations describe one training trajectory, not independent training replicates.}}',f'  \\label{{fig:{model}_cfg1_progression}}','\\end{figure}',''])
    (out/'CFG1_figures_Overleaf.tex').write_text('\n'.join(lines))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('reports/cfg1_figures'));p.add_argument('--preview',action='store_true',help='Make 2-metric preliminary figures using rounded values supplied in chat')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    vals=load(a.root.resolve(),a.preview)
    for cp in ('C1','C2'):make(vals,a.out,'comparison',cp=cp,preview=a.preview)
    for model in ('reference','augmented'):make(vals,a.out,'progression',model=model,preview=a.preview)
    save_csv(vals,a.out,a.preview);latex(a.out,a.preview)
    print('FINISHED: four figures, PDF+PNG+SVG, CSV and Overleaf TeX.');return 0
if __name__=='__main__':raise SystemExit(main())
