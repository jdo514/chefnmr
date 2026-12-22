#!/usr/bin/env python3
"""Reproduce ChefNMR checkpoint performance figures in the C1 figure's exact visual idiom.

Preview, using only verified published C1 Top-1/Oracle10 and all C2 values:
  python make_chefnmr_checkpoint_performance_figures.py --preview --out figures

Complete C1 and C2 six-metric figures from original NMRBox output (read-only):
  ./venv/bin/python reports/make_chefnmr_checkpoint_performance_figures.py \\
      --root . --out reports/experimental_c1_c2_stats_20261110/absolute_figures

Reference-only = charcoal outlined open circle; augmented = solid teal circle;
connector = cool gray; all axis positions use a 0-100 percentage scale.
Top-1/Oracle/validity are naturally percentages; Tanimoto is 100 x mean similarity,
clearly disclosed in figure footer and caption.
"""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

TEAL = '#087E8B'       # original filled augmented marker and positive annotation
DARK = '#29323C'       # original open reference marker
CONNECT = '#A9B3BB'    # original connector
GRID = '#E5EAED'       # faint guide lines
WHITE = '#FFFFFF'
MUTED = '#647078'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11.2,
    'axes.titlesize': 14.4,
    'axes.titleweight': 'bold',
    'axes.labelsize': 12,
    'xtick.labelsize': 10.5,
    'ytick.labelsize': 11.5,
    'figure.facecolor': WHITE,
    'axes.facecolor': WHITE,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
    'savefig.facecolor': WHITE,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

RUNS = {
    'C1': 'aug723_ref728_experimental_full_v1',
    'C2': 'aug1406_ref1423_experimental_full_v1',
}
MODEL_DETAILS = {
    'C1': 'Augmented epoch 723 (741,888 steps)   |   Reference-only epoch 728 (725,089 steps)',
    'C2': 'Augmented epoch 1406 (1,422,156 steps)   |   Reference-only epoch 1423 (1,417,756 steps)',
}
NS = {'bmrb100': 79, 'specteach': 213}

AUDITED = {
    'C1': {
        ('bmrb100',0,'augmented'):(24,45), ('bmrb100',0,'reference'):(15,31),
        ('bmrb100',2,'augmented'):(29,43), ('bmrb100',2,'reference'):(15,27),
        ('specteach',0,'augmented'):(135,185), ('specteach',0,'reference'):(102,153),
        ('specteach',2,'augmented'):(147,182), ('specteach',2,'reference'):(115,146),
    },
    'C2': {
        ('bmrb100',0,'augmented'):(27,46), ('bmrb100',0,'reference'):(18,33),
        ('bmrb100',2,'augmented'):(29,41), ('bmrb100',2,'reference'):(18,29),
        ('specteach',0,'augmented'):(143,184), ('specteach',0,'reference'):(103,151),
        ('specteach',2,'augmented'):(151,178), ('specteach',2,'reference'):(121,154),
    },
}
METRIC_ORDER = [
    ('top1_exact', 'Top-1 exact structure match'),
    ('oracle_top10', 'Oracle Top-10 coverage'),
    ('oracle_top5', 'Oracle Top-5 coverage'),
    ('first_tanimoto', 'First-candidate Tanimoto similarity'),
    ('best_tanimoto', 'Best-of-10 Tanimoto similarity'),
    ('valid_fraction', 'Valid generated candidates'),
]
ALL_METRICS = [x[0] for x in METRIC_ORDER]


def preview_values():
    """This never fabricates C1 missing metrics."""
    d = {}
    for phase in RUNS:
        for ds,n in NS.items():
            for cfg in (0,2):
                for model in ('augmented','reference'):
                    a,b = AUDITED[phase][ds,cfg,model]
                    d[phase,ds,cfg,model,'experimental'] = {
                        'top1_exact':a/n,'oracle_top10':b/n,
                    }
    c2_full = {
        ('bmrb100',0,'augmented'):(.5189873417721519,.7696202531645568,.4450600291018052,.7033369526237306),
        ('bmrb100',0,'reference'):(.3670886075949367,.7481012658227847,.3321934437995552,.574942429623766),
        ('bmrb100',2,'augmented'):(.46835443037974683,.7924050632911392,.47836399748349034,.6713482373918218),
        ('bmrb100',2,'reference'):(.34177215189873417,.7443037974683544,.3440463526207613,.5268574197404216),
        ('specteach',0,'augmented'):(.8309859154929577,.9234741784037559,.7300463397590614,.9148645414053168),
        ('specteach',0,'reference'):(.6525821596244131,.8990610328638498,.5758984190526946,.7980897918636409),
        ('specteach',2,'augmented'):(.8262910798122066,.9403755868544601,.7633945990081654,.8908981936428473),
        ('specteach',2,'reference'):(.6713615023474179,.9028169014084507,.6399246652401649,.7955527701960733),
    }
    for (ds,cfg,model),(oracle5,valid,first,best) in c2_full.items():
        d['C2',ds,cfg,model,'experimental'].update(
            oracle_top5=oracle5,valid_fraction=valid,first_tanimoto=first,best_tanimoto=best)
    return d


def read_full_values(root:Path):
    result = {}
    provenance = []
    base = root/'logs'/'experimental_comparisons'
    for phase,run in RUNS.items():
        for ds,n in NS.items():
            for cfg in (0,2):
                for model in ('augmented','reference'):
                    path = base/run/'results'/f'{ds}_{model}_cfg{cfg}'/'summary.csv'
                    if not path.is_file():
                        raise FileNotFoundError(f'Missing original evaluator summary: {path}')
                    with path.open(newline='') as fp:
                        rows = list(csv.DictReader(fp))
                    for mode in ('experimental','zero'):
                        matches = [r for r in rows if r.get('condition') == mode and r.get('atom_order') == 'shuffled']
                        if len(matches) != 1:
                            raise ValueError(f'{path}: expected one row for {mode}, got {len(matches)}')
                        row = matches[0]
                        if row.get('dataset','').lower()!=ds or int(row.get('n_molecules',-1))!=n:
                            raise ValueError(f'{path}: dataset or molecule count mismatch')
                        vals={}
                        for metric in ALL_METRICS:
                            field = 'valid_candidate_fraction' if metric=='valid_fraction' and 'valid_fraction' not in row else metric
                            if field not in row:
                                raise ValueError(f'{path}: missing {field}')
                            val=float(row[field])
                            if not math.isfinite(val) or not 0<=val<=1:
                                raise ValueError(f'{path}: invalid {metric} {val}')
                            vals[metric]=val
                        if mode=='experimental':
                            top,oracle=AUDITED[phase][ds,cfg,model]
                            for metric,number in (('top1_exact',top),('oracle_top10',oracle)):
                                if abs(vals[metric]*n-number)>1e-5:
                                    raise ValueError(f'{path}: {metric} aggregate does not match audited counts')
                        result[phase,ds,cfg,model,mode]=vals
                        provenance.append({'checkpoint':phase,'dataset':ds,'guidance':cfg,'model':model,'condition':mode,
                                           'n_molecules':n,'source':str(path),**vals})
    print('PASS: all 16 original summary.csv files and C1/C2 audited counts verified')
    return result,provenance


def draw_panel(ax, d, phase, metric, letter, mode='experimental', large=False):
    positions=(3.20,2.24,0.70,-0.26)
    categories=(('bmrb100',0),('bmrb100',2),('specteach',0),('specteach',2))
    for y,(ds,cfg) in zip(positions,categories):
        r=d[phase,ds,cfg,'reference',mode][metric]*100
        a=d[phase,ds,cfg,'augmented',mode][metric]*100
        # Original C1 style: horizontal gray connector; dark outlined ref circle; teal filled augmented circle.
        ax.plot((r,a),(y,y),color=CONNECT,lw=3,solid_capstyle='round',zorder=3)
        ax.scatter([r],[y],s=108,facecolor=WHITE,edgecolor=DARK,linewidth=1.95,zorder=5)
        ax.scatter([a],[y],s=108,facecolor=TEAL,edgecolor=TEAL,linewidth=0,zorder=6)
        delta=a-r
        label=f'{delta:+.1f} pp'
        # Keep delta immediately right of both points, including negative deltas.
        end=max(r,a)
        ax.annotate(label,xy=(end,y),xytext=(7.5,0),textcoords='offset points',
                    ha='left',va='center',fontweight='bold',fontsize=12.0 if large else 10.6,
                    color=TEAL if delta>=0 else DARK,clip_on=False,zorder=7)
    ax.axhline(1.46,color=GRID,lw=1.2,zorder=1)
    ax.set_xlim(0,122)
    ax.set_ylim(-0.85,3.84)
    ax.set_yticks(positions, [
        'BMRB100   ·   CFG 0', 'BMRB100   ·   CFG 2',
        'SpecTeach   ·   CFG 0', 'SpecTeach   ·   CFG 2',
    ])
    ax.tick_params(axis='y',labelsize=13.2 if large else 11.5)
    ax.xaxis.set_major_locator(FixedLocator([0,20,40,60,80,100]))
    ax.set_xticklabels(['0','20','40','60','80','100'])
    ax.grid(axis='x',color=GRID,lw=1.05,zorder=0)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#D0D9DE')
    ax.tick_params(axis='both',length=0,pad=7,colors=DARK)
    # Large panel letter and bold title as in user's C1 reference figure.
    title=next(label for code,label in METRIC_ORDER if code==metric)
    ax.set_title(f'{letter}   {title}',loc='left',pad=22,fontsize=15.8 if large else 14.3,fontweight='bold',color='#000000')
    ax.set_xlabel('Performance (%)',labelpad=14,fontsize=12,color='#15181A')


def draw_figure(d,phase,metric_codes,output:Path,mode='experimental'):
    if len(metric_codes)==2:
        fig, axes = plt.subplots(1,2,figsize=(17.4,7.1))
        fig.subplots_adjust(left=.178,right=.967,bottom=.18,top=.745,wspace=.52)
        figure_title=f'{phase}  |  ChefNMR structure identification'
    else:
        assert len(metric_codes)==6
        fig, axes = plt.subplots(3,2,figsize=(17.4,15.4))
        fig.subplots_adjust(left=.180,right=.967,bottom=.088,top=.863,wspace=.55,hspace=.77)
        figure_title=f'{phase}  |  ChefNMR benchmark performance across six metrics'
    figure_title = figure_title + ('  ·  zero-spectrum controls' if mode=='zero' else '')
    for ix,(ax,metric) in enumerate(zip(axes.flat,metric_codes)):
        draw_panel(ax,d,phase,metric,chr(65+ix),mode,large=(len(metric_codes)==2))
    fig.suptitle(figure_title,x=.058,y=.981,ha='left',fontsize=20.3,fontweight='bold',color=DARK)
    fig.text(.058,.917 if len(metric_codes)==2 else .950,MODEL_DETAILS[phase],fontsize=11.6,color=DARK)
    fig.text(.058,.888 if len(metric_codes)==2 else .926,
             ('Supplied NMR spectra' if mode=='experimental' else 'All-zero spectrum controls')+
             '  |  BMRB100: experimental (n=79)  ·  SpecTeach: synthetic (n=213)',
             fontsize=11.5,color=MUTED)
    handles=[
      Line2D([],[],marker='o',linestyle='none',markerfacecolor=WHITE,markeredgecolor=DARK,
             markeredgewidth=2,markersize=10,label='Reference-only'),
      Line2D([],[],marker='o',linestyle='none',markerfacecolor=TEAL,markeredgecolor=TEAL,
             markersize=10,label='Augmented'),
    ]
    fig.legend(handles=handles,ncol=2,loc='upper right',bbox_to_anchor=(.969,.928 if len(metric_codes)==2 else .965),
               frameon=False,columnspacing=2.6,handletextpad=.9,fontsize=12)
    foot='Comparison labels: augmented minus reference-only (percentage points; pp). Ten candidates; 50 diffusion steps; shuffled atom order.'
    if 'first_tanimoto' in metric_codes:
        foot+='  Tanimoto panels show 100× the mean similarity (original scale 0–1).'
    if len(metric_codes)==2:
        fig.text(.058,.068,foot,fontsize=9.5,color=MUTED)
        fig.text(.058,.047,'Top-1: first sampled candidate. Oracle Top-10: target appears among ten candidates (target-aware evaluation).',fontsize=9.4,color=MUTED)
    else:
        fig.text(.058,.037,foot,fontsize=9.2,color=MUTED)
        fig.text(.058,.021,'Oracle Top-5/10: target appears among first 5/10 candidates; validity: fraction of generated candidates that are chemically valid.',fontsize=9.1,color=MUTED)
    output.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png','svg'):
        fig.savefig(output.with_suffix('.'+ext),dpi=190,facecolor=WHITE)
    plt.close(fig)
    print('CREATED '+str(output.with_suffix('.pdf')))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('.'))
    ap.add_argument('--out',type=Path,default=Path('figures/chefnmr_checkpoint_performance'))
    ap.add_argument('--preview',action='store_true',help='Local preview from published aggregate values; C1 only Top-1 and Oracle10')
    ap.add_argument('--include-zero',action='store_true',help='Also produce six-metric zero-spectrum figures')
    args=ap.parse_args()
    if args.preview:
        d=preview_values()
    else:
        d,rows=read_full_values(args.root)
        args.out.mkdir(parents=True,exist_ok=True)
        file=args.out/'figure_source_provenance.csv'
        with file.open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0].keys()))
            w.writeheader();w.writerows(rows)
        print('CREATED '+str(file))
    for phase in RUNS:
        draw_figure(d,phase,['top1_exact','oracle_top10'],args.out/f'Fig_{phase}_Top1_Oracle10_reference_style')
        if phase=='C2' or not args.preview:
            draw_figure(d,phase,ALL_METRICS,args.out/f'Fig_{phase}_all6_reference_style')
            if args.include_zero and not args.preview:
                draw_figure(d,phase,ALL_METRICS,args.out/f'Fig_{phase}_zero_controls_all6_reference_style',mode='zero')
    if args.preview:
        print('NOTE: C1 all-six figure requires original indium C1 summary.csv; missing C1 values were not imputed.')

if __name__=='__main__':
    main()
