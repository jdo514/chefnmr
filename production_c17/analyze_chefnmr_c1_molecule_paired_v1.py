#!/usr/bin/env python3
"""Read-only molecule-paired statistical analysis of completed C1 ChefNMR inference.

Run on indium from ~/spec2mol-chefnmr:
    ./venv/bin/python analyze_chefnmr_c1_molecule_paired_v1.py

Or specify a run path:
    ./venv/bin/python analyze_chefnmr_c1_molecule_paired_v1.py --run-dir logs/experimental_comparisons/aug723_ref728_experimental_full_v1

Reads the 8 existing per_molecule.csv and summary.csv files. No GPU, no inference,
no interaction with training, checkpoint watchers, or HTCondor. Results are written
in an isolated analysis subdirectory. Requires NumPy (ChefNMR venv includes it).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

DATASETS = {'bmrb100': 79, 'specteach': 213}
CFG = (0, 2)
CONDITIONS = ('experimental', 'zero')
MODELS = ('augmented', 'reference')
METRICS = ('top1_exact', 'oracle_top5', 'oracle_top10', 'valid_fraction',
           'first_tanimoto', 'best_tanimoto')
BINARY = ('top1_exact', 'oracle_top5', 'oracle_top10')
ALIASES = {
    'top1_exact': ('top1_exact', 'first_exact', 'top_1_exact', 'first_is_exact',
                   'top1_correct', 'first_correct', 'first_candidate_exact'),
    'oracle_top5': ('oracle_top5', 'oracle5', 'top5_exact', 'oracle_5'),
    'oracle_top10': ('oracle_top10', 'oracle10', 'top10_exact', 'oracle_10'),
    'valid_fraction': ('valid_fraction', 'valid_candidate_fraction',
                       'fraction_valid', 'validity_fraction'),
    'first_tanimoto': ('first_tanimoto', 'top1_tanimoto', 'first_candidate_tanimoto'),
    'best_tanimoto': ('best_tanimoto', 'max_tanimoto', 'oracle_tanimoto'),
}


def read_csv(p: Path) -> tuple[list[dict], list[str]]:
    if not p.is_file():
        raise ValueError(f'Missing file: {p}')
    with p.open(newline='') as fh:
        reader = csv.DictReader(fh)
        cols = list(reader.fieldnames or [])
        rows = list(reader)
    if not cols or not rows:
        raise ValueError(f'Missing header or rows: {p}')
    return rows, cols


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as fh:
        for block in iter(lambda: fh.read(2 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def csv_write(p: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f'Cannot write empty CSV: {p}')
    p.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    with p.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def parse_num(row: dict, source_col: str, path: Path) -> float:
    raw = row.get(source_col, '')
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f'{path}: invalid {source_col}={raw!r} for molecule={row.get("molecule_id")}')
    if not math.isfinite(val) or not (-1e-10 <= val <= 1 + 1e-10):
        raise ValueError(f'{path}: out-of-range metric {source_col}={raw!r}')
    return val


def select_columns(cols: list[str], source: Path) -> dict[str, str]:
    found = {}
    for canonical, candidates in ALIASES.items():
        matches = [c for c in candidates if c in cols]
        if not matches:
            raise ValueError(
                f'{source}: cannot find molecule-level metric {canonical!r}. '
                f'Available columns: {cols}. Please share these column names '
                'rather than guessing a substitute metric.'
            )
        found[canonical] = matches[0]
    return found


def load_job(run: Path, dataset: str, model: str, cfg: int,
             fingerprints: dict) -> dict[str, dict[str, dict]]:
    folder = run / 'results' / f'{dataset}_{model}_cfg{cfg}'
    perfile, summaryfile = folder / 'per_molecule.csv', folder / 'summary.csv'
    expected_model_label = f'{model}_epoch{723 if model == "augmented" else 728:04d}'
    per, cols = read_csv(perfile)
    summaries, scol = read_csv(summaryfile)
    fingerprints[str(perfile.relative_to(run))] = digest(perfile)
    fingerprints[str(summaryfile.relative_to(run))] = digest(summaryfile)
    required = {'molecule_id', 'condition'}
    if not required.issubset(cols):
        raise ValueError(f'{perfile}: missing {required - set(cols)}, columns={cols}')
    if len(per) != DATASETS[dataset] * len(CONDITIONS):
        raise ValueError(f'{perfile}: expected {DATASETS[dataset]*2} rows, got {len(per)}')
    column_for = select_columns(cols, perfile)
    parsed: dict[str, dict[str, dict]] = {c: {} for c in CONDITIONS}
    for row in per:
        condition, mid = row['condition'], row['molecule_id']
        if condition not in CONDITIONS or not mid:
            raise ValueError(f'{perfile}: invalid condition/molecule_id {condition}/{mid}')
        if mid in parsed[condition]:
            raise ValueError(f'{perfile}: duplicated molecule {condition}/{mid}')
        if 'n_candidates' in cols and int(row['n_candidates']) != 10:
            raise ValueError(f'{perfile}: n_candidates != 10 for {mid}')
        if 'model' in cols and row['model'] != expected_model_label:
            raise ValueError(f'{perfile}: incorrect checkpoint model for {mid}: {row["model"]!r}')
        if 'dataset' in cols and row['dataset'] != dataset:
            raise ValueError(f'{perfile}: incorrect dataset for {mid}')
        if 'atom_order' in cols and row['atom_order'] != 'shuffled':
            raise ValueError(f'{perfile}: incorrect atom_order for {mid}')
        if 'guidance' in cols and abs(float(row['guidance']) - cfg) > 1e-9:
            raise ValueError(f'{perfile}: incorrect CFG for {mid}')
        values = {m: parse_num(row, col, perfile) for m, col in column_for.items()}
        for m in BINARY:
            if min(abs(values[m]), abs(values[m] - 1)) > 1e-9:
                raise ValueError(f'{perfile}: {m} must be binary per molecule ({mid})')
        if values['oracle_top5'] > values['oracle_top10'] + 1e-10:
            raise ValueError(f'{perfile}: Oracle5 > Oracle10 ({mid})')
        if values['top1_exact'] > values['oracle_top5'] + 1e-10:
            raise ValueError(f'{perfile}: Top1 > Oracle5 ({mid})')
        parsed[condition][mid] = values
    if set(parsed) != set(CONDITIONS) or any(len(parsed[c]) != DATASETS[dataset] for c in CONDITIONS):
        raise ValueError(f'{perfile}: incomplete evaluation conditions')
    if set(parsed['experimental']) != set(parsed['zero']):
        raise ValueError(f'{perfile}: experimental vs zero molecule sets differ')
    if len(summaries) != 2 or {r['condition'] for r in summaries} != set(CONDITIONS):
        raise ValueError(f'{summaryfile}: expected exactly two condition summaries')
    for s in summaries:
        cond = s['condition']
        if 'dataset' in scol and s['dataset'] != dataset:
            raise ValueError(f'{summaryfile}: unexpected dataset')
        if 'n_molecules' in scol and int(s['n_molecules']) != DATASETS[dataset]:
            raise ValueError(f'{summaryfile}: unexpected n_molecules')
        if 'atom_order' in scol and s['atom_order'] != 'shuffled':
            raise ValueError(f'{summaryfile}: unexpected atom_order')
        if 'model' in scol:
            # Stage A model labels contain the checkpoint epoch, not just the training arm.
            if s['model'] != expected_model_label:
                raise ValueError(f'{summaryfile}: unexpected model={s["model"]!r}')
        for metric in METRICS:
            sm_col = next((a for a in ALIASES[metric] if a in scol), None)
            if not sm_col:
                raise ValueError(f'{summaryfile}: missing summary metric {metric}')
            measured = np.mean([v[metric] for v in parsed[cond].values()])
            expected = float(s[sm_col])
            if abs(measured - expected) > 5e-7:
                raise ValueError(
                    f'{summaryfile} condition={cond} metric={metric}: '
                    f'molecule-level mean={measured:.10f} disagrees with published '
                    f'aggregate={expected:.10f} (delta={measured-expected:+.7g}). '
                    'Inspect schema rather than silently continuing.'
                )
    return parsed


def paired_bootstrap(d: np.ndarray, resamples: int, rng: np.random.Generator) -> tuple[float, float]:
    n = len(d)
    if n == 0:
        raise ValueError('Empty paired sample')
    if np.all(d == d[0]):
        return float(d[0]), float(d[0])
    chunk = 1024
    means = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, chunk):
        take = min(chunk, resamples - start)
        ix = rng.integers(0, n, size=(take, n))
        means[start:start+take] = d[ix].mean(axis=1)
    return tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar: binomial sign test on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    logs = [math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)-n*math.log(2)
            for i in range(k+1)]
    largest = max(logs)
    tail = math.exp(largest) * sum(math.exp(t-largest) for t in logs)
    return min(1.0, 2.0*tail)


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    sorted_ix = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(sorted_ix):
        prev = max(prev, (m-rank) * pvals[i])
        adj[i] = min(1.0, prev)
    return adj


def markdown_table(rows: list[dict], columns: list[tuple[str,str]]) -> str:
    head = '| ' + ' | '.join(title for _, title in columns) + ' |'
    rule = '| ' + ' | '.join('---' for _ in columns) + ' |'
    body = ['| ' + ' | '.join(str(row.get(key,'')) for key,_ in columns) + ' |'
            for row in rows]
    return '\n'.join([head, rule, *body])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path('logs/experimental_comparisons/aug723_ref728_experimental_full_v1'))
    parser.add_argument('--out-dir', type=Path, default=None)
    parser.add_argument('--bootstrap', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=20261108)
    args = parser.parse_args()
    if args.bootstrap < 1000 or args.bootstrap > 200000:
        parser.error('--bootstrap must be between 1000 and 200000')
    run = args.run_dir.expanduser().resolve()
    finished = run / 'comparison' / 'finished.json'
    if not finished.is_file():
        raise ValueError(f'C1 comparison completion marker missing: {finished}')
    out = (args.out_dir.expanduser().resolve() if args.out_dir else
           run / 'analysis' / 'c1_paired_molecule_v1')
    run_manifest = run / 'run_manifest.json'
    if run_manifest.is_file():
        config = json.loads(run_manifest.read_text())
        expected = {'augmented': (723, 741888), 'reference': (728, 725089)}
        for model, (epoch, step) in expected.items():
            ckpt = config['checkpoints'][model]
            if (int(ckpt['epoch']), int(ckpt['global_step'])) != (epoch, step):
                raise ValueError(f'Unexpected C1 {model} checkpoint: {ckpt}')
        prm = config['parameters']
        if (sorted(float(g) for g in prm['guidance']) != [0.0, 2.0]
                or set(prm['modes']) != set(CONDITIONS)
                or int(prm['candidates']) != 10
                or int(prm['steps']) != 50
                or int(prm['seed']) != 42):
            raise ValueError(f'Unexpected C1 evaluation settings: {prm}')
        jobkeys = {j['key'] for j in config['jobs']}
        expected_jobs = {f'{ds}_{model}_cfg{cfg}'
                         for ds in DATASETS for model in MODELS for cfg in CFG}
        if jobkeys != expected_jobs:
            raise ValueError(f'Unexpected C1 job inventory: {jobkeys ^ expected_jobs}')
    if out == run or out == run / 'results' or out == run / 'comparison':
        raise ValueError('Analysis output must be a separate directory')
    if out.resolve().is_relative_to((run / 'results').resolve()):
        raise ValueError('Refusing to write results inside original inference outputs')
    fingerprints = {}
    if run_manifest.is_file():
        fingerprints[str(run_manifest.relative_to(run))] = digest(run_manifest)
    raw = {}
    for ds in DATASETS:
        for cfg in CFG:
            for model in MODELS:
                raw[(ds, cfg, model)] = load_job(run, ds, model, cfg, fingerprints)
                print(f'VALIDATED {ds} cfg{cfg} {model}: {DATASETS[ds]} molecules × 2 conditions', flush=True)

    # Check exactly identical molecule sets in all models/conditions/CFGs of each dataset.
    for ds in DATASETS:
        basis = set(raw[(ds,0,'augmented')]['experimental'])
        for cfg in CFG:
            for model in MODELS:
                for cond in CONDITIONS:
                    if set(raw[(ds,cfg,model)][cond]) != basis:
                        raise ValueError(f'MOLECULE PAIRING FAILED: {ds}/{cfg}/{model}/{cond}')

    rng = np.random.default_rng(args.seed)
    paired_rows = []
    molecule_rows = []
    interaction_rows = []
    discordances = []
    lookup = {}

    for ds, n in DATASETS.items():
        ids = sorted(raw[(ds,0,'augmented')]['experimental'])
        for cfg in CFG:
            for condition in CONDITIONS:
                a = raw[(ds,cfg,'augmented')][condition]
                r = raw[(ds,cfg,'reference')][condition]
                for mid in ids:
                    ar, rr = a[mid], r[mid]
                    mr = {'dataset':ds, 'cfg':cfg, 'condition':condition,'molecule_id':mid,
                          'top1_class':('both_correct' if ar['top1_exact'] and rr['top1_exact'] else
                                        'augmented_only' if ar['top1_exact'] else
                                        'reference_only' if rr['top1_exact'] else 'neither_correct'),
                          'oracle10_class':('both_correct' if ar['oracle_top10'] and rr['oracle_top10'] else
                                        'augmented_only' if ar['oracle_top10'] else
                                        'reference_only' if rr['oracle_top10'] else 'neither_correct')}
                    for metric in METRICS:
                        mr[f'{metric}_aug'] = ar[metric]
                        mr[f'{metric}_ref'] = rr[metric]
                        mr[f'{metric}_delta'] = ar[metric] - rr[metric]
                    molecule_rows.append(mr)
                for metric in METRICS:
                    av = np.array([a[mid][metric] for mid in ids], dtype=np.float64)
                    rv = np.array([r[mid][metric] for mid in ids], dtype=np.float64)
                    delta = av-rv
                    lo, hi = paired_bootstrap(delta, args.bootstrap, rng)
                    result = {'dataset':ds,'cfg':cfg,'condition':condition,'metric':metric,
                              'n_molecules':n,'augmented_mean':float(av.mean()),
                              'reference_mean':float(rv.mean()),
                              'mean_delta_aug_minus_ref':float(delta.mean()),
                              'bootstrap95_low':lo, 'bootstrap95_high':hi}
                    if metric in BINARY:
                        b, c = int(np.count_nonzero((av==1)&(rv==0))), int(np.count_nonzero((av==0)&(rv==1)))
                        both = int(np.count_nonzero((av==1)&(rv==1)))
                        neither = int(np.count_nonzero((av==0)&(rv==0)))
                        p = mcnemar_exact(b,c)
                        result.update({'augmented_only':b, 'reference_only':c,
                                       'both_correct':both, 'neither_correct':neither,
                                       'discordant_total':b+c,'mcnemar_exact_p_two_sided':p,
                                       'mcnemar_holm_primary8':None})
                        if b + c + both + neither != n:
                            raise ValueError('Invalid 2x2 table')
                        discordances.append({k: result[k] for k in
                            ('dataset','cfg','condition','metric','n_molecules','augmented_only',
                             'reference_only','both_correct','neither_correct','discordant_total',
                             'mcnemar_exact_p_two_sided')})
                    else:
                        result.update({'augmented_only':None,'reference_only':None,
                                       'both_correct':None,'neither_correct':None,
                                       'discordant_total':None,'mcnemar_exact_p_two_sided':None,
                                       'mcnemar_holm_primary8':None})
                    lookup[(ds,cfg,condition,metric)] = result
                    paired_rows.append(result)
            # The interaction is a within-molecule difference of augmented-minus-reference
            # improvements from real spectra versus the corresponding zero-spectrum controls.
            for metric in METRICS:
                a_exp = raw[(ds,cfg,'augmented')]['experimental']
                r_exp = raw[(ds,cfg,'reference')]['experimental']
                a_zero = raw[(ds,cfg,'augmented')]['zero']
                r_zero = raw[(ds,cfg,'reference')]['zero']
                interaction = np.array([
                    (a_exp[mid][metric]-r_exp[mid][metric]) -
                    (a_zero[mid][metric]-r_zero[mid][metric]) for mid in ids], dtype=float)
                low, high = paired_bootstrap(interaction,args.bootstrap,rng)
                interaction_rows.append({'dataset':ds,'cfg':cfg,'metric':metric,
                                         'n_molecules':n,
                                         'experimental_minus_zero_interaction':float(interaction.mean()),
                                         'bootstrap95_low':low, 'bootstrap95_high':high})

    # Family-wise Holm correction: 4 top1 + 4 oracle10, *experimental only*.
    primary8 = [r for r in paired_rows if r['condition']=='experimental'
                and r['metric'] in ('top1_exact','oracle_top10')]
    adj = holm_adjust([r['mcnemar_exact_p_two_sided'] for r in primary8])
    for row, adjusted in zip(primary8, adj):
        row['mcnemar_holm_primary8'] = adjusted

    # Published aggregate cross-check of the final paired summary CSV.
    comparison_file = run / 'comparison' / 'paired_metric_differences.csv'
    if comparison_file.exists():
        compared, ccols = read_csv(comparison_file)
        fingerprints[str(comparison_file.relative_to(run))] = digest(comparison_file)
        for row in compared:
            cfg = int(float(row['guidance']))
            key=(row['dataset'],cfg,row['condition'],row['metric'])
            if key not in lookup:
                raise ValueError(f'Unexpected published comparison key: {key}')
            computed = lookup[key]
            for input_name, derived_name in [('augmented','augmented_mean'),
                                             ('reference','reference_mean'),
                                             ('delta_aug_minus_ref','mean_delta_aug_minus_ref')]:
                if abs(float(row[input_name])-computed[derived_name])>5e-7:
                    raise ValueError(f'Published comparison mismatch {key} {input_name}: '
                                     f'{row[input_name]} versus {computed[derived_name]}')
        if len(compared)!=len(paired_rows):
            raise ValueError('Published paired_metric_differences.csv has unexpected row count')
        print('VERIFIED: All 48 molecule-level means and deltas reproduce published comparisons.', flush=True)

    out.mkdir(parents=True, exist_ok=True)
    csv_write(out/'paired_metric_statistics.csv', paired_rows)
    csv_write(out/'mcnemar_discordance.csv', discordances)
    csv_write(out/'conditioning_interactions.csv', interaction_rows)
    csv_write(out/'per_molecule_paired.csv', molecule_rows)

    primary_display = []
    for row in primary8:
        primary_display.append({'Dataset':row['dataset'],'CFG':row['cfg'],
                                'Metric':'Top-1' if row['metric']=='top1_exact' else 'Oracle10',
                                'n':row['n_molecules'],
                                'aug%':f'{100*row["augmented_mean"]:.1f}',
                                'ref%':f'{100*row["reference_mean"]:.1f}',
                                'delta_pp':f'{100*row["mean_delta_aug_minus_ref"]:+.1f}',
                                'CI_pp':f'[{100*row["bootstrap95_low"]:+.1f}, {100*row["bootstrap95_high"]:+.1f}]',
                                'aug_only':row['augmented_only'],
                                'ref_only':row['reference_only'],
                                'p':f'{row["mcnemar_exact_p_two_sided"]:.4g}',
                                'p_Holm8':f'{row["mcnemar_holm_primary8"]:.4g}'})
    int_display = []
    for row in interaction_rows:
        if row['metric'] not in ('top1_exact', 'oracle_top10'):
            continue
        int_display.append({'Dataset':row['dataset'],'CFG':row['cfg'],
                            'Metric':'Top-1' if row['metric']=='top1_exact' else 'Oracle10',
                            'interaction_pp':f'{100*row["experimental_minus_zero_interaction"]:+.1f}',
                            'CI_pp':f'[{100*row["bootstrap95_low"]:+.1f}, {100*row["bootstrap95_high"]:+.1f}]'})
    report = [
        '# C1: molecule-paired comparison of augmented versus reference-only ChefNMR',
        '',
        'Run: `aug723_ref728_experimental_full_v1`; augmented epoch 723 (741,888 steps), '
        'reference epoch 728 (725,089 steps).',
        '',
        '## Primary experimental-conditioned performance',
        '',
        markdown_table(primary_display,[('Dataset','Dataset'),('CFG','CFG'),('Metric','Metric'),
                   ('n','n'),('aug%','Aug %'),('ref%','Ref %'),('delta_pp','Δ pp'),
                   ('CI_pp','Paired bootstrap 95% CI (pp)'),('aug_only','Aug-only wins'),
                   ('ref_only','Ref-only wins'),('p','McNemar exact p'),
                   ('p_Holm8','Holm p (8 tests)')]),
        '',
        'Top-1 is the first generated candidate, not a learned ranking. Oracle Top-10 '
        'assumes the correct target is known during evaluation; it is an upper-bound retrieval metric.',
        '',
        '## Does the performance advantage depend on real NMR conditioning?',
        '',
        markdown_table(int_display,[('Dataset','Dataset'),('CFG','CFG'),('Metric','Metric'),
                 ('interaction_pp','Δ real minus Δ zero (pp)'),('CI_pp','Paired bootstrap 95% CI (pp)')]),
        '',
        'Interaction calculated *within molecule*: '
        '`[(aug − ref) with experimental NMR] − [(aug − ref) with zero spectra]`. '
        'The zero-spectrum condition is an extreme missing-information control, not a '
        'chemically realistic spectrum swap.',
        '',
        '## Statistical methods',
        '',
        f'- A total of 79 BMRB100 and 213 SpecTeach molecules per condition; '
        'all eight jobs and both conditions checked for identical IDs and exact aggregate reproduction.',
        f'- Percentile paired bootstrap: {args.bootstrap:,} resamples of molecules '
        f'with replacement, RNG seed {args.seed}. Dataset/CFG/condition pairing kept intact.',
        '- Two-sided **exact McNemar** test on discordant molecule-level binary outcomes '
        '(aug-only vs reference-only wins). `both` and `neither` are not discordant.',
        '- Holm adjustment across the eight **predefined experimental-condition** binary '
        'comparisons: Top-1 and Oracle10 × two datasets × CFG 0/2; other metrics exploratory.',
        '- The CFG 0 and CFG 2 results reuse molecules and thus are not independent replicates. '
        'The datasets are reported separately instead of being naively pooled.',
        '- Confidence intervals and tests quantify molecule-sampling variability **conditional on '
        'these fixed training checkpoints and inference seeds**. They do not capture variability '
        'across training seeds, checkpoint choice, or new inference seeds.',
        '',
        '## Interpretation limitations',
        '',
        '- Exact molecule overlap with training was excluded, but this is *not* a scaffold-disjoint benchmark.',
        '- Tautomer, protonation, and salt equivalences are not exhaustively normalized.',
        '- Checkpoints differ by 16,799 optimizer steps and may differ in earlier training history.',
        '- BMRB100 informed prior error calibration, so it is not wholly untouched external validation.',
        '- A significant model difference is not alone proof of a specific causal mechanism of augmentation.',
        '',
        '## Supporting files',
        '',
        '- `paired_metric_statistics.csv`: 48 metrics with 95% paired bootstrap intervals.',
        '- `mcnemar_discordance.csv`: augmented-only, reference-only, both, neither for binary metrics.',
        '- `conditioning_interactions.csv`: difference-in-differences against zero controls.',
        '- `per_molecule_paired.csv`: molecule IDs, paired values, differences, and recovery classes.',
        '- `analysis_manifest.json`: SHA256 of source CSVs and computational settings.',
    ]
    (out/'report.md').write_text('\n'.join(report)+'\n')
    fingerprint_manifest={'run':str(run),'analysis_dir':str(out),
         'created_utc':datetime.now(timezone.utc).isoformat(),
         'tool':'analyze_chefnmr_c1_molecule_paired_v1.py',
         'tool_sha256':digest(Path(__file__)),
         'checkpoint_pair':{'augmented_epoch':723,'augmented_steps':741888,
             'reference_epoch':728,'reference_steps':725089},
         'datasets_n':DATASETS,'cfg':CFG,'conditions':CONDITIONS,
         'bootstrap_resamples':args.bootstrap,'seed':args.seed,
         'source_sha256':fingerprints,
         'comparison_finished_sha256':digest(finished)}
    (out/'analysis_manifest.json').write_text(json.dumps(fingerprint_manifest,indent=2,sort_keys=True)+'\n')
    print(f'PASS: {len(paired_rows)} paired metrics; {len(molecule_rows)} paired molecule-condition rows')
    print(f'OUTPUT: {out}')
    print('\n=== PRIMARY RESULTS ===\n')
    print(markdown_table(primary_display,[('Dataset','Dataset'),('CFG','CFG'),('Metric','Metric'),
                   ('delta_pp','Δ pp'),('CI_pp','95% CI (pp)'),('aug_only','Aug-only'),
                   ('ref_only','Ref-only'),('p','McNemar p'),('p_Holm8','Holm p')]))
    print('\n=== CONDITIONING INTERACTIONS ===\n')
    print(markdown_table(int_display,[('Dataset','Dataset'),('CFG','CFG'),('Metric','Metric'),
                   ('interaction_pp','Real−zero Δ (pp)'),('CI_pp','95% CI (pp)')]))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'PAIRED_ANALYSIS_ERROR: {exc}',file=sys.stderr)
        sys.exit(1)
