#!/usr/bin/env python3
"""Extend the frozen C1/C10 paired evaluation to C12 only.
Run from the repository root with ./venv/bin/python reports/chefnmr_c12_spectrabase_pair.py.
"""
import argparse
import csv
import itertools
import json
import shutil
from pathlib import Path
import chefnmr_c1_c10_spectrabase_pair_v4 as v4

ROOT = v4.OUTPUT_ROOT
OLD = 'c1_c10_specteach_spectrabase_reference_pair'
NEW = 'c12_specteach_spectrabase_reference_pair'
SOURCE = (ROOT / (OLD + '_inputs')).resolve()
INPUTS = (ROOT / (NEW + '_inputs')).resolve()
OUT = (ROOT / (NEW + '_C12')).resolve()
STEPS = (7118633, 7124868)
require = v4.require


def load(path):
    return json.loads(path.read_text())


def discover():
    matches = []
    for run in sorted(Path('logs/experimental_comparisons').glob('paired_c12_*')):
        if not (run / 'comparison/finished.json').is_file():
            continue
        cfg = load(run / 'run_manifest.json')
        if tuple(cfg['checkpoints'][a]['global_step'] for a in v4.ARMS) == STEPS:
            matches.append(run.resolve())
    require(len(matches) == 1, f'Expected exactly one completed C12 matching {STEPS}: {matches}')
    run = matches[0]
    cfg = load(run / 'run_manifest.json')
    v4.CHECKPOINTS['C12'] = tuple((cfg['checkpoints'][a]['epoch'], s) for a, s in zip(v4.ARMS, STEPS))
    return run, v4.model_config(run, 'C12')


def original_cohort():
    prov = load(SOURCE / 'provenance.json')
    require(prov['n_eligible'] == 209 and prov['spectral_variant'] == 0, 'Wrong frozen cohort or spectrum variant')
    fingerprints = []
    for stage in ('C1', 'C10'):
        run = ROOT / f'{OLD}_{stage}'
        require((run / 'comparison/finished.json').is_file(), f'Original evaluation incomplete: {stage}')
        ds = load(run / 'run_manifest.json')['datasets']['specteach']
        require(Path(ds['directory']).resolve() == SOURCE and ds['n_molecules'] == 209, f'Original cohort differs: {stage}')
        fingerprints.append(ds['file_sha256'])
    require(fingerprints[0] == fingerprints[1], 'Original C1/C10 input fingerprints differ')
    hashes = fingerprints[0]
    for name, expected in hashes.items():
        p = SOURCE / name
        require(p.resolve().is_relative_to(SOURCE) and v4.digest(p) == expected, f'Frozen input changed: {name}')
    expected_checksums = ''.join(f'{h}  {n}\n' for n,h in sorted(hashes.items()))
    require((SOURCE / 'checksums.sha256').read_text() == expected_checksums, 'Original checksum list differs')
    audit, _ = v4.read_csv(SOURCE / 'cohort_audit.csv')
    require(len(audit) == 213 and sum(r['status']=='eligible' for r in audit)==209 and sum(r['status']=='no_spectrabase_match' for r in audit)==4, 'Original cohort audit differs')
    for training in prov['training']:
        p = Path(training['path'])
        require(v4.digest(p) == training['sha256'], f'Frozen ancestral training selection changed: {p}')
    rows, _ = v4.read_csv(SOURCE / 'manifest.csv')
    eligible = {r['dataset_id']: v4.canonical(r['canonical_smiles']) for r in rows}
    require(len(rows) == len(eligible) == 209, 'Original cohort IDs differ')
    require(set(eligible) == {r['dataset_id'] for r in audit if r['status']=='eligible'}, 'Original audit ID mismatch')
    return prov, hashes, rows, eligible


def inspect():
    prov, hashes, rows, eligible = original_cohort()
    run, cfg = discover()
    previous = v4.model_config(Path(prov['specteach_runs']['C10']), 'C10')
    dataset = cfg['datasets']['specteach']
    require(dataset['file_sha256'] == previous['datasets']['specteach']['file_sha256'], 'C12 measured dataset differs from C10')
    prepared = Path(dataset['directory']).resolve()
    for name, expected in dataset['file_sha256'].items():
        require(v4.digest(prepared/name)==expected, f'C12 measured dataset file changed: {name}')
    for key in ('evaluator_sha256','seed_wrapper_sha256'):
        require(cfg['script_hashes'][key] == previous['script_hashes'][key], f'C12 inference implementation differs from C10: {key}')
    for arm in v4.ARMS:
        ck = cfg['checkpoints'][arm]
        stat = Path(ck['path']).stat()
        require((stat.st_size,stat.st_mtime_ns)==(ck['size'],ck['mtime_ns']), f'C12 {arm} checkpoint differs from measured evaluation')
        print(f"C12 {arm}: epoch={ck['epoch']} step={ck['global_step']} path={ck['path']}")
    measured = {}
    for arm,g in itertools.product(v4.ARMS,v4.GUIDANCE):
        v4.candidate_outcomes(run,arm,g,eligible,False)
        relative=f'results/specteach_{arm}_cfg{g}/candidates.csv'
        measured[relative]=v4.digest(run/relative)
    print('PASS: frozen 209 IDs, original training selection fingerprints, identical measured dataset, C12 checkpoint pair, inference script fingerprints, measured candidates')
    print('C12 measured evaluation:',run)
    print('C12 simulated output:',OUT)
    return prov,hashes,rows,eligible,run,cfg,prepared,measured


def prepare():
    require(not INPUTS.exists() and not OUT.exists(), 'C12 output already exists; inspect existing run rather than overwrite it')
    prov,hashes,rows,eligible,run,cfg,prepared,measured=inspect()
    INPUTS.mkdir(parents=True)
    for name in hashes:
        dst=INPUTS/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(SOURCE/name,dst)
    shutil.copyfile(SOURCE/'cohort_audit.csv',INPUTS/'cohort_audit.csv')
    provenance=dict(prov)
    provenance.update(specteach_runs={'C12':str(run)},measured_candidate_sha256={'C12':measured},frozen_source_cohort=str(SOURCE),source_input_sha256=hashes,training_audit_scope='Inherited C1/C10 ancestral training identity audit; selection file fingerprints reverified. Assumes C12 is continuation with no additional training cohort.')
    (INPUTS/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    v4.write_evaluator_checksums(INPUTS,hashes)
    v4.prepare_endpoint('C12',OUT,cfg,prepared,INPUTS,rows)
    manifest=load(OUT/'run_manifest.json')
    require(manifest['datasets']['specteach']['file_sha256']==hashes,'Prepared C12 input fingerprints differ from C1/C10')
    require(Path(manifest['datasets']['specteach']['directory']).resolve()==INPUTS,'Prepared dataset directory differs')
    print('PASS: six C12 jobs prepared, frozen simulated inputs verified; no jobs submitted yet')
    print(f'./venv/bin/python {v4.LAUNCHER} submit --run-dir {OUT}')


def summarize():
    prov,hashes,rows,eligible,run,cfg,prepared,measured=inspect()
    require((OUT/'comparison/finished.json').is_file(),'C12 simulated evaluation incomplete')
    recorded=load(OUT/'run_manifest.json')
    pp=INPUTS/'provenance.json'
    newprov=load(pp)
    require(Path(recorded['paired_spectra_provenance']).resolve()==pp,'C12 provenance differs')
    require(newprov['specteach_runs']['C12']==str(run) and newprov['measured_candidate_sha256']['C12']==measured,'C12 measured results changed since preparation')
    require(newprov['source_input_sha256']==hashes and recorded['datasets']['specteach']['file_sha256']==hashes,'C12 frozen hashes differ')
    for name,expected in hashes.items():
        require(v4.digest(INPUTS/name)==expected,f'C12 simulated input changed: {name}')
    for arm in v4.ARMS:
        for key in ('path','epoch','global_step','size','mtime_ns'):
            require(recorded['checkpoints'][arm][key]==cfg['checkpoints'][arm][key],f'C12 checkpoint mismatch: {arm}/{key}')
    output=[]
    for g in v4.GUIDANCE:
        cells={(kind,arm):v4.candidate_outcomes(source,arm,g,eligible,kind=='simulated') for (kind,source),arm in itertools.product((('measured',run),('simulated',OUT)),v4.ARMS)}
        output.extend(dict(checkpoint='C12',**r) for r in v4.statistics(cells,g))
    require(len(output)==6,'Unexpected number of C12 rows')
    path=INPUTS/'appendix_c12_paired_spectra.csv'
    old=SOURCE/'appendix_c1_c10_paired_spectra.csv'
    combined=INPUTS/'appendix_c1_c10_c12_paired_spectra.csv'
    oldrows,header=v4.read_csv(old)
    require(len(oldrows)==12 and {r['checkpoint'] for r in oldrows}=={'C1','C10'} and all(int(r['n_paired'])==209 for r in oldrows),'Unexpected C1/C10 summary')
    require(header==list(output[0]),'Summary schema mismatch')
    require(not path.exists() and not combined.exists(),'Summary already exists; not overwriting')
    v4.write_csv(path,output)
    v4.write_csv(combined,oldrows+output)
    print('C12 summary:',path)
    print('Combined 18-row summary:',combined)
    for r in output:
        print(f"C12 CFG{r['cfg']} {r['metric']}: measured gap={r['measured_gap_pp']:+.2f} pp, simulated gap={r['simulated_gap_pp']:+.2f} pp, DiD={r['measured_minus_simulated_advantage_pp']:+.2f} pp [95% CI {r['pointwise_95_ci_low_pp']:+.2f}, {r['pointwise_95_ci_high_pp']:+.2f}]")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('inspect','prepare','summarize'))
    args=parser.parse_args()
    try:
        {'inspect':inspect,'prepare':prepare,'summarize':summarize}[args.action]()
    except (ValueError,OSError,KeyError) as exc:
        raise SystemExit(f'ERROR: {exc}')
