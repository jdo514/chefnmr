#!/usr/bin/env python3
"""Extend the frozen 209-molecule paired evaluation to any completed C13–C17.
Run from the repository root: ./venv/bin/python reports/chefnmr_paired_spectra_incremental.py C13 prepare
Use the printed launcher command to submit; use C13 summarize after completion.
Use prepare-early to submit simulated inference before Ref-Aug finishes.
Measured candidates are still validated in summarize, after both evaluations finish.
Existing runs and training are not modified.
"""
import argparse
import itertools
import json
import shutil
import re
import os
import tempfile
from pathlib import Path
import chefnmr_c1_c10_spectrabase_pair_v4 as v4

ROOT = v4.OUTPUT_ROOT
OLD = 'c1_c10_specteach_spectrabase_reference_pair'
SOURCE = (ROOT / (OLD + '_inputs')).resolve()
TARGETS = {13:7692018, 14:8261689, 15:8833393, 16:9411746, 17:9981780}
WATCH = Path('logs/comparison_checkpoints/experimental_scheduler_v2/watch_v3.log')
STAGE = INPUTS = OUT = None


def configure(number):
    global STAGE, INPUTS, OUT
    STAGE = f'C{number}'
    label = f'c{number}_specteach_spectrabase_reference_pair'
    INPUTS = (ROOT / (label + '_inputs')).resolve()
    OUT = (ROOT / (label + '_' + STAGE)).resolve()


def scheduled_pair(early=False):
    number = int(STAGE[1:])
    status = r'(?:True|False)' if early else 'True'
    pattern = re.compile(rf'\b{STAGE}: PAIR aug=(\d+) ref=(\d+) gap=(\d+) SCHEDULED=submitted cluster=\d+ finished={status}\b')
    pairs = set()
    with WATCH.open() as f:
        for line in f:
            m = pattern.search(line)
            if m:
                aug, ref, gap = map(int, m.groups())
                require(abs(aug-ref)==gap, f'Invalid scheduler gap for {STAGE}')
                pairs.add((aug, ref))
    require(len(pairs)==1, f'Expected one eligible scheduler pair for {STAGE}; found {pairs}')
    pair = pairs.pop()
    require(pair[0]==TARGETS[number], f'Unexpected augmented target for {STAGE}: {pair}')
    return pair

require = v4.require


def load(path):
    return json.loads(path.read_text())


def discover(early=False):
    steps = scheduled_pair(early)
    matches = []
    for run in sorted(Path('logs/experimental_comparisons').glob(f'paired_{STAGE.lower()}_*')):
        if not early and not (run / 'comparison/finished.json').is_file():
            continue
        cfg = load(run / 'run_manifest.json')
        if tuple(cfg['checkpoints'][a]['global_step'] for a in v4.ARMS) == steps:
            matches.append(run.resolve())
    require(len(matches) == 1, f'Expected exactly one eligible {STAGE} matching {steps}: {matches}')
    run = matches[0]
    cfg = load(run / 'run_manifest.json')
    v4.CHECKPOINTS[STAGE] = tuple((cfg['checkpoints'][a]['epoch'], step) for a, step in zip(v4.ARMS, steps))
    if not early:
        return run, v4.model_config(run, STAGE)
    # Same inference metadata checks as v4.model_config, but not the
    # completion marker: inference can proceed independently.
    params = cfg['parameters']
    for key, expected in dict(seed=42, candidates=10, steps=50, atom_orders='shuffled').items():
        require(params[key] == expected, f'Unexpected {STAGE} parameter {key}')
    require(set(params['guidance']) == set(v4.GUIDANCE), f'{STAGE} CFG settings differ')
    require('experimental' in params['modes'], 'Missing measured condition')
    require(tuple((cfg['checkpoints'][arm]['epoch'], cfg['checkpoints'][arm]['global_step']) for arm in v4.ARMS) == v4.CHECKPOINTS[STAGE], 'Checkpoint metadata differs')
    return run, cfg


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


def inspect(early=False):
    prov, hashes, rows, eligible = original_cohort()
    run, cfg = discover(early)
    previous = v4.model_config(Path(prov['specteach_runs']['C10']), 'C10')
    dataset = cfg['datasets']['specteach']
    require(dataset['file_sha256'] == previous['datasets']['specteach']['file_sha256'], f'{STAGE} measured dataset differs from C10')
    prepared = Path(dataset['directory']).resolve()
    for name, expected in dataset['file_sha256'].items():
        require(v4.digest(prepared/name)==expected, f'{STAGE} measured dataset file changed: {name}')
    for key in ('evaluator_sha256','seed_wrapper_sha256'):
        require(cfg['script_hashes'][key] == previous['script_hashes'][key], f'{STAGE} inference implementation differs from C10: {key}')
    for arm in v4.ARMS:
        ck = cfg['checkpoints'][arm]
        stat = Path(ck['path']).stat()
        require((stat.st_size,stat.st_mtime_ns)==(ck['size'],ck['mtime_ns']), f'{STAGE} {arm} checkpoint differs from measured evaluation')
        print(f"{STAGE} {arm}: epoch={ck['epoch']} step={ck['global_step']} path={ck['path']}")
    measured = None if early else {}
    if not early:
        for arm,g in itertools.product(v4.ARMS,v4.GUIDANCE):
            v4.candidate_outcomes(run,arm,g,eligible,False)
            relative=f'results/specteach_{arm}_cfg{g}/candidates.csv'
            measured[relative]=v4.digest(run/relative)
    print(f'PASS: frozen 209 IDs, original training selection fingerprints, identical measured dataset, {STAGE} checkpoint pair, inference script fingerprints')
    print('Measured candidates:', 'validation deferred until both runs finish' if early else 'verified')
    print(f'{STAGE} measured evaluation:',run)
    print(f'{STAGE} simulated output:',OUT)
    return prov,hashes,rows,eligible,run,cfg,prepared,measured


def prepare(early=False):
    require(not INPUTS.exists() and not OUT.exists(), f'{STAGE} output already exists; inspect existing run rather than overwrite it')
    prov,hashes,rows,eligible,run,cfg,prepared,measured=inspect(early)
    INPUTS.mkdir(parents=True)
    for name in hashes:
        dst=INPUTS/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(SOURCE/name,dst)
    shutil.copyfile(SOURCE/'cohort_audit.csv',INPUTS/'cohort_audit.csv')
    provenance=dict(prov)
    provenance.update(specteach_runs={STAGE:str(run)},measured_candidate_sha256={STAGE:measured},frozen_source_cohort=str(SOURCE),source_input_sha256=hashes,training_audit_scope=f'Inherited C1/C10 ancestral training identity audit; selection file fingerprints reverified. Assumes {STAGE} is continuation with no additional training cohort.')
    if early:
        provenance['measured_candidate_validation'] = 'deferred_until_summary'
    (INPUTS/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    v4.write_evaluator_checksums(INPUTS,hashes)
    v4.prepare_endpoint(STAGE,OUT,cfg,prepared,INPUTS,rows)
    manifest=load(OUT/'run_manifest.json')
    require(manifest['datasets']['specteach']['file_sha256']==hashes,f'Prepared {STAGE} input fingerprints differ from C1/C10')
    require(Path(manifest['datasets']['specteach']['directory']).resolve()==INPUTS,'Prepared dataset directory differs')
    print(f'PASS: six {STAGE} jobs prepared, frozen simulated inputs verified; no jobs submitted yet')
    print(f'./venv/bin/python {v4.LAUNCHER} submit --run-dir {OUT}')


def summarize():
    prov,hashes,rows,eligible,run,cfg,prepared,measured=inspect()
    require((OUT/'comparison/finished.json').is_file(),f'{STAGE} simulated evaluation incomplete')
    recorded=load(OUT/'run_manifest.json')
    pp=INPUTS/'provenance.json'
    newprov=load(pp)
    require(Path(recorded['paired_spectra_provenance']).resolve()==pp,f'{STAGE} provenance differs')
    require(newprov['specteach_runs'][STAGE]==str(run), f'{STAGE} measured run changed since preparation')
    prior = newprov['measured_candidate_sha256'][STAGE]
    deferred = prior is None and newprov.get('measured_candidate_validation') == 'deferred_until_summary'
    if not deferred:
        require(prior==measured, f'{STAGE} measured results changed since preparation')
    require(newprov['source_input_sha256']==hashes and recorded['datasets']['specteach']['file_sha256']==hashes,f'{STAGE} frozen hashes differ')
    for name,expected in hashes.items():
        require(v4.digest(INPUTS/name)==expected,f'{STAGE} simulated input changed: {name}')
    for arm in v4.ARMS:
        for key in ('path','epoch','global_step','size','mtime_ns'):
            require(recorded['checkpoints'][arm][key]==cfg['checkpoints'][arm][key],f'{STAGE} checkpoint mismatch: {arm}/{key}')
    output=[]
    for g in v4.GUIDANCE:
        cells={(kind,arm):v4.candidate_outcomes(source,arm,g,eligible,kind=='simulated') for (kind,source),arm in itertools.product((('measured',run),('simulated',OUT)),v4.ARMS)}
        output.extend(dict(checkpoint=STAGE,**r) for r in v4.statistics(cells,g))
    require(len(output)==6,f'Unexpected number of {STAGE} rows')
    if deferred:
        # Preserve original preparation provenance; freeze measured hashes
        # separately at the first successful full validation.
        snapshot = INPUTS/'measured_candidate_fingerprints.json'
        contents = (json.dumps(dict(checkpoint=STAGE, measured_run=str(run), measured_candidate_sha256=measured), sort_keys=True, indent=2)+'\n').encode()
        with tempfile.TemporaryDirectory(dir=INPUTS) as tmp:
            temp = Path(tmp)/snapshot.name
            temp.write_bytes(contents)
            try:
                os.link(temp, snapshot)
            except FileExistsError:
                require(snapshot.read_bytes()==contents, f'{STAGE} measured fingerprints changed since first summary')
        print('Measured candidate fingerprints validated:', snapshot)
    path=INPUTS/f'appendix_{STAGE.lower()}_paired_spectra.csv'
    publish_csv(path, output)
    print(f'{STAGE} summary:',path)
    collect()
    for r in output:
        print(f"{STAGE} CFG{r['cfg']} {r['metric']}: measured gap={r['measured_gap_pp']:+.2f} pp, simulated gap={r['simulated_gap_pp']:+.2f} pp, DiD={r['measured_minus_simulated_advantage_pp']:+.2f} pp [95% CI {r['pointwise_95_ci_low_pp']:+.2f}, {r['pointwise_95_ci_high_pp']:+.2f}]")


def publish_csv(path, rows):
    """Atomic immutable snapshots; rerunning identical summary is safe."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temporary = Path(tmp) / path.name
        v4.write_csv(temporary, rows)
        if path.exists():
            require(path.read_bytes()==temporary.read_bytes(), f'Existing summary differs: {path}')
        else:
            os.link(temporary, path)


def collect():
    # Reuse validated summaries, rather than resample or regenerate old jobs.
    base = ROOT/'c12_specteach_spectrabase_reference_pair_inputs'/'appendix_c1_c10_c12_paired_spectra.csv'
    rows, header = v4.read_csv(base)
    require(len(rows)==18 and {r['checkpoint'] for r in rows}=={'C1','C10','C12'}, 'Unexpected C1/C10/C12 summary')
    stages = ['C1','C10','C12']
    for number in TARGETS:
        stage = f'C{number}'
        label = f'c{number}_specteach_spectrabase_reference_pair'
        inputs = ROOT/(label+'_inputs')
        path = inputs/f'appendix_c{number}_paired_spectra.csv'
        if not path.exists():
            continue
        require((ROOT/(label+'_'+stage)/'comparison/finished.json').is_file(), f'{stage} completion marker missing')
        newer, columns = v4.read_csv(path)
        require(columns==header and len(newer)==6 and {r['checkpoint'] for r in newer}=={stage}, f'Unexpected summary: {path}')
        rows.extend(newer)
        stages.append(stage)
    expected = {(stage,str(g),metric) for stage in stages for g in v4.GUIDANCE for metric in ('top1','oracle10')}
    require(len(rows)==len(expected) and {(r['checkpoint'],r['cfg'],r['metric']) for r in rows}==expected and all(int(r['n_paired'])==209 for r in rows), 'Combined summary has missing, duplicate or incompatible contrasts')
    dest = ROOT/'paired_spectra_incremental_summaries'/('appendix_'+'_'.join(stage.lower() for stage in stages)+'_paired_spectra.csv')
    publish_csv(dest, rows)
    print(f'Combined {len(rows)}-row summary:',dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=tuple(f'C{i}' for i in TARGETS))
    parser.add_argument('action',choices=('inspect','prepare','prepare-early','summarize','collect'))
    args=parser.parse_args()
    configure(int(args.stage[1:]))
    try:
        {'inspect':inspect,'prepare':prepare,'prepare-early':lambda:prepare(early=True),'summarize':summarize,'collect':collect}[args.action]()
    except (ValueError,OSError,KeyError) as exc:
        raise SystemExit(f'ERROR: {exc}')
