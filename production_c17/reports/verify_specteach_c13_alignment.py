#!/usr/bin/env python3
"""Read-only independent audit of SpecTeach C80 harmonisation versus regenerated SpectraBase.

Runs on NMRbox indium from ~/spec2mol-chefnmr; uses 213 prepared SpecTeach
vectors and reference (variant 0) C80 for the 209 shared molecule IDs.

Primary validation:
 - independent reproduction of corrected SpecTeach c_80 from saved peak ppm
 - source/manifest, H1 and concatenated condition parity checks
 - before/after paired peak-overlap comparison to regenerated predicted C80
 - sensitivity: no-wrap shifts -2..2 and masking bins 23..27

NO GPU inference, file modification, or full-HDF5 hashing. Reads only 209
small HDF5 datasets, not every molecule or variant. Outputs a new report folder.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv, hashlib, json, math, shutil
from pathlib import Path

import numpy as np
import h5py

LOW, HIGH, NBINS = 3.42, 231.3, 80
SHIFTS = (-2, -1, 0, 1, 2)
EXPECTED_MOLECULES = 213
EXPECTED_OVERLAP = 209
EXPECTED_MISSING = {'0527007', '1680052', '1680054', '1680055'}


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def assert_binary(a, label):
    a = np.asarray(a)
    if a.shape != (80,) or not np.isfinite(a).all() or not np.isin(a, [0, 1]).all():
        raise ValueError(f'{label}: expected finite binary 80-vector, got {a.shape}')
    return a.astype(bool)


def bin80(shift):
    shift = float(shift)
    if not (LOW <= shift <= HIGH):
        raise ValueError(f'Invalid ppm {shift}: expected {LOW}..{HIGH}')
    return min(79, max(0, int(math.floor(80 * (shift - LOW) / (HIGH - LOW)))))


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f'Empty CSV: {path}')
    return rows


def save_csv(path, rows):
    if not rows:
        raise RuntimeError(f'Refusing empty output {path.name}')
    with path.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def shift_vec(a, k):
    v = np.zeros(80, dtype=bool)
    if k == 0:
        return a.copy()
    if k > 0:
        v[k:] = a[:-k]
    else:
        v[:k] = a[-k:]
    return v


def metrics(a,b,shift=0,masked=False):
    a = shift_vec(a,shift)
    b = b.copy()
    if masked:
        a[23:28] = False
        b[23:28] = False
    tp = int(np.sum(a & b)); na=int(a.sum()); nb=int(b.sum())
    precision=tp/na if na else (1.0 if nb==0 else 0.0)
    recall=tp/nb if nb else (1.0 if na==0 else 0.0)
    f1=2*tp/(na+nb) if na+nb else 1.0
    return dict(f1=float(f1),intersection=tp,specteach_bins=na,spectrabase_bins=nb,
                precision=float(precision),recall=float(recall),exact_match=int(np.array_equal(a,b)))


def summary_stats(arr):
    a=np.asarray(arr,dtype=float)
    return {'n':int(len(a)),'mean':float(np.mean(a)), 'median':float(np.median(a)),
            'min':float(np.min(a)), 'max':float(np.max(a))}


def bootstrap_delta(delta, reps, seed):
    rng=np.random.default_rng(seed)
    means=[];medians=[]
    for chunk_start in range(0,reps,500):
        k=min(500,reps-chunk_start)
        idx=rng.integers(0,len(delta),size=(k,len(delta)))
        sampled=delta[idx]
        means.extend(np.mean(sampled,axis=1))
        medians.extend(np.median(sampled,axis=1))
    return {
      'paired_mean_delta_f1':float(np.mean(delta)),
      'mean_delta_ci95':[float(x) for x in np.quantile(means,[.025,.975])],
      'paired_median_delta_f1':float(np.median(delta)),
      'median_delta_ci95':[float(x) for x in np.quantile(medians,[.025,.975])],
      'n_improved':int(np.sum(delta>1e-12)),
      'n_worsened':int(np.sum(delta<-1e-12)),
      'n_unchanged':int(np.sum(abs(delta)<=1e-12)),
      'bootstrap_replicates':int(reps),'seed':int(seed)
    }


def load_manifest(folder, label):
    manifest = folder/'manifest.csv'
    entries=read_rows(manifest)
    required={'dataset_id','pilot_position'}
    if not required.issubset(entries[0]):
        raise ValueError(f'{label} missing manifest columns {required-set(entries[0])}')
    if len(entries)!=EXPECTED_MOLECULES:
        raise ValueError(f'{label} manifest: expected 213 entries; got {len(entries)}')
    mids=[]
    for ix, row in enumerate(entries):
        mid=str(row['dataset_id']).strip().zfill(7)
        if not mid.isdigit() or int(row['pilot_position'])!=ix:
            raise ValueError(f'{label} manifest identity/order mismatch at row {ix}: {row}')
        if 'source_molecule_id' in row and row['source_molecule_id'].strip():
            if str(row['source_molecule_id']).zfill(7)!=mid:
                raise ValueError(f'{label} different dataset_id and source_molecule_id for {mid}')
        mids.append(mid)
    if len(set(mids))!=len(mids):
        raise ValueError(f'Duplicate molecule ID in {label}')
    return entries, mids


def read_2d(folder, relpath, shape):
    f=folder/relpath
    if not f.is_file():
        raise FileNotFoundError(f)
    a=np.load(f, mmap_mode='r', allow_pickle=False)
    if a.shape!=shape:
        raise ValueError(f'{f}: expected shape {shape}, got {a.shape}')
    if not np.isfinite(a).all():
        raise ValueError(f'Non-finite data in {f}')
    return a


def source_verification(root, original_dir, corrected_dir, rows, ids, old, new):
    records=read_rows(corrected_dir/'validation/c13_peak_assignments.csv')
    have=defaultdict(list)
    for r in records:
        if not {'molecule_id','measurement_index','original_bin','peak_ppm','new_bin','peak_index_c10k'}.issubset(r):
            raise ValueError('Peak assignments CSV is missing required audit fields')
        if int(r['measurement_index'])!=0:
            continue  # separate additional spectra are outside the primary 213-molecule check
        mid=str(r['molecule_id']).strip().zfill(7)
        if mid not in ids:
            raise ValueError(f'Audit contains unexpected primary molecule ID {mid}')
        ppm=float(r['peak_ppm']); stored_bin=int(r['new_bin']); expected_bin=bin80(ppm)
        if expected_bin!=stored_bin:
            raise ValueError(f'Wrong saved new bin for {mid}: ppm={ppm}, saved {stored_bin}, expected {expected_bin}')
        have[mid].append(r)
    if len(have)!=len(ids):
        raise ValueError(f'Only {len(have)} of {len(ids)} molecules appear in primary audit')
    audit=[]
    for i,mid in enumerate(ids):
        rlist=have[mid]
        recorded_old={int(r['original_bin']) for r in rlist}
        actual_old=set(np.flatnonzero(old[i]))
        if recorded_old!=actual_old:
            raise ValueError(f'{mid}: original occupied bins do not equal those in the audit')
        expected_new={bin80(r['peak_ppm']) for r in rlist}
        actual_new=set(np.flatnonzero(new[i]))
        if expected_new!=actual_new:
            raise ValueError(f'{mid}: corrected c80 differs from independently re-encoded recorded peak ppm')
        audit.append({'molecule_id':mid,'original_bins':len(actual_old),
                      'corrected_bins':len(actual_new),'recorded_peak_assignments':len(rlist),
                      'changed_bin_positions':int(np.sum(old[i]!=new[i])),
                      'exact_peak_rebin_verified':1})
    # Independent checks: both prepared manifests identical and each condition vector matches components.
    o_rows,o_ids=load_manifest(original_dir, 'original')
    if o_ids!=ids:
        raise ValueError('Original and corrected SpecTeach manifests have mismatched molecule order')
    for i,(o,n) in enumerate(zip(o_rows,rows)):
        if o!=n:
            raise ValueError(f'Original and corrected manifests differ at row {i}')
    h_old=read_2d(original_dir,'spectra/h1_10000.npy',(213,10000))
    h_new=read_2d(corrected_dir,'spectra/h1_10000.npy',(213,10000))
    if not np.array_equal(h_old,h_new):
        raise ValueError('1H spectra changed in corrected dataset')
    for folder,h,c in ((original_dir,h_old,old),(corrected_dir,h_new,new)):
        cond=read_2d(folder,'spectra/condition_10080.npy',(213,10080))
        if not np.array_equal(cond[:,:10000],h) or not np.array_equal(cond[:,10000:],c):
            raise ValueError(f'{folder}: condition_10080 is not a concatenation of H1 and C13')
    # Source HDF5 optional: trusted path recorded in provenance; only 213 rows read.
    source_note={'attempted':False,'verified':False,'path':None,'note':'Source HDF5 not available; checked saved peak assignments and preserved arrays instead'}
    provenance=corrected_dir/'validation/c13_rebin_provenance.json'
    if provenance.is_file():
        pr=json.loads(provenance.read_text())
        recorded_path=pr.get('original_source_h5')
        if recorded_path and Path(recorded_path).is_file():
            src=Path(recorded_path)
            source_note={'attempted':True,'verified':True,'path':str(src),'note':'Source c_10k indices, intensities and original c_80 verified'}
            axis=np.linspace(-20.0,230.0,10000)
            with h5py.File(src,'r') as h5:
                for i,mid in enumerate(ids):
                    if mid not in h5:
                        raise ValueError(f'Source HDF5 missing {mid}')
                    p=h5[mid]
                    if not np.array_equal(assert_binary(p['spectra/c_80'][0],mid),old[i]):
                        raise ValueError(f'{mid}: official source c80 differs from original prepared')
                    c10k=p['spectra/c_10k'][0]
                    for r in have[mid]:
                        idx=int(r['peak_index_c10k'])
                        if not 0 <= idx<10000 or abs(float(axis[idx])-float(r['peak_ppm']))>1e-6:
                            raise ValueError(f'{mid}: peak ppm/coordinate parity failure')
                        if 'peak_relative_intensity' in r:
                            expected=float(r['peak_relative_intensity'])
                            if not np.isclose(c10k[idx], expected,rtol=1e-5,atol=1e-6):
                                raise ValueError(f'{mid}: c10k stored intensity disagrees with source')
    return audit,source_note


def load_spectrabase(path,ids, allow_any_count=False):
    found={};missing=[];shape_counts=Counter()
    with h5py.File(path,'r') as h5:
        for mid in ids:
            key=f'{mid}/spectra/c_80'
            if key not in h5:
                missing.append(mid)
                continue
            dset=h5[key]
            shape_counts[str(dset.shape)]+=1
            if dset.shape!=(11,80):
                raise ValueError(f'{key}: expected frozen (11,80) array, got {dset.shape}. Wrong HDF5?')
            # Only the reference spectrum, not the 10 augmented variants
            found[mid]=assert_binary(dset[0],f'SpectraBase reference {mid}')
    if not allow_any_count and (len(found)!=EXPECTED_OVERLAP or set(missing)!=EXPECTED_MISSING):
        raise ValueError(f'Expected exactly 209 shared molecules and the historical four absent IDs {sorted(EXPECTED_MISSING)}; found {len(found)}, missing {missing}. Check source provenance.')
    return found,missing,dict(shape_counts)


def calculate(ids,old,new,sb,masked=False):
    details=[];summary=[];shift_counts=[]
    for mid in ids:
        ix=ids.index(mid)  # n<=213; transparent ID-order lookup
        a=assert_binary(old[ix],f'old {mid}')
        c=assert_binary(new[ix],f'corrected {mid}')
        target=sb[mid]
        oscore=metrics(a,target,masked=masked)
        cscore=metrics(c,target,masked=masked)
        row={'molecule_id':mid,'masked_bins_23_27':int(masked),
             'f1_original':oscore['f1'],'f1_corrected':cscore['f1'],
             'delta_f1':cscore['f1']-oscore['f1'],
             'original_exact_match':oscore['exact_match'],
             'corrected_exact_match':cscore['exact_match'],
             'overlap_original':oscore['intersection'],'overlap_corrected':cscore['intersection'],
             'specteach_old_bin_count':oscore['specteach_bins'],
             'specteach_new_bin_count':cscore['specteach_bins'],
             'spectrabase_bin_count':oscore['spectrabase_bins'],
             'n_changed_positions':int(np.sum(a!=c)),
             'old_bin_indices':';'.join(map(str,np.flatnonzero(a))),
             'corrected_bin_indices':';'.join(map(str,np.flatnonzero(c))),
             'spectrabase_bin_indices':';'.join(map(str,np.flatnonzero(target)))}
        for label,arr in [('old',a),('corrected',c)]:
            f_by_shift=[]
            for sh in SHIFTS:
                value=metrics(arr,target,shift=sh,masked=masked)['f1']
                row[f'f1_{label}_shift_{sh:+d}']=value
                f_by_shift.append(value)
            best=np.max(f_by_shift)
            best_inds=[sh for sh,val in zip(SHIFTS,f_by_shift) if abs(val-best)<1e-12]
            row[f'{label}_best_shift']='tie' if len(best_inds)>1 else str(best_inds[0])
        details.append(row)
    for label in ['old','corrected']:
        for sh in SHIFTS:
            fvals=np.asarray([r[f'f1_{label}_shift_{sh:+d}'] for r in details],dtype=float)
            summary.append({'source':label,'masked_bins_23_27':int(masked),'shift':sh,
                            'n_molecules':len(details),'mean_f1':float(fvals.mean()),
                            'median_f1':float(np.median(fvals)),
                            'n_exact_match_at_zero_shift':int(sum(r['original_exact_match' if label=='old' else 'corrected_exact_match'] for r in details)) if sh==0 else '',
                            'n_best_shift_unique':int(sum(r[f'{label}_best_shift']==str(sh) for r in details))})
        for s in list(SHIFTS)+['tie']:
            shift_counts.append({'source':label,'masked_bins_23_27':int(masked),'best_shift':s,
                                 'n_molecules':int(sum(r[f'{label}_best_shift']==str(s) for r in details))})
    return details,summary,shift_counts


def plot_results(per_mol,path,bootstrap):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    originals=np.array([r['f1_original'] for r in per_mol])
    corrected=np.array([r['f1_corrected'] for r in per_mol])
    delta=corrected-originals
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.5),constrained_layout=True)
    axes[0].scatter(originals,corrected,s=24,alpha=.66)
    axes[0].plot([0,1],[0,1],'--',lw=1.2,color='#525e66')
    axes[0].set(xlim=(-.03,1.03),ylim=(-.03,1.03),xlabel='Original SpecTeach vs SpectraBase F1',
                ylabel='Corrected SpecTeach vs SpectraBase F1',title='A  Paired molecule-level agreement')
    axes[0].set_aspect('equal', adjustable='box')
    axes[0].grid(alpha=.15)
    bins=np.linspace(-1,1,41)
    axes[1].hist(delta,bins=bins,color='#477c95',edgecolor='white')
    axes[1].axvline(0,color='#59636b',lw=1.3,ls='--')
    axes[1].axvline(bootstrap['paired_mean_delta_f1'],color='#ab593c',lw=1.4,label='Mean paired change')
    axes[1].set(xlabel='Corrected − original F1',ylabel='Molecules',title='B  Change in occupied-bin overlap')
    axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle(f'Experimental SpecTeach C80 harmonisation | {len(per_mol)} shared molecular identities',fontsize=12)
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'),dpi=180,bbox_inches='tight')
    plt.close(fig)


def run(args):
    root=args.root.expanduser().resolve()
    original=(root/args.original_dir).resolve()
    corrected=(root/args.corrected_dir).resolve()
    regenerated=(root/args.regenerated_h5).resolve()
    out=(root/args.out_dir).resolve()
    required=[original/'manifest.csv',corrected/'manifest.csv',
        original/'spectra/c13_80.npy', corrected/'spectra/c13_80.npy',
        corrected/'validation/c13_peak_assignments.csv', regenerated]
    missing=[str(p) for p in required if not p.is_file()]
    print('=== SpecTeach vs regenerated SpectraBase / 13C harmonisation ===')
    print('Original prepared SpecTeach:',original)
    print('Corrected SpecTeach:',corrected)
    print('Regenerated SpectraBase:',regenerated)
    print('Report directory:',out)
    print('Source existence:', 'PASS' if not missing else 'INCOMPLETE')
    if missing:
        for m in missing:print('  MISSING:',m)
        raise SystemExit('Stop: please supply --root/--*-dir paths matching the original experiment.')
    if args.inspect:
        for p in required:
            print(' ',p.stat().st_size,'bytes',p)
        return
    if out.exists():
        raise FileExistsError(f'Report output already exists; refusing to overwrite: {out}')
    # Only write outputs after all source parity checks have passed.
    entries,ids=load_manifest(corrected,'corrected')
    old=read_2d(original,'spectra/c13_80.npy',(213,80))
    new=read_2d(corrected,'spectra/c13_80.npy',(213,80))
    for i,mid in enumerate(ids):
        assert_binary(old[i],f'original {mid}')
        assert_binary(new[i],f'corrected {mid}')
    audit,source_note=source_verification(root,original,corrected,entries,ids,old,new)
    print('PASS: 213/213 corrected vectors exactly reproduce stored peak-position mapping')
    print('PASS: H1 arrays and concatenated condition vectors preserved')
    if source_note['verified']:print('PASS: original source HDF5 peak-index/ppm parity')
    sb,missing,shapes=load_spectrabase(regenerated,ids,allow_any_count=args.allow_any_overlap)
    shared=[mid for mid in ids if mid in sb]
    print(f'Overlap: {len(shared)}/213 molecule IDs; absent in regenerated SpectraBase: {missing}')
    raw,summ,counts=calculate(shared,old,new,sb,masked=False)
    masked,msumm,mcounts=calculate(shared,old,new,sb,masked=True)
    delta=np.array([r['delta_f1'] for r in raw],dtype=float)
    boot=bootstrap_delta(delta,args.bootstrap,args.seed)
    score_old=np.array([r['f1_original'] for r in raw])
    score_new=np.array([r['f1_corrected'] for r in raw])
    exact_old=sum(r['original_exact_match'] for r in raw)
    exact_new=sum(r['corrected_exact_match'] for r in raw)
    result={'created_utc':utc(),'verification':{'n_primary':213,'independent_reencoding_verified':len(audit),
              'original_vectors_changed':sum(r['n_changed_positions']>0 for r in raw),
              'source_h5_parity':source_note,'h1_and_conditions_unchanged':True},
      'comparison':{'n_shared':len(shared),'n_missing':len(missing),'missing_ids':missing,
        'spectrabase_variant_used':0,'spectrabase_shapes':shapes,
        'original_f1':summary_stats(score_old),'corrected_f1':summary_stats(score_new),
        'original_exact_c80_matches':int(exact_old),'corrected_exact_c80_matches':int(exact_new),
        'paired_change':boot,
        'note':'Cross-dataset peak occupancy is not exact ground truth: SpecTeach experimental, SpectraBase predicted.'},
      'inputs':{str(k):{'path':str(v),'bytes':v.stat().st_size}
                 for k,v in {'original_manifest':original/'manifest.csv','original_array':original/'spectra/c13_80.npy',
                 'corrected_manifest':corrected/'manifest.csv','corrected_array':corrected/'spectra/c13_80.npy',
                 'peak_audit':corrected/'validation/c13_peak_assignments.csv',
                 'regenerated_hdf5':regenerated}.items()},
      'small_input_sha256':{str(k):sha256(v) for k,v in {'original_manifest':original/'manifest.csv',
          'corrected_manifest':corrected/'manifest.csv', 'original_array':original/'spectra/c13_80.npy',
          'corrected_array':corrected/'spectra/c13_80.npy',
          'peak_audit':corrected/'validation/c13_peak_assignments.csv'}.items()},
      'hypothesis':'A successful harmonisation should align experimental peaks with the intended 80-bin coordinate grid; external F1 improvement is a diagnostic and is not guaranteed by correct binning.'}
    out.mkdir(parents=True)
    save_csv(out/'rebin_internal_verification.csv',audit)
    save_csv(out/'matched_molecules_original_vs_corrected.csv',raw)
    save_csv(out/'matched_molecules_masked_23to27.csv',masked)
    save_csv(out/'bin_shift_summary.csv',summ+msumm)
    save_csv(out/'best_shift_counts.csv',counts+mcounts)
    (out/'comparison_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['SpecTeach C13 rebin / SpectraBase validation',f'created_utc: {utc()}',
      f'Corrected source peak positions reproduce corrected c80: {len(audit)}/213 PASS',
      'Proton and concatenated-condition inputs preserve exact parity: PASS',
      f'Original source HDF5 peak parity: {source_note["verified"]} ({source_note["note"]})',
      f'Overlapping molecules: {len(shared)}; missing regenerated IDs: {", ".join(missing)}',
      f'F1 original mean/median: {score_old.mean():.6f} / {np.median(score_old):.6f}',
      f'F1 corrected mean/median: {score_new.mean():.6f} / {np.median(score_new):.6f}',
      f'Paired mean change corrected-original: {boot["paired_mean_delta_f1"]:+.6f}',
      f'Paired mean 95% bootstrap CI: {boot["mean_delta_ci95"]}',
      f'Paired median change: {boot["paired_median_delta_f1"]:+.6f}',
      f'Molecules improved/worsened/unchanged: {boot["n_improved"]}/{boot["n_worsened"]}/{boot["n_unchanged"]}',
      f'Exact C80 matches original/corrected: {exact_old}/{exact_new}',
      'Zero-shift and ±1/±2 bin sensitivities: see bin_shift_summary.csv and best_shift_counts.csv',
      'Interpretation caution: predicted vs experimental peak lists are not expected to be exactly identical.']
    (out/'README_findings.txt').write_text('\n'.join(lines)+'\n')
    try:
        plot_results(raw,out/'c13_before_after_alignment',boot)
    except ImportError:
        print('Matplotlib not installed: CSV/JSON data exported; figure omitted')
    archive=shutil.make_archive(str(out),'zip',root_dir=out)
    print('\n'.join(lines))
    print('REPORT_ZIP:',archive)
    print('No input files modified; no whole-HDF5 hashing performed.')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--root',type=Path,default=Path.home()/'spec2mol-chefnmr')
    parser.add_argument('--original-dir',type=Path,default=Path('data/external_evaluation/specteach_chefnmr_graph_v1'))
    parser.add_argument('--corrected-dir',type=Path,default=Path('data/external_evaluation/specteach_chefnmr_graph_rebinned_v1'))
    parser.add_argument('--regenerated-h5',type=Path,default=Path('data/molecules.h5'))
    parser.add_argument('--out-dir',type=Path,default=Path('reports/specteach_c13_rebin_vs_spectrabase_20261126'))
    parser.add_argument('--bootstrap',type=int,default=20000)
    parser.add_argument('--seed',type=int,default=20261126)
    parser.add_argument('--inspect',action='store_true',help='Read-only existence/size preflight; no results computed')
    parser.add_argument('--allow-any-overlap',action='store_true',help='Test mode; production requires exactly 209 matched IDs')
    run(parser.parse_args())

if __name__=='__main__':
    main()
