#!/usr/bin/env python3
"""Read-only alignment audit for Spec2Mol/ChefNMR: training, SpecTeach and BMRB100.

Required: numpy, h5py. Does not run models, edit files or overwrite datasets.
Optional --bmrb-raw recomputes ALL BMRB80 and H10k arrays from frozen peak lists/H28k.
Optional --train-h5 inspects a sample of actual regenerated training HDF5 rows.
Optional --converter-script compares its SHA256 with BMRB conversion provenance.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
import h5py
import numpy as np

LO, HI, NB = 3.42, 231.3, 80
HLO, HHI, NH = -2., 10., 10000

def sha256(p):
    d = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''): d.update(b)
    return d.hexdigest()

def c80(shifts):
    shifts = np.asarray(shifts, dtype=np.float64)
    if not np.isfinite(shifts).all(): raise ValueError('nonfinite ppm shifts')
    out = np.zeros(NB, dtype=np.float32)
    for ppm in shifts:
        if not LO <= ppm <= HI: continue
        idx = NB - 1 if ppm == HI else int(np.floor((float(ppm)-LO)/(HI-LO)*NB))
        out[max(0,min(NB-1,idx))] = 1
    return out

def norm_resample(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y,dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape: raise ValueError('nonmatching source arrays')
    if not (np.isfinite(x).all() and np.isfinite(y).all()): raise ValueError('nonfinite source')
    order = np.argsort(x)
    a = np.interp(np.linspace(HLO, HHI, NH), x[order], y[order], left=0., right=0.)
    mx = float(np.max(np.abs(a)))
    return (a/mx if mx else a).astype(np.float32)

def load_ds(path, name, n):
    with (path/'manifest.csv').open(newline='') as fh: rows=list(csv.DictReader(fh))
    assert len(rows)==n, f'{name}: expected {n} rows, got {len(rows)}'
    ids=[r['dataset_id'] for r in rows]
    assert len(set(ids))==n, f'{name}: duplicate IDs'
    a={k:np.load(path/'spectra'/f,allow_pickle=False) for k,f in
       [('h','h1_10000.npy'),('c','c13_80.npy'),('condition','condition_10080.npy')]}
    for key,shape in [('h',(n,NH)),('c',(n,NB)),('condition',(n,NH+NB))]:
        assert a[key].shape==shape and a[key].dtype==np.float32 and np.isfinite(a[key]).all(),f'{name}:{key} shape/type/finite fail'
    assert np.isin(a['c'],[0,1]).all(),f'{name}: nonbinary C13'
    assert np.array_equal(a['condition'][:,:NH],a['h']),f'{name}: H1 != combined condition'
    assert np.array_equal(a['condition'][:,NH:],a['c']),f'{name}: C13 != combined condition'
    mx=np.max(np.abs(a['h']),axis=1)
    assert np.all(mx<=1.0001), f'{name}: H1 > normalized range'
    print(f'{name:25s} PASS  n={n}  h={a["h"].shape}  c={a["c"].shape}  '
          f'H1 negative molecules={int((a["h"]<0).any(axis=1).sum())}  '
          f'H1 maxabs median={np.median(mx):.6f}  '
          f'C13 occupied mean={a["c"].sum(axis=1).mean():.3f}')
    return rows, ids, a

def cosine(x,y):
    den=float(np.linalg.norm(x)*np.linalg.norm(y))
    return float(np.dot(x,y)/den) if den>0 else float('nan')

def audit_specteach(src, ids, old, new):
    print('\n--- SpecTeach unchanged identities and 1H ---')
    assert old[0]==new[0] and ids==[r['dataset_id'] for r in old[0]],'SpecTeach manifest/order changed'
    assert np.array_equal(old[2]['h'],new[2]['h']), 'SpecTeach 1H CHANGED'
    changed=np.any(old[2]['c']!=new[2]['c'],axis=1)
    print(f'PASS manifest exact, H1 bitwise-identical for {len(ids)} molecules; '
          f'C13 changed {int(changed.sum())}/{len(ids)}')
    if src is None:
        print('SKIP source HDF5/H28K comparison (provide --specteach-source)')
        return
    fwd,rev=[],[]
    ppm28=-2.+np.arange(28000,dtype=np.float64)*0.0005
    with h5py.File(src,'r') as h5:
        for i,mid in enumerate(ids):
            g=h5[mid]
            raw_h=np.asarray(g['spectra/h_10k'][0],dtype=np.float32)
            raw_c=np.asarray(g['spectra/c_80'][0],dtype=np.float32)
            assert np.array_equal(raw_h,old[2]['h'][i]),f'{mid}: H1 differs from original HDF5'
            assert np.array_equal(raw_c,old[2]['c'][i]),f'{mid}: old C13 differs from original HDF5'
            if 'spectra/h_28k' in g:
                h28=np.asarray(g['spectra/h_28k'][0],dtype=np.float64)
                if h28.shape==(28000,):
                    fwd.append(cosine(raw_h,norm_resample(ppm28,h28)))
                    rev.append(cosine(raw_h,norm_resample(ppm28,h28[::-1])))
    print(f'PASS HDF5 original H1/C13 parity for all {len(ids)} SpecTeach molecules')
    valid=np.isfinite(fwd)&np.isfinite(rev)
    if np.any(valid):
        fwd=np.asarray(fwd)[valid];rev=np.asarray(rev)[valid]
        print('H28K -> H10K orientation DIAGNOSTIC (not an exact preprocessing-parity test):')
        print(f'  Ascending median cosine={np.median(fwd):.5f}; reversed={np.median(rev):.5f}; '
              f'ascending better={int((fwd>rev).sum())}/{len(fwd)}')
        if np.median(fwd)<=np.median(rev):
            print('  REVIEW: reversed axis hypothesis is not excluded by H28K comparison')
        else:
            print('  ASCENDING orientation favored; different preprocessing can still affect cosine')

def audit_bmrb_raw(src, rows, dst):
    print('\n--- BMRB100 source-level exact recomputation ---')
    with (src/'manifest.csv').open(newline='') as f: rawrows=list(csv.DictReader(f))
    raw_idx={r['dataset_id']:r for r in rawrows}
    raw_ppm=np.load(src/'1h/ppm.npy',allow_pickle=False)
    raw_h=np.load(src/'1h/spectra.npy',mmap_mode='r',allow_pickle=False)
    expected=-2.+np.arange(28000,dtype=np.float64)*0.0005
    assert np.allclose(raw_ppm,expected,atol=1e-10,rtol=0), 'BMRB original 1H axis != ascending -2:12, 0.0005 step'
    with np.load(src/'13c/peak_lists.npz',allow_pickle=False) as carbon:
        for i,r in enumerate(rows):
            orig=raw_idx[r['dataset_id']]
            hi=int(orig['h1_array_row']);key=orig['c13_peak_key']
            h=norm_resample(raw_ppm,raw_h[hi]);c=c80(carbon[key])
            assert np.array_equal(h,dst['h'][i]),f'BMRB H1 mismatch {r["dataset_id"]}; maxdiff={np.max(np.abs(h-dst["h"][i]))}'
            assert np.array_equal(c,dst['c'][i]),f'BMRB C13 mismatch {r["dataset_id"]}'
    print(f'PASS {len(rows)} BMRB100: exact H1 and C13 recomputation from original experimental data')

def audit_training(path, limit):
    print('\n--- Regenerated SpectraBase HDF5 spot audit ---')
    n=0; h_ext=[]; c_occ=[]
    with h5py.File(path,'r') as f:
        for mid in f.keys():
            if not mid.isdigit() or f'{mid}/spectra/h_10k' not in f or f'{mid}/spectra/c_80' not in f:continue
            h=np.asarray(f[f'{mid}/spectra/h_10k'][()])
            c=np.asarray(f[f'{mid}/spectra/c_80'][()])
            assert h.shape==(11,NH) and c.shape==(11,NB),f'train {mid}: {h.shape},{c.shape}'
            assert np.isfinite(h).all() and np.isfinite(c).all() and np.isin(c,[0,1]).all(),f'train {mid}: invalid values'
            assert np.max(np.abs(h))<=1.0001,f'train {mid}: H1 outside normalized range'
            h_ext.append(float(np.max(np.abs(h[0])))); c_occ.append(int(np.count_nonzero(c[0])))
            n+=1
            if n>=limit:break
    assert n>0,'No SpectraBase molecules with expected datasets'
    print(f'PASS {n} training molecules: H1 (11,10000) / C13 (11,80) binary; '
          f'H1 ref maxabs median={np.median(h_ext):.6f}; C13 ref occupied mean={np.mean(c_occ):.3f}')
    print('NOTE: HDF5 shapes cannot prove ppm axis or discretization; converter provenance is required.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--specteach-source',type=Path,default=None,help='Original real-specteach/molecules.h5')
    p.add_argument('--bmrb-raw',type=Path,default=None,help='Frozen bmrb100_experimental root (with 1h/ and 13c/)')
    p.add_argument('--train-h5',type=Path,default=None,help='Regenerated SpectraBase molecules.h5 (optional)')
    p.add_argument('--training-sample',type=int,default=100)
    p.add_argument('--converter-script',type=Path,default=None,help='Original run_chefnmr_full_conversion.py')
    a=p.parse_args();root=a.root.expanduser().resolve()
    base=root/'data/external_evaluation'
    old=load_ds(base/'specteach_chefnmr_graph_v1','SpecTeach original',213)
    new=load_ds(base/'specteach_chefnmr_graph_rebinned_v1','SpecTeach corrected',213)
    bmrb=load_ds(base/'bmrb100_chefnmr_full_v1','BMRB100 prepared',79)
    src=a.specteach_source or (base/'specteach_original_molecules.h5')
    audit_specteach(src if src.is_file() else None,old[1],old,new)
    bmconf=base/'bmrb100_chefnmr_full_v1/conversion_config.json'
    if bmconf.is_file():
        conf=json.loads(bmconf.read_text())
        print('\n--- BMRB100 saved production provenance ---')
        print('  converter hash:',conf.get('production_converter_sha256'))
        print('  source functions:',conf.get('imported_functions',conf.get('production_functions','[see conversion_config.json]')))
        print('  C13 metadata:',json.dumps(conf.get('c13_grid',conf.get('c13',{})),sort_keys=True))
        if a.converter_script is not None:
            actual=sha256(a.converter_script.expanduser())
            expected=conf.get('production_converter_sha256')
            assert expected==actual, f'BMRB conversion source hash MISMATCH: {actual} != {expected}'
            print('  PASS exact conversion script SHA256 matches BMRB provenance')
    if a.bmrb_raw: audit_bmrb_raw(a.bmrb_raw.expanduser().resolve(),bmrb[0],bmrb[2])
    else:print('\nBMRB exact source-array recomputation: NOT CHECKED (optional --bmrb-raw)')
    if a.train_h5:audit_training(a.train_h5.expanduser().resolve(),a.training_sample)
    else: print('SpectraBase training HDF5 spot audit: NOT CHECKED (optional --train-h5)')
    print('\nAUDIT COMPLETED. Report only exact PASS statements as proofs; source/axis checks marked SKIP are not independently verified.')

if __name__=='__main__':main()
