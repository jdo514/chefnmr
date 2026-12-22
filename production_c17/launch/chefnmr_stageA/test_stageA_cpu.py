#!/usr/bin/env python3
"""CPU-only mock data/extraction and metric tests; does not touch production files."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
from rdkit import Chem

import extract_stageA_val100 as ext
import run_structure_identification_stageA as evaluator
import compare_stageA as comparison


def run():
    with tempfile.TemporaryDirectory(prefix='chefnmr_stageA_test_') as tmp:
        base=Path(tmp)
        spl=base/'selections/benchmark_molecule_disjoint_v1'
        spl.mkdir(parents=True)
        train=np.arange(100000,227481,dtype=np.int32)
        val=np.arange(2000000,2014165,dtype=np.int32)
        np.save(spl/'train.npy',train)
        np.save(spl/'val.npy',val)
        audit={k:0 for k in ('benchmark_exact_structure_overlap_train',
            'benchmark_exact_structure_overlap_val','train_val_structure_identity_overlap',
            'previously_trained_validation_overlap')}
        (spl/'manifest.json').write_text(json.dumps({
            'selection_name':'benchmark_molecule_disjoint_v1',
            'train_molecules':len(train),'validation_molecules':len(val),
            'split_file_sha256':{'train':ext.checksum(spl/'train.npy'),'val':ext.checksum(spl/'val.npy')},
            'audit':audit
        }))
        chosen,_,_=ext.pick_frozen_cohort(spl,2)
        assert not set(chosen).intersection(set(map(int,train)))
        assert ext.pick_frozen_cohort(spl,2)[0]==chosen
        (base/'data').mkdir()
        with h5py.File(base/'data/molecules.h5','w') as h5:
            for mid,smiles in zip(chosen,['CCO','CCN']):
                g=h5.create_group(f'{mid:07d}')
                g.attrs['smiles']=smiles
                sp=g.create_group('spectra')
                h=np.zeros((11,10000),np.float32)
                h[:,100]=1.0
                c=np.zeros((11,80),np.float32)
                c[:,8]=1
                sp.create_dataset('h_10k',data=h)
                sp.create_dataset('c_80',data=c)
                mol=Chem.AddHs(Chem.MolFromSmiles(smiles))
                syms=[a.GetSymbol() for a in mol.GetAtoms()]
                decoder=['C','H','N','O']
                oh=np.zeros((len(syms),4),np.float32)
                for i,s in enumerate(syms):oh[i,decoder.index(s)]=1
                atom=g.create_group('atom_features')
                atom.create_dataset('atom_mask',data=np.ones(len(syms),np.float32))
                atom.create_dataset('atom_one_hot',data=oh)
                atom.create_dataset('atom_decoder',data=np.asarray([x.encode() for x in decoder]))
        subprocess.run([sys.executable,str(Path(ext.__file__).resolve()),'--base',str(base),'--n','2','--dry-run'],check=True,capture_output=True)
        subprocess.run([sys.executable,str(Path(ext.__file__).resolve()),'--base',str(base),'--n','2'],check=True,capture_output=True)
        out=base/'data/external_evaluation/stageA_disjoint_val100_v1'
        loaded=evaluator.load_datasets([('stageA_test',out)])
        assert len(loaded)==2
        with (out/'manifest.csv').open() as f:
            for item in csv.DictReader(f):
                assert item['frozen_split']=='benchmark_molecule_disjoint_v1/val'
        # Include all model aliases, both conditions/orders, 10 candidates per case.
        testfile=base/'candidates.csv'
        models=('stage1_reference','stage1_augmented','stage2_epoch723','stage2_epoch1406')
        with testfile.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=evaluator.RAW_FIELDS);w.writeheader()
            for item in loaded:
                for model in models:
                    for cond in ('experimental','zero'):
                        for order in ('shuffled','native'):
                            for rank in range(1,11):
                                exact=int(model=='stage2_epoch1406' and cond=='experimental' and rank==1)
                                w.writerow(dict(dataset='stageA_test',molecule_id=item['id'],dataset_row='',model=model,
                                    condition=cond,atom_order=order,candidate=rank,seed=1,guidance=0,steps=50,
                                    target_smiles=item['target_smiles'],target_canonical=item['canonical'],
                                    predicted_smiles='',predicted_largest_fragment='',valid_full=exact,
                                    valid_fragment=0,exact_graph_match=exact,formula_match=exact,tanimoto=float(exact),
                                    n_atoms=len(item['symbols'])))
        comparison.calculate(testfile,base/'analysis')
        with (base/'analysis/stageA_paired_effects.csv').open() as f: paired=list(csv.DictReader(f))
        assert any(x['comparison']=='stage2_epoch1406_minus_stage2_epoch723' and x['condition_or_model']=='experimental' and x['metric']=='top1_exact' and float(x['mean_delta'])==1 for x in paired)
        assert any(x['type']=='conditions' and x['condition_or_model']=='stage2_epoch1406' and x['metric']=='top1_exact' and float(x['mean_delta'])==1 for x in paired)
        print('STAGE_A_CPU_TEST_PASS: frozen split selection, HDF5 extraction, SDF integrity, evaluator data loader, paired metrics')


if __name__=='__main__':run()
