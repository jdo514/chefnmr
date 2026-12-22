# Stage B v1 — experimental BMRB100 transfer pilot (20 molecules)

**Purpose:** Compare frozen augmented ChefNMR checkpoints at epochs 723 and 1406 on REAL 1H/13C BMRB100 spectra. No model training or checkpoint modification. Primary is guidance=2, shuffled atom order, 10 candidates, 50 steps, paired full NMR versus zero; guidance=0 and native order are sensitivity controls.

Do **not** compare Stage A synthetic percentages and Stage B experimental percentages as an unpaired causal augmentation effect: the molecule panels differ.

**Data:** `data/external_evaluation/bmrb100_chefnmr_pilot_v1`, the existing immutable experimental BMRB100 20-molecule pilot, prepared previously using `convert_bmrb100_chefnmr_pilot_v1.py`. Do not regenerate or edit spectra for this test. `experimental` in the CLI is the full paired input mode; here the spectra really are experimental. The earlier Stage A `experimental` label was synthetic.

**Limits:** BMRB100 was used in earlier augmentation calibration (development-exposed); this is an experimental-transfer diagnostic, not a fully independent test. Hold SpecTeach for independent assessment, and review the exact-identity exclusion audits. Formula/atom-type/count known; stereochemistry not scored; oracle Top-K not ranked; atom order may leak connectivity, therefore shuffled is primary. Keep the flagged >10 ppm example in the audit, do not silently drop it.

## Install and read-only CPU preflight (indium)

```
cd ~/spec2mol-chefnmr
unzip -o ChefNMR_StageB_BMRB100_Experimental_Pilot_v1_20261104.zip -d launch/
export CHEFNMR_DIR="$PWD/chefnmr" PYTHONPATH="$PWD/chefnmr${PYTHONPATH:+:$PYTHONPATH}"
PY="$PWD/venv/bin/python"
$PY launch/chefnmr_stageB/test_stageB_static.py
ls -lah data/external_evaluation/bmrb100_chefnmr_pilot_v1
$PY launch/chefnmr_stageB/audit_stageB_inputs.py --base "$PWD"
```

If the experimental pilot isn't on NMRbox, transfer the **existing frozen** dataset directory from your local pipeline. On laptop, if previously prepared under `~/spec2mol-dataset-pipeline/data/processed/bmrb100_chefnmr_pilot_v1`:

```
cd ~/spec2mol-dataset-pipeline/data/processed
tar -czf ~/bmrb100_chefnmr_pilot_v1.tar.gz bmrb100_chefnmr_pilot_v1
scp ~/bmrb100_chefnmr_pilot_v1.tar.gz jdonner@indium.nmrbox.org:~/spec2mol-chefnmr/data/external_evaluation/
```

On indium:
```
cd ~/spec2mol-chefnmr/data/external_evaluation
tar -xzf bmrb100_chefnmr_pilot_v1.tar.gz
(cd bmrb100_chefnmr_pilot_v1 && sha256sum -c checksums.sha256)
```

**CPU preflight**, which loads dataset and verifies checksums/SDFs and both immutable checkpoints:

```
cd ~/spec2mol-chefnmr
PY="$PWD/venv/bin/python"
$PY launch/chefnmr_stageA/run_structure_identification_stageA.py \
  --base "$PWD" --dataset "bmrb100=$PWD/data/external_evaluation/bmrb100_chefnmr_pilot_v1" \
  --checkpoint "stage2_epoch723=$PWD/logs/extended_augmented_disjoint_staged_v34_20261030/segment_01/last.ckpt" \
  --checkpoint "stage2_epoch1406=$PWD/logs/extended_augmented_disjoint_staged_v34_20261030/segment_02/last.ckpt" \
  --limit 20 --modes experimental,zero --atom-orders shuffled,native \
  --candidates 10 --steps 50 --preflight
```

Must print `STRUCTURE IDENTIFICATION PREFLIGHT PASS`. CPU preflight does **not** prove GPU sampling; the job includes a short 2-molecule GPU smoke first.

## HTCondor submit one independent GPU job (after preflight succeeds)

```
cd ~/spec2mol-chefnmr
sed "s|__REPO_ROOT__|$PWD|g" launch/chefnmr_stageB/stageB_exp20.sub.in > launch/chefnmr_stageB/stageB_exp20.sub
condor_submit -dry-run /tmp/stageB_exp20.ad launch/chefnmr_stageB/stageB_exp20.sub
condor_submit launch/chefnmr_stageB/stageB_exp20.sub
```

Outputs: `logs/stageB_exp20_<cluster>.<process>/job.txt`, `preflight.log`, `gpu_smoke.log`, `guidance0.log`, `guidance2.log`, each `guidance*/candidates.csv`, plus `analysis_guidance*/stageB_summary.csv` and `stageB_paired_effects.csv`. Condor stdout/stderr: `logs/stageB_exp20_<cluster>_<process>.{out,err}`.

Expected number of candidate rows **per guidance**: 20 molecules × 2 models × 2 inputs × 2 orders × 10 candidates = **1,600**. Both guidance settings produce 3,200 candidates, plus 8 smoke candidates. No training HDF5 copy, no modifications to train DAGs.

Monitor: `condor_q <cluster> -af:h ClusterId JobStatus RequestGPUs RemoteHost`. After completion, `condor_history <cluster> -af:h ClusterId JobStatus ExitCode`, `cat logs/stageB_exp20_<cluster>.0/job.txt`, and `cat logs/stageB_exp20_<cluster>.0/analysis_guidance2/stageB_summary.csv`.

## What comes after this pilot?

If experimental recovery is measurable, freeze the evaluation procedure and later compare reference-only and augmented models at matched optimizer steps. Avoid repeatedly optimizing guidance on the BMRB100 test cohort, since it is development-exposed. SpecTeach is the more important reserved benchmark once input conversion and compatibility audits pass.

## Dependencies and provenance

Uses the **already installed** `launch/chefnmr_stageA/run_structure_identification_stageA.py` (do not replace it) and pinned ChefNMR source code. The Stage B package contains only audit, wrapper, comparator, static test, and submission template. Files and checkpoints on indium are external to this ZIP.
