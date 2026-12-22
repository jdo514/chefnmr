# ChefNMR-S Stage A v1 — synthetic graph recovery vs extended training

**Scope:** Prepare (not submit) an independent inference benchmark. Do not modify the
pinned ChefNMR repo, running v3.4 DAG (`2225814`), model checkpoints, or HDF5.

## Why a NEW 100-molecule validation cohort?

The historical `synthetic_val100_graph_v1` was sampled from
`strict_clean_conformers_v1/val.npy`; those molecules are **not guaranteed** to
remain validation molecules in the new v3.4 `benchmark_molecule_disjoint_v1`
split. The new extractor samples from **the v3.4 val.npy**, verifies both split
hashes and all four zero-leakage audit fields, and records the cohort, seed,
atom order and original variant index 0. This is an in-distribution, checkpoint-
selection validation population, **not an independent test**.

The checkpoint comparisons are not a causal isolation of augmentation across
all stages, because v3.4 continued training with a different training selection.

## Existing prior findings that Stage A must address

An earlier **20-molecule experimental BMRB100 pilot** yielded zero exact matches
under full ¹H+¹³C conditioning for either 11-epoch model (10 candidates per
molecule, 50 steps, guidance=2). Across all 3200 candidate/condition combinations,
only 2 exact matches were reported, both under single-nucleus controls. The
spectrum-to-graph experiment must first demonstrate adequate *synthetic*
identification before a large experimental benchmark. The 10-molecule synthetic
guidance pilot was prepared previously but not documented as completed.

## 1. Install on NMRbox indium (no GPU)

```bash
cd ~/spec2mol-chefnmr
unzip -o ChefNMR_StageA_StructureIdentification_v1.zip -d launch/
PY="$PWD/venv/bin/python"
A="launch/chefnmr_stageA"
$PY "$A/test_stageA_cpu.py"
```

## 2. Build the frozen Stage A cohort (no 42.7 GB copy)

```bash
cd ~/spec2mol-chefnmr
PY="$PWD/venv/bin/python"; A=launch/chefnmr_stageA
$PY "$A/extract_stageA_val100.py" --base "$PWD" --n 100 --dry-run
$PY "$A/extract_stageA_val100.py" --base "$PWD" --n 100
cd data/external_evaluation/stageA_disjoint_val100_v1
sha256sum -c checksums.sha256 | tail -4
cd ~/spec2mol-chefnmr
```

Produces `manifest.csv`, `spectra/h1_10000.npy`, `spectra/c13_80.npy`,
`spectra/condition_10080.npy`, graph-only `structures/*.sdf` and
`validation/extraction_audit.json`.

The master HDF5 remains on NFS and is read only for 100 selected molecule groups.
The source is never overwritten.

## 3. Smoke preflight on indium (no GPU)

```bash
cd ~/spec2mol-chefnmr
PY="$PWD/venv/bin/python"; A=launch/chefnmr_stageA
REF=(logs/full_reference_*/checkpoints/*/diffusion_loss/epoch0010-loss88.19.ckpt)
AUG=(logs/full_augmented_*/checkpoints/*/diffusion_loss/epoch0010-loss88.26.ckpt)
# Verify that the above globs each resolve to exactly one real checkpoint.
ls -lh "${REF[@]}" "${AUG[@]}" \
  logs/extended_augmented_disjoint_staged_v34_20261030/segment_{01,02}/last.ckpt
$PY "$A/run_structure_identification_stageA.py" \
  --base "$PWD" --dataset "stageA_val100=$PWD/data/external_evaluation/stageA_disjoint_val100_v1" \
  --checkpoint "stage1_reference=${REF[0]}" \
  --checkpoint "stage1_augmented=${AUG[0]}" \
  --checkpoint "stage2_epoch723=logs/extended_augmented_disjoint_staged_v34_20261030/segment_01/last.ckpt" \
  --checkpoint "stage2_epoch1406=logs/extended_augmented_disjoint_staged_v34_20261030/segment_02/last.ckpt" \
  --limit 10 --modes experimental,zero --atom-orders shuffled,native \
  --candidates 10 --steps 50 --preflight
```

**Preflight checks input arrays/reference structures/paths only. It does not load
or sample the models. A GPU smoke run is required before declaring that inference
works on the extended full recovery checkpoints.**

## 4. OPTIONAL: submit one independent Stage A GPU smoke

This is **separate from v3.4 training**, and must be explicitly submitted on
indium. It does not request the active training job's GPU or modify its files.
The wrapper compares **four** checkpoints × 10 molecules × two spectral inputs
(full paired NMR versus zero) × two atom orders × 10 candidates × guidance 0
and 2, with 50 diffusion steps. It writes candidate-level records and
`stageA_summary.csv`, `stageA_paired_effects.csv` in separate guidance folders.

```bash
cd ~/spec2mol-chefnmr
mkdir -p logs
sed "s|__REPO_ROOT__|$PWD|g" \
  launch/chefnmr_stageA/stageA_smoke.sub.in \
  > launch/chefnmr_stageA/stageA_smoke.sub
condor_submit -dry-run /tmp/stageA_smoke.ad launch/chefnmr_stageA/stageA_smoke.sub
# When ready, explicitly submit one GPU job:
# condor_submit launch/chefnmr_stageA/stageA_smoke.sub
```

The evaluator takes **known atom types, atom count, atom mask, and the spectrum**.
It does not receive molecular bonds or reference geometry, but native atom order
may leak structural information. The primary sensitivity is `shuffled` order.
`experimental` mode refers to the full **synthetic** paired condition (historical
CLI label), not an experimental measurement.

**Outputs:** `logs/stageA_smoke_JOB/analysis_guidance0/stageA_summary.csv` and
`.../analysis_guidance2/stageA_summary.csv`, with paired confidence intervals.
Exact Top-1 here means **first generated candidate**, not a learned ranking;
Top-5/Top-10 are **oracle inclusion** among stochastic candidates.

## 5. Gate before 100-molecule evaluation

Review complete-graph validity, exact graph recovery, correct-minus-zero NMR
comparisons, native/shuffled sensitivity, guidance 0 versus 2. If all exact
matches are near zero, investigate the coordinate/bond reconstruction with
saved NPZ before scaling up; simply generating more candidates is not a valid
substitute for understanding the failure. Prior BMRB100 pilot had zero full
NMR exact matches at epoch 10.

After a successful smoke and *frozen* guidance setting, launch a new job using
`run_structure_identification_stageA.py --limit 100` (or omit `--limit`) with
unchanged molecule IDs, 10 candidates, 50 steps, modes and atom ordering.
Do not tune repeatedly against independent experimental test molecules.

**Note on checkpointing:** `segment_01/last.ckpt` (epoch 723) and
`segment_02/last.ckpt` (epoch 1406) are full, immutable, audited checkpoints.
The rolling `hourly/last.ckpt` and the changing top-2 `best/` directory are
**not** stable inputs for the reproducible comparison.
