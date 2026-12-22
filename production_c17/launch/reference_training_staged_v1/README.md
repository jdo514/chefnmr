# Reference-only ChefNMR-S independent training AutoDAG v1

Created from the provided v3.4 augmented launcher (October 30 2026 archive). The source used is reproducible; **this copy has not been GPU-tested on NMRbox.**

## Important safeguards

- Segment 1 starts with **fresh model, optimizer and scheduler**. It does not restore augmented weights or optimizer.
- Subsequent segments resume full-state checkpoints; hourly full checkpoint and final segment checkpoint policies match v3.4.
- Uses `spectral_variant_mode = reference` on existing HDF5; same frozen molecule split. Reference selection must be verified against installed dataloader before production.
- Stop after **500 validation checks** with less than **0.01** improvement in val/diffusion_loss, or at 10,000 epochs. Lightning's built-in EarlyStopping is checkpointed across segments. The DAG skips remaining segments if `early_stopped` is true.
- Best weights checkpoints are only every 10 epochs; full state checkpoint hourly and at segment end.
- Existing augmented campaign `2225814` is unaffected.
- 24 segments cover ~24 * 43h of GPU training, not a guarantee to reach 10k epochs. If exhausted, generate a safe continuation rather than rewriting the running DAG.
- Fresh from-scratch reference training is **not** perfectly controlled against a pre-trained-then-continued augmented campaign. Use matched optimizer step comparisons and describe difference in initialization/training history.

## Install (indium)

```bash
cd ~/spec2mol-chefnmr
unzip -o ChefNMR_Reference_Only_AutoDAG_v1_REBUILT_20261104.zip -d launch/
PY="$PWD/venv/bin/python"
R=launch/reference_training_staged_v1
$PY "$R/test_reference_static.py"
$PY "$R/test_campaign_generator.py"
$PY "$R/audit_reference_inputs.py" --base "$PWD"
```

The audit currently verifies mode and population counts, **not repeated tensor-level reference equivalence**. Before submitting a long GPU campaign, inspect the installed dataset/loader to independently verify invariant reference spectra for repeated exposures to the same molecule. Also validate a short fresh-start GPU training + checkpoint resume run. Do not claim these checks passed merely because static tests passed.

## Build DAG (no submission)

```bash
$PY "$R/make_campaign.py" --base "$PWD" \
  --campaign reference_only_disjoint_v1_20261104 \
  --segments 24 --hours 43 --request-disk-gib 50 \
  --stop-patience-epochs 500 --stop-min-delta 0.01
ROOT=logs/reference_only_disjoint_v1_20261104
condor_submit -dry-run /tmp/reference_1.ad "$ROOT/condor/S01_1.sub"
condor_submit -dry-run /tmp/reference_2.ad "$ROOT/condor/S01_2.sub"
condor_submit_dag -no_submit "$ROOT/campaign.dag"
```

Only submit after NMRbox runtime checks and manual config parity inspection. If verified:

```bash
condor_submit_dag "$ROOT/campaign.dag"
```

## Evaluation

Stage A assesses structure reconstruction at matched global steps. Reserve experimental SpecTeach/BMRB100 tests for controlled test-time comparisons. No assertion of training convergence should be based solely on validation loss.

## Files

`train_reference.py`, `run_reference.sh`, `make_campaign.py`, `control.py`, `stage_hdf5.py` plus tests and `audit_reference_inputs.py`.
