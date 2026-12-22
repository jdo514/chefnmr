# ChefNMR shared evaluation & convergence monitoring — v1.1

## What is ready, and what remains

**Ready and locally tested:** existing full-100 Stage A result importer, completed-checkpoint discovery for both ongoing training campaigns, Stage A read-only inference adapter transcribed from the *user's verified `run_stageA_smoke.sh`*, explicit process-level RNG seeding, graph-chemistry metric ingestion, same-panel matching checks, per-model learning curves, and conservative **advisory-only** convergence reports. Regression suite includes an end-to-end mock Stage A CLI (no GPU).

**Not yet verified on live NMRbox:** actual Stage A evaluator running via the new seed wrapper; seed reproducibility if ChefNMR reseeds itself internally; future 500-molecule dataset extraction and accurate 500×4 fixed variant panel consumption. The installed Stage A extraction is currently **100 molecules with reference spectra**. **Do not call a 100-molecule pilot a 500-molecule plateau test.**

**Neither training DAG nor model, checkpoints, dataset, optimizer or stopping logic are modified.** No Condor job is submitted by installing this package. An explicit separate HTCondor evaluation submission is always required. Note that the reference-only training DAG has its existing diffusion-loss early stopping, which this monitor **cannot override**.

The fixed campaigns are:

- augmented: `logs/extended_augmented_disjoint_staged_v34_20261030` (DAG 2225814)
- reference: `logs/reference_only_disjoint_smoke_20261104` (DAG 2228074)

## 1. Upgrade safely on indium (after transfer from laptop)

From laptop:

```bash
scp ~/Downloads/ChefNMR_Shared_Evaluation_Monitor_v1_1.zip \
    jdonner@indium.nmrbox.org:~/spec2mol-chefnmr/
```

On indium:

```bash
cd ~/spec2mol-chefnmr
unzip -o ChefNMR_Shared_Evaluation_Monitor_v1_1.zip -d launch/
PY="$PWD/venv/bin/python"
DIR=launch/chefnmr_shared_monitor_v1
MON="$DIR/monitor.py"
CFG="$PWD/logs/shared_eval_monitor_v1/config.json"  # EXISTING configuration; do NOT re-init

$PY "$DIR/tests/test_monitor.py"
$PY "$DIR/tests/test_adapter.py"
$PY "$DIR/tests/test_eval_job.py"
$PY "$DIR/tests/test_known_stageA_integration.py"
$PY "$DIR/tests/test_import_full100.py"
$PY "$MON" tick --config "$CFG"
```

All five tests should pass. They use temporary fake campaigns/evaluators, not real GPU training or real performance measurements. The v1 config and measurements JSONL are **not** overwritten by installing v1.1; do not run `monitor.py init --force`.

## 2. Immediately import the completed historical 100-molecule Stage A benchmark (NO GPU)

The previous full-100 Stage A job is `logs/stageA_full100_2228052.0/`. This importer reads the **two extended augmented** segment-final `result.json` files, verifies their matching CSV model labels (`stage2_epoch<actual epoch>`), verifies 100 molecules, and records the exact `global_step`. It intentionally does **not** label the original 11-epoch reference checkpoint as the *new* reference campaign.

```bash
cd ~/spec2mol-chefnmr
PY="$PWD/venv/bin/python"
DIR=launch/chefnmr_shared_monitor_v1
MON="$DIR/monitor.py"
CFG="$PWD/logs/shared_eval_monitor_v1/config.json"

# First: verify paths/labels/epochs; does not modify the ledger
$PY "$DIR/import_existing_full100.py" --repo "$PWD" --monitor-config "$CFG"

# Apply only if dry-run prints the correct epoch and step for BOTH segments
$PY "$DIR/import_existing_full100.py" --repo "$PWD" --monitor-config "$CFG" --apply

# Generate separate exploratory pilot metrics and convergence report
$PY "$MON" tick --config "$CFG"
cat logs/shared_eval_monitor_v1/reports/exploratory_full100_learning_curve.csv
cat logs/shared_eval_monitor_v1/reports/convergence_report.json
```

Expected: `HISTORICAL_FULL100_IMPORT_PASS`, `EXPLORATORY_FULL100_RESULTS`. The old script did not explicitly set the sampling seed; importer marks it **unknown** (`-1`). The historical Stage A input label `experimental` is automatically recorded as **synthetic_reference**, NOT real experimental NMR. These 100-molecule rows are under `stageA_disjoint_val100_pilot`, not `shared_synthetic_reference_v1`, and **cannot trigger a plateau signal**. Repeating `--apply` is idempotent.

The structure metrics for the pilot are an exploratory diagnostic, not a fair matched-randomness comparison to a new reference-only evaluation. For a controlled comparison, rerun *both* models with the same explicit seed wrapper once a reference checkpoint is ready.

## 3. Verified Stage A GPU adapter now configured

Based on the exact `run_stageA_smoke.sh` supplied by the user, the following **three steps** are encoded in `adapter_config_STAGE_A_VERIFIED_v1_1.json`:

1. `run_structure_identification_stageA.py --base ROOT --dataset LABEL=DIR --checkpoint NAME=CKPT --limit N --modes experimental,zero --atom-orders shuffled --candidates 10 --steps 50 --preflight`
2. Same arguments, with `--guidance 2 --output OUT/guidance2 --save-coordinates`.
3. `compare_stageA.py --candidates OUT/guidance2/candidates.csv --output OUT/analysis_guidance2`.

This config produces `OUT/analysis_guidance2/stageA_summary.csv` and imports the exact model label, both conditions, shuffled order, `n_molecules`, and model step metadata into `measurements.jsonl`. It verifies the expected Stage A dataset **label** and molecule count, and rejects missing dataset paths. Environment includes ChefNMR `PYTHONPATH`, `CHEFNMR_DIR`, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`.

`run_seeded_stageA.py` initializes `random`, NumPy, and PyTorch RNGs **before** running the Stage A script and sets `PYTHONHASHSEED` via the adapter process. This is better than the historical unseeded script, but **does not prove complete determinism**: confirm the actual evaluator doesn't reseed internally and repeat an evaluation to test exact candidate-level parity before using seeded results as strict paired inference. It never changes the training random seed.

## 4. Submit one *separate* reference-only Stage A GPU evaluation (after Segment 1 completes)

The running reference-only job might still be on Segment 1. **Do not use `segment_01/last.ckpt` until both `result.json` and `last.ckpt` exist**; do not use an in-progress hourly checkpoint whose epoch/global step has not been independently audited.

```bash
cd ~/spec2mol-chefnmr
PY="$PWD/venv/bin/python"
DIR=launch/chefnmr_shared_monitor_v1
MON="$DIR/monitor.py"
CFG="$PWD/logs/shared_eval_monitor_v1/config.json"
SEG=logs/reference_only_disjoint_smoke_20261104/segment_01

# Must both succeed before continuing
ls -lh "$SEG/last.ckpt" "$SEG/result.json"
$PY -m json.tool "$SEG/result.json" | grep -E 'epoch|global_step|training_complete|stop_reason'

STEP=$($PY -c 'import json,sys;print(json.load(open(sys.argv[1]))["global_step"])' "$SEG/result.json")
EPOCH=$($PY -c 'import json,sys;print(json.load(open(sys.argv[1]))["epoch"])' "$SEG/result.json")

$PY "$MON" make-eval-job \
  --repo "$PWD" --monitor-config "$CFG" \
  --adapter "$PWD/$DIR/stageA_adapter.py" \
  --adapter-config "$PWD/$DIR/adapter_config_STAGE_A_VERIFIED_v1_1.json" \
  --campaign reference --checkpoint "$PWD/$SEG/last.ckpt" \
  --model-label "reference_epoch${EPOCH}" \
  --global-step "$STEP" --epoch "$EPOCH" \
  --dataset-dir "$PWD/data/external_evaluation/stageA_disjoint_val100_v1" \
  --dataset-name stageA_monitor --limit 100 \
  --panel stageA_disjoint_val100_pilot \
  --guidance 2 --seed 20261104 --n-candidates 10 --diffusion-steps 50 \
  --disk-gb 50 --runtime-seconds 21600 \
  --outdir "$PWD/logs/shared_eval_monitor_v1/evals/reference_epoch${EPOCH}_pilot"

JOB="logs/shared_eval_monitor_v1/evals/reference_epoch${EPOCH}_pilot"
$PY -m json.tool "$JOB/job.json" | head -70
condor_submit -dry-run /tmp/reference_monitor_eval.ad "$JOB/eval.sub"
```

**Only after the dry-run succeeds**, independently submit it:

```bash
condor_submit "$JOB/eval.sub"
```

This job does **not** reference or alter any running training DAG. It reads the finished checkpoint and small extracted Stage A dataset. The resulting CSV is imported automatically. **Do not execute the adapter directly on the login node**, because it runs inference.

Use an equivalent command with `--campaign augmented` and an augmented **completed** checkpoint to obtain a matched-seed re-evaluation on the *same* Stage A 100 panel. Reuse `--seed 20261104`, guidance 2, diffusion steps 50, and shuffled order for both. Each `--outdir` must be unique. If `--model-label` differs, the adapter uses the supplied name consistently in Stage A and import.

## 5. A fully valid 500-molecule convergence benchmark is NOT yet wired to the Stage A extractor

`monitor.py freeze-panel` already writes a deterministic manifest containing 500 validation molecule IDs and 3 fixed augmented variant indices per molecule. The current extracted Stage A dataset contains **only 100 reference-spectrum molecules**, and `--limit 500` cannot convert it into a 500-molecule panel. The old Stage A extractor must be adapted (based on its actual CLI/source) to materialize the same **500 reference-spectrum molecules** and ideally matching augmented variants. Do not put `--panel shared_synthetic_reference_v1` or the frozen-panel SHA on a job using `stageA_disjoint_val100_v1`.

To freeze the **intended** larger panel without using it yet:

```bash
$PY "$MON" freeze-panel \
  --validation-indices selections/benchmark_molecule_disjoint_v1/val.npy \
  --count 500 --aug-variants 3 --seed 20261104 \
  --output logs/shared_eval_monitor_v1/frozen_panel_500_v1.csv
```

When the larger Stage A data extractor and the seed parity test have been verified, use `--panel shared_synthetic_reference_v1 --panel-sha256 <VERIFIED_HASH>` **only for evaluations of that exact frozen 500-molecule subset**. This is the minimum panel recommended for interpreting convergence. All variants should be on the same per-molecule selection list; field-stratification requires real per-variant B0 metadata, not a guessed mapping from variant IDs.

## 6. Track completed checkpoints and convergence, without stopping training

```bash
$PY "$MON" tick --config "$CFG"
$PY "$MON" plan --config "$CFG" \
  --panel shared_synthetic_reference_v1 --minimum-step-gap 200000
cat logs/shared_eval_monitor_v1/evaluation_proposals.json
cat logs/shared_eval_monitor_v1/reports/convergence_report.json
```

Only completed segment-final full checkpoints with verified `result.json` are proposed. `plan` does not submit evaluation jobs. `POSSIBLE_PLATEAU` requires >=6 fixed-panel, seeded, comparable evaluations of >=250 molecules with sufficient optimizer-step separation. It remains **advisory** and never calls `condor_rm` or changes training. Current reference-only diffusion-loss-based stopping remains unchanged; continuation should be prepared from a full resumable checkpoint if that criterion stops prematurely.

**Metrics:** `top1_exact` is the correctness of the *first generated candidate* and is not a learned-confidence ranking. `oracle_top10` assumes the ground-truth answer for selecting among 10 candidates. Tanimoto is fingerprint similarity, not graph exactness. The model is conditioned on known atom count/type; the graph comparison ignores stereochemistry. The 100 pilot may help debug sampling but should not determine stop decisions. Experimental SpecTeach/BMRB100 are not used for repeated checkpoint selection.

## 7. New and retained test commands

```bash
$PY "$DIR/tests/test_monitor.py"
$PY "$DIR/tests/test_adapter.py"
$PY "$DIR/tests/test_eval_job.py"
$PY "$DIR/tests/test_known_stageA_integration.py"
$PY "$DIR/tests/test_import_full100.py"
```

These tests use fake checkpoints, a fake Stage A command accepting the **same flags**, fake molecular-graph metrics and a fake dataset directory. Passing means the adapter and ledger work as software; it **does not** establish actual molecular reconstruction performance. The historical full100 importer is tested with synthetic CSVs verifying exact step metadata, idempotence and no false plateau.

## v1.2 — NMRbox test-venv fix and continuous-monitoring clarification

The v1.1 `test_known_stageA_integration.py` used a **symlink** from a temporary
`/scratch/.../repo/venv/bin/python` to `sys.executable`. That changes how the
Python interpreter resolves its virtual environment and can cause Python to load
`/usr/lib/python3/dist-packages/numpy` rather than the actual ChefNMR venv.
The reported `No module named numpy.core._multiarray_umath` error came from this
**temporary fake-repository test** and does not, by itself, indicate corruption
of the real Stage A dataset, NMRbox venv, or training checkpoint. The test now
uses an executable shell shim to preserve the actual venv interpreter path.

Perform this quick non-destructive preflight:

```bash
cd ~/spec2mol-chefnmr
PY="$PWD/venv/bin/python"
DIR=launch/chefnmr_shared_monitor_v1
"$PY" "$DIR/verify_runtime.py"
"$PY" "$DIR/tests/test_known_stageA_integration.py"
"$PY" "$DIR/tests/test_import_full100.py"
```

If a test errors, `SHARED_FULL100_IMPORT_TEST_PASS` alone is **not** sufficient
for a full validation: these are separate tests, and one succeeding cannot
cancel out another failure. Never use `python` from `PATH` to run GPU Stage A
commands unless you have verified its interpreter and numpy/torch paths.

**Does the monitor run automatically?** `monitor.py tick` performs one scan and
report. `monitor.py watch --interval 900` repeats scans *while that process is
alive*. It is NOT a daemon: closing the terminal stops it, unless you explicitly
run it under a permitted scheduler or session manager. When it runs again, it
reads the same persistent `config.json`, `inventory.json` and
`measurements.jsonl`; it therefore resumes analysis across 43-hour training
segments and after an interrupted watcher. `watch` never submits inference
jobs, changes DAGs, or cancels training. `plan` proposes only completed
segment-final checkpoints, and operators must generate/submit independent
Stage A GPU jobs. Newly launched continuation campaigns with different folder
names must be added to the config or reported separately.

Run a foreground monitor every 15 minutes (press Ctrl-C to stop):

```bash
cd ~/spec2mol-chefnmr
./venv/bin/python launch/chefnmr_shared_monitor_v1/monitor.py watch \
  --config "$PWD/logs/shared_eval_monitor_v1/config.json" --interval 900
```

To run it after logout, use only session-management or scheduling methods
permitted by NMRbox; the monitor itself does not arrange this. Regardless,
manual `tick` commands will catch up after the next run. The existing
reference-only training campaign's own diffusion-loss early stopping policy
continues to operate independently of this monitor.
