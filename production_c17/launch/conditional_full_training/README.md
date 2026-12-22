# Conditional ChefNMR-S Reference / Augmented Training DAG

**Status:** Ready-to-deploy *candidate*; not submitted to NMRbox by ChatGPT. Validate paths and configuration before submitting. Designed for the NMRbox setup `/home/nmrbox/0015/jdonner/spec2mol-chefnmr` and existing 200-step benchmark **2222727.0**.

## Workflow

1. Lightweight DAGMan NOOP PRE gate polls 200-step job with `condor_q` / `condor_history`. Exit 75 defers for 120 seconds; failed or held job stops the DAG.
2. After exit 0, verifies exactly one batch-32/16/8 result marked PASS; exactly 200 steps; finite losses/timings at steps 20,100,200; output selection and pinned pipeline commit; final 100-step rate <= **2.0 sec/step**; peak reserved GPU memory <= **32,000 MiB**; real full checkpoint at least **100 MiB**; ~35 GiB or more free filesystem space; projected per-model 11-epoch runtime with 25% overhead <= 36 hours. Saves `approved.json`.
3. Short ChefNMR `src.main` smoke run: 2 training batches, 2 validation batches, 1 truncated epoch; requires a real validation-loss checkpoint. This catches main-runner/validation incompatibilities before submitting expensive long jobs.
4. Sequential 11-epoch reference-only training (`spectral_variant_mode=reference`), with every-epoch validation-loss and best-two + last Lightning checkpoints.
5. On reference success only, sequential 11-epoch augmented training (`spectral_variant_mode=paired_cyclic`); all other scientific settings matched. Both use 95,202 train, 10,575 val, BF16 mixed, DiT-S, batch selected by 200-step benchmark, Adam 1e-4, EMA 0.999, seed 42. Pipeline/ChefNMR Git commits must remain identical to the benchmark, or subsequent jobs stop.

**Important:** The gate estimates *training* throughput, not validation throughput. It explicitly reserves 25% overhead but hardware can vary between Condor jobs. The free-space check uses filesystem capacity, NOT per-user quotas; check user quota separately. A full 11-epoch job may still exceed runtime limits if it lands on a slower GPU. The benchmark is a necessary but not sufficient predictor.

**No automated SpecTeach/BMRB100 testing yet:** the master external split's test size is zero. Reliable external testing requires a verified data adapter / evaluation job. Structure-sampling validation is left at the original 50-epoch interval so it does not inflate the first 11-epoch run. Every epoch still runs full validation-loss and logs it.

## Installation from laptop

Download and extract the archive on laptop. Transfer directory preserving relative structure:

```bash
rsync -av conditional_full_training/ \
  jdonner@indium.nmrbox.org:spec2mol-chefnmr/launch/conditional_full_training/
```

## On NMRbox — before submitting

```bash
cd ~/spec2mol-chefnmr
source venv/bin/activate
bash -n launch/conditional_full_training/run_full_training.sh
python -m py_compile launch/conditional_full_training/gate_200.py
python pipeline/scripts/nmrbox/preflight.py --base "$PWD"
condor_q 2222727.0
condor_history 2222727.0 -limit 1 -af JobStatus ExitCode
# Be certain no other full training DAG exists; check storage quota:
df -h "$PWD/logs"
quota -s 2>/dev/null || true
cat launch/conditional_full_training/full_after_200.dag
```

**Safety:** The DAG includes a short GPU `src.main` smoke job between the gate and long training. It must validate epoch-end loss and save a checkpoint; otherwise neither long run starts. This runner is newly prepared and has NOT yet been executed on NMRbox. The short smoke limits both train/val loaders to two batches. Check storage quota and scientific overrides before submitting.

Submit only after checking the above:

```bash
condor_submit_dag launch/conditional_full_training/full_after_200.dag
```

Monitor:

```bash
condor_q -nobatch "$USER"
tail -n 70 launch/conditional_full_training/full_after_200.dag.dagman.out
cat launch/conditional_full_training/approved.json
ls -lt logs/full_*.out 2>/dev/null | head
```

## Settings and checkpoint storage

- DiT-S ~134M parameters. Approx weights 0.54GB, FP32 Adam moments 1.07GB, EMA weights 0.54GB -> full resumable checkpoint ~2.1-2.5GB, plus buffers/serialization.
- ChefNMR `src.main` preserves two best validation-loss checkpoints + `last.ckpt`, i.e. up to three full checkpoints/model. Allow 15-25GB for both including logs and staging, and free-space headroom >=35GiB. Check exact checkpoint size with `du -h logs/benchmark_2222727.0_batch*/checkpoints/*.ckpt` after benchmark completes.
- Epochs 11. Batch sizes set from gate's approved configuration; gradient accumulation 1. 11 epochs process each training molecule once per epoch; augmented paired-cyclic covers 11 variants in one complete cycle. Same optimization budget reference vs augmented.
- `general.wandb=disabled` for offline stable operation. Hydra writes logs under `logs/full_{reference,augmented}_JOBID` and model checkpoint subfolder.

## Scientific caution

This first 11-epoch comparison may undertrain 134M parameters. Evaluate learning curves and extend both under equal training budgets if needed. Do not claim full structure reconstruction metrics from diffusion loss alone. No external test leakage: SpecTeach and BMRB100 remain held out.
