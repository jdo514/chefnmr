#!/usr/bin/env bash
# Stage B: independent BMRB100 experimental transfer pilot, read-only inference.
set -euo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$BASE"
source "$BASE/venv/bin/activate"
export CHEFNMR_DIR="$BASE/chefnmr"
export PYTHONPATH="$CHEFNMR_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
TAG="${1:?Provide HTCondor job tag, e.g. cluster.process}"
DATA="$BASE/data/external_evaluation/bmrb100_chefnmr_pilot_v1"
EVAL="$BASE/launch/chefnmr_stageA/run_structure_identification_stageA.py"
COMPARE="$BASE/launch/chefnmr_stageB/compare_stageB.py"
AUDIT="$BASE/launch/chefnmr_stageB/audit_stageB_inputs.py"
CKPT723="$BASE/logs/extended_augmented_disjoint_staged_v34_20261030/segment_01/last.ckpt"
CKPT1406="$BASE/logs/extended_augmented_disjoint_staged_v34_20261030/segment_02/last.ckpt"
[[ -f "$EVAL" && -f "$COMPARE" && -f "$AUDIT" ]] || { echo 'Missing Stage A evaluator / Stage B scripts' >&2; exit 2; }
[[ -d "$DATA" ]] || { echo "Missing experimental pilot: $DATA" >&2; exit 2; }
[[ -s "$CKPT723" && -s "$CKPT1406" ]] || { echo 'Missing immutable checkpoint(s)' >&2; exit 2; }
OUT="$BASE/logs/stageB_exp20_${TAG}"
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite output: $OUT" >&2; exit 2; }
mkdir "$OUT"
CKPTS=(--checkpoint "stage2_epoch723=$CKPT723" --checkpoint "stage2_epoch1406=$CKPT1406")
DATASET=(--dataset "bmrb100=$DATA")
echo "STAGE_B_EXP20_START $TAG $(date -u +'%Y-%m-%dT%H:%M:%SZ') on $(hostname)" | tee "$OUT/job.txt"
python "$AUDIT" --base "$BASE" | tee "$OUT/input_audit.log"
python "$EVAL" --base "$BASE" "${DATASET[@]}" "${CKPTS[@]}" \
  --limit 20 --modes experimental,zero --atom-orders shuffled,native \
  --candidates 10 --steps 50 --preflight | tee "$OUT/preflight.log"
# Small GPU smoke before running the pilot; the model is NOT retrained.
python "$EVAL" --base "$BASE" "${DATASET[@]}" "${CKPTS[@]}" \
  --limit 2 --modes experimental,zero --atom-orders shuffled \
  --candidates 1 --steps 10 --guidance 2 \
  --output "$OUT/gpu_smoke" > "$OUT/gpu_smoke.log" 2>&1
echo "STAGE_B_GPU_SMOKE_PASS $TAG" | tee -a "$OUT/job.txt"
for G in 0 2; do
  echo "START GUIDANCE=$G $(date -u +'%Y-%m-%dT%H:%M:%SZ')" | tee -a "$OUT/job.txt"
  python "$EVAL" --base "$BASE" "${DATASET[@]}" "${CKPTS[@]}" \
    --limit 20 --modes experimental,zero --atom-orders shuffled,native \
    --candidates 10 --steps 50 --guidance "$G" \
    --output "$OUT/guidance${G}" > "$OUT/guidance${G}.log" 2>&1
  python "$COMPARE" --candidates "$OUT/guidance${G}/candidates.csv" \
    --output "$OUT/analysis_guidance${G}" | tee "$OUT/compare_guidance${G}.log"
done
echo "STAGE_B_EXP20_PASS $TAG $(date -u +'%Y-%m-%dT%H:%M:%SZ')" | tee -a "$OUT/job.txt"
