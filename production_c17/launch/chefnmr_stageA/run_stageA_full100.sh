#!/usr/bin/env bash
# Run a deliberately small, read-only inference smoke on a SEPARATE HTCondor GPU.
# It does not touch training, changing best/ checkpoints, or master HDF5.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source venv/bin/activate
export PYTHONPATH="$ROOT/chefnmr${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
TAG="${1:?supply unique HTCondor job id or tag}"
LAUNCH="$ROOT/launch/chefnmr_stageA"
DATA="$ROOT/data/external_evaluation/stageA_disjoint_val100_v1"
OUT="$ROOT/logs/stageA_full100_${TAG}"
[[ ! -e "$OUT" ]] || { echo "Output exists: $OUT" >&2; exit 1; }
[[ -d "$DATA" ]] || { echo "Missing extracted Stage A validation dataset: $DATA" >&2; exit 1; }
mkdir -p "$OUT"
shopt -s nullglob
ref=("$ROOT"/logs/full_reference_*/checkpoints/*/diffusion_loss/epoch0010-loss88.19.ckpt)
aug=("$ROOT"/logs/full_augmented_*/checkpoints/*/diffusion_loss/epoch0010-loss88.26.ckpt)
[[ ${#ref[@]} -eq 1 && ${#aug[@]} -eq 1 ]] || { echo "Ambiguous/missing initial baseline checkpoint paths: reference=${#ref[@]}, augmented=${#aug[@]}" >&2; exit 2; }
ck1="$ROOT/logs/extended_augmented_disjoint_staged_v34_20261030/segment_01/last.ckpt"
ck2="$ROOT/logs/extended_augmented_disjoint_staged_v34_20261030/segment_02/last.ckpt"
[[ -s "$ck1" && -s "$ck2" ]] || { echo "Missing immutable completed segment checkpoints" >&2; exit 2; }
CKPTS=(--checkpoint "stage1_reference=${ref[0]}" --checkpoint "stage1_augmented=${aug[0]}" --checkpoint "stage2_epoch723=$ck1" --checkpoint "stage2_epoch1406=$ck2")
EVAL="$LAUNCH/run_structure_identification_stageA.py"
echo "STAGE_A_FULL100_START $TAG $(date -u +'%Y-%m-%dT%H:%M:%SZ') on $(hostname)" | tee "$OUT/job.txt"
python "$EVAL" --base "$ROOT" --dataset "stageA_val100=$DATA" "${CKPTS[@]}" \
  --limit 100 --modes experimental,zero --atom-orders shuffled,native \
  --candidates 10 --steps 50 --preflight | tee "$OUT/preflight.log"
for g in 0 2; do
  echo "START GUIDANCE=$g $(date -u +'%Y-%m-%dT%H:%M:%SZ')" | tee -a "$OUT/job.txt"
  python "$EVAL" --base "$ROOT" --dataset "stageA_val100=$DATA" "${CKPTS[@]}" \
    --limit 100 --modes experimental,zero --atom-orders shuffled,native \
    --candidates 10 --steps 50 --guidance "$g" \
    --output "$OUT/guidance${g}" --save-coordinates \
    > "$OUT/guidance${g}.log" 2>&1
  python "$LAUNCH/compare_stageA.py" \
    --candidates "$OUT/guidance${g}/candidates.csv" \
    --output "$OUT/analysis_guidance${g}" | tee "$OUT/compare_guidance${g}.log"
done
echo "STAGE_A_FULL100_PASS $TAG $(date -u +'%Y-%m-%dT%H:%M:%SZ')" | tee -a "$OUT/job.txt"
