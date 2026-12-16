#!/usr/bin/env bash
set -Eeuo pipefail
SHA=${1:?usage: run_scs_ablation.sh FULL_GIT_SHA [RELEASE] [--recover-terminal-diagnostics]}
RELEASE=${2:-ablation_a2_a5}
case "$RELEASE" in
  ablation_a2_a5) OUTPUT_NAME=scs_ablation ;;
  ablation_a3) OUTPUT_NAME=scs_ablation_a3 ;;
  ablation_a3_confirmation) OUTPUT_NAME=scs_ablation_a3_confirmation ;;
  ablation_s0_s1) OUTPUT_NAME=scs_ablation_s0_s1 ;;
  ablation_s2) OUTPUT_NAME=scs_ablation_s2 ;;
  ablation_positions) OUTPUT_NAME=scs_ablation_positions ;;
  ablation_layer_counts) OUTPUT_NAME=scs_ablation_layer_counts ;;
  ablation_matched_budget) OUTPUT_NAME=scs_ablation_matched_budget ;;
  ablation_capacity) OUTPUT_NAME=scs_ablation_capacity ;;
  ablation_terminal) OUTPUT_NAME=scs_ablation_terminal ;;
  ablation_vpt) OUTPUT_NAME=scs_ablation_vpt ;;
  ablation_vpt_confirmation) OUTPUT_NAME=scs_ablation_vpt_confirmation ;;
  ablation_cqe) OUTPUT_NAME=scs_ablation_cqe ;;
  ablation_cqe_confirmation) OUTPUT_NAME=scs_ablation_cqe_confirmation ;;
  *) echo "Unknown release: $RELEASE"; exit 2 ;;
esac
[[ "$SHA" =~ ^[a-f0-9]{40}$ ]]
test "$(git rev-parse HEAD)" = "$SHA"
BASE=/root/autodl-tmp
PY="$BASE/outputs/scs_p0_setup_2eb18c2_nP68O8/env/bin/python"
OUT="$BASE/outputs/CausalQ_DG/${OUTPUT_NAME}_${SHA:0:7}"
RECOVERY=()
if (( $# > 2 )); then
  [[ "$#" = 3 && "$RELEASE" = ablation_terminal && "$3" = --recover-terminal-diagnostics ]]
  RECOVERY=("$3")
  OUT="$BASE/outputs/CausalQ_DG/scs_ablation_terminal_dadcd6a"
  test -s "$OUT/eval/cityscapes.json"
fi
test -x "$PY"
mkdir -p "$OUT"
echo "OUT=$OUT"
exec 9>>"$BASE/outputs/CausalQ_DG/lora_causalq_1114/gpu0.lock"
flock -n 9 || { echo 'GPU is busy; retry when idle'; exit 1; }
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
stamp=$(date -u +%Y%m%dT%H%M%SZ)_$$
nvidia-smi --query-gpu=timestamp,name,driver_version,memory.total,memory.used,utilization.gpu \
  --format=csv --loop=5 > "$OUT/gpu_$stamp.csv" 9>&- &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
"$PY" -u -m tools.run_scs_ablation --expected-sha "$SHA" --release "$RELEASE" \
  --rein-root "$BASE/external/rein-phase16-dc063429" --gta-root "$BASE/datasets/gta5" \
  --city-root "$BASE/datasets/cityscapes" --output "$OUT" "${RECOVERY[@]}" 2>&1 | tee -a "$OUT/ablation.log"
kill "$monitor" 2>/dev/null || true
wait "$monitor" 2>/dev/null || true
trap - EXIT
(
  cd "$OUT"
  tar -czf "ablation_return_$stamp.tar.gz" -- training.json schedule.json source/selection.json \
    eval/cityscapes.json eval/report.json ablation.log gpu_*.csv */train_*.log
  sha256sum "ablation_return_$stamp.tar.gz" > "ablation_return_$stamp.tar.gz.sha256"
)
echo "Return $OUT/ablation_return_$stamp.tar.gz and its .sha256"
