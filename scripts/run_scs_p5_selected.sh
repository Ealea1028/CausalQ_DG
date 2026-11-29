#!/usr/bin/env bash
set -Eeuo pipefail
SHA=${1:?usage: run_scs_p5_selected.sh FULL_GIT_SHA}
[[ "$SHA" =~ ^[a-f0-9]{40}$ ]]
test "$(git rev-parse HEAD)" = "$SHA"
BASE=/root/autodl-tmp
PY="$BASE/outputs/scs_p0_setup_2eb18c2_nP68O8/env/bin/python"
OUT="$BASE/outputs/CausalQ_DG/scs_p5_selected_${SHA:0:7}"
test -x "$PY"
mkdir -p "$OUT"
echo "OUT=$OUT"
exec 9>>"$BASE/outputs/CausalQ_DG/lora_causalq_1114/gpu0.lock"
flock -n 9 || { echo 'GPU is busy; retry when idle'; exit 1; }
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUT/gpu.txt"
"$PY" -u -m tools.evaluate_scs_selected --expected-sha "$SHA" \
  --rein-root "$BASE/external/rein-phase16-dc063429" --gta-root "$BASE/datasets/gta5" \
  --city-root "$BASE/datasets/cityscapes" --output "$OUT" 2>&1 | tee -a "$OUT/selected.log"
(
  cd "$OUT"
  previews=(*/preview_*.png)
  test "${#previews[@]}" -eq 6
  tar -czf selected_return.tar.gz -- report.json gpu.txt selected.log "${previews[@]}"
  sha256sum selected_return.tar.gz > selected_return.tar.gz.sha256
)
echo "Return $OUT/selected_return.tar.gz and its .sha256"
