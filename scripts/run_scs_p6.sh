#!/usr/bin/env bash
set -Eeuo pipefail
SHA=${1:?usage: run_scs_p6.sh FULL_GIT_SHA [preview|clean|profile]}
MODE=${2:-profile}
[[ "$SHA" =~ ^[a-f0-9]{40}$ ]]
test "$(git rev-parse HEAD)" = "$SHA"
BASE=/root/autodl-tmp
PY="$BASE/outputs/scs_p0_setup_2eb18c2_nP68O8/env/bin/python"
OUT="$BASE/outputs/CausalQ_DG/scs_p6_${SHA:0:7}"
mkdir -p "$OUT"
exec 9>>"$BASE/outputs/CausalQ_DG/lora_causalq_1114/gpu0.lock"
flock -n 9 || { echo 'GPU is busy, retry when idle'; exit 1; }
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=("$PY" -u -m tools.profile_scs_p6 --expected-sha "$SHA"
        --rein-root "$BASE/external/rein-phase16-dc063429" --gta-root "$BASE/datasets/gta5" --output "$OUT")
case "$MODE" in
  preview|clean)
    df -h "$BASE"
    "${runner[@]}" --list-unused
    mapfile -t files < "$OUT/unused.txt"
    (("${#files[@]}")) || { echo "No redundant checkpoints found"; exit 0; }
    du -ch -- "${files[@]}"
    if [[ "$MODE" == clean ]]; then
      read -r -p 'Remove only these redundant checkpoints? Type CLEAN to proceed: ' answer
      [[ "$answer" == CLEAN ]] || exit 0
      rm -- "${files[@]}"
      df -h "$BASE"
    fi
    ;;
  profile)
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUT/gpu.txt"
    "${runner[@]}" 2>&1 | tee -a "$OUT/profile.log"
    (
      cd "$OUT"
      tar -czf p6_return.tar.gz -- report.json gpu.txt profile.log
      sha256sum p6_return.tar.gz > p6_return.tar.gz.sha256
    )
    echo "Return $OUT/p6_return.tar.gz and its .sha256"
    ;;
  *) exit 2 ;;
esac
