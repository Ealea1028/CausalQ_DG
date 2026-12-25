#!/usr/bin/env bash
set -Eeuo pipefail
sha=${1:?supply the released 40-character SHA}
[[ "$sha" =~ ^[0-9a-f]{40}$ && "$(git rev-parse HEAD)" = "$sha" ]]
test -z "$(git status --porcelain)"
base=/root/autodl-tmp
out="$base/outputs/CausalQ_DG/v1224/P02/$sha"
mkdir -p "$out"
exec 9>>"$out/run.lock"
flock -n 9 || { echo "P02 already running"; exit 1; }
py="${SCS_PYTHON:-$base/outputs/scs_p0_setup_2eb18c2_nP68O8/env/bin/python}"
rein="${REIN_ROOT:-$base/external/rein-phase16-dc063429}"
gta="${GTA_ROOT:-$base/datasets/gta5}"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
unset PYTHONPATH
package() {
  local rc=$?
  trap - EXIT
  cd "$out"
  printf '{"git_sha":"%s","exit_code":%d}\n' "$sha" "$rc" > status.json
  find . -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.txt' -o -name '*.log' \) -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
  { printf '%s\0' SHA256SUMS; find . -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.txt' -o -name '*.log' \) -print0; } | tar --null -T - -czf p02_return.tar.gz
  sha256sum p02_return.tar.gz > p02_return.tar.gz.sha256
  echo "P02 exit=$rc. Return $out/p02_return.tar.gz and its .sha256"
  exit "$rc"
}
trap package EXIT
{
  date -u
  df -h "$base" /dev/shm
  nproc
  if test -r /sys/fs/cgroup/cpu.max; then cat /sys/fs/cgroup/cpu.max; fi
  free -h
  nvidia-smi
  test -x "$py" || { echo "Missing SCS interpreter: $py"; exit 1; }
  "$py" -VV
} > "$out/environment.txt" 2>&1
cp configs/v1224/p02.json "$out/recipe.json"
"$py" -u -m tools.run_v1224_p02 --expected-sha "$sha" --rein-root "$rein" --gta-root "$gta" --output "$out" 2>&1 | tee -a "$out/run.log"
