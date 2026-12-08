#!/usr/bin/bash -l
#SBATCH --job-name=param-counts
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/lib/common.sh"
dino_peft_init
dino_peft_use_microvfm

CFG=${CFG:-configs/cluster/EM/param_counts.yaml}
OUT=${OUT:-}
DEVICE=${DEVICE:-}
SKIP_FAILURES=${SKIP_FAILURES:-}

EXTRA_ARGS=()
if [ -n "$OUT" ]; then
  EXTRA_ARGS+=(--output "$OUT")
fi
if [ -n "$DEVICE" ]; then
  EXTRA_ARGS+=(--device "$DEVICE")
fi
if [ -n "$SKIP_FAILURES" ]; then
  EXTRA_ARGS+=(--skip-failures)
fi

echo "[params] cfg=$CFG"
if [ -n "$OUT" ]; then
  echo "[params] output=$OUT"
fi

"$PY" scripts/utils/param_count_table.py --cfg "$CFG" "${EXTRA_ARGS[@]}"
