#!/usr/bin/bash -l
#SBATCH --job-name=domain-shift-feats
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/lib/common.sh"
dino_peft_init
dino_peft_use_microvfm

CFG_PATH="${CFG_PATH:-configs/cluster/domain_shift/em_domain_shift_dinov2_large.yaml}"
CHECKPOINT="${CHECKPOINT:-}"

if [ ! -f "$CFG_PATH" ]; then
  echo "[error] Config file not found: $CFG_PATH" >&2
  exit 2
fi

ARGS=(--cfg "$CFG_PATH")
[ -n "$CHECKPOINT" ] && ARGS+=(--checkpoint "$CHECKPOINT")

echo "[extract-sbatch] python=$PY"
echo "[extract-sbatch] cfg=$CFG_PATH"
[ -n "$CHECKPOINT" ] && echo "[extract-sbatch] checkpoint=$CHECKPOINT"

"$PY" scripts/extract_features.py "${ARGS[@]}"
