#!/usr/bin/bash -l
#SBATCH --job-name=seg-summary
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=logs/%x-%j.out

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/lib/common.sh"
dino_peft_init
dino_peft_use_microvfm

ROOT=${ROOT:-"$(dino_peft_path scratch_root)/dinov3"}
# The script takes a folder NAME, created under ROOT — not a path. Passing
# --summary-dir here used to make argparse reject the whole call.
SUMMARY_DIR_NAME=${SUMMARY_DIR_NAME:-summary}
EXTRA_ARGS=(--summary-dir-name "$SUMMARY_DIR_NAME")

echo "[summary] root=$ROOT"
echo "[summary] reports -> $ROOT/$SUMMARY_DIR_NAME"

"$PY" scripts/analysis/summarize_seg_results.py --root "$ROOT" "${EXTRA_ARGS[@]}"
