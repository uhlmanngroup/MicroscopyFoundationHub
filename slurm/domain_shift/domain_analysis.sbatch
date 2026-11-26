#!/usr/bin/bash -l
#SBATCH --job-name=domain-shift-analysis
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/lib/common.sh"
dino_peft_init

CFG_PATH="${CFG_PATH:-configs/cluster/domain_shift/domain_shift_3way_dinov2_large.yaml}"

if [ ! -f "$CFG_PATH" ]; then
  echo "[error] Config file not found: $CFG_PATH" >&2
  exit 2
fi

echo "[domain-analysis-sbatch] python=$PY"
echo "[domain-analysis-sbatch] cfg=$CFG_PATH"

"$PY" scripts/run_domain_analysis.py --cfg "$CFG_PATH"
