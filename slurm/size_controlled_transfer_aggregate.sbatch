#!/usr/bin/bash -l
#SBATCH --job-name=size-controlled-transfer-summary
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=logs/%x-%j.out

source "${SLURM_SUBMIT_DIR:?}/slurm/lib/common.sh"
dino_peft_init

exec "$PY" -m scripts.size_controlled_transfer aggregate "${1:?Missing submission snapshot}"
