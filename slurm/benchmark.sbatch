#!/usr/bin/bash -l
#SBATCH --time=24:00:00
#SBATCH --gpus=H100:1
#SBATCH --constraint=H100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# UZH ScienceCluster launcher. The Python submit command supplies a frozen plan.
source "${SLURM_SUBMIT_DIR:?}/slurm/lib/common.sh"
dino_peft_init
dino_peft_use_microvfm
: "${1:?Submit with python -m scripts.benchmark submit}"

exec "$PY" -m scripts.benchmark worker "$1" "${SLURM_ARRAY_TASK_ID:?}" \
  --slurm-log "$(dirname "$1")/slurm-${SLURM_ARRAY_JOB_ID:?}_${SLURM_ARRAY_TASK_ID}.out"
