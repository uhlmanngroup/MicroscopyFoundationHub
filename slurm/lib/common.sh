# shellcheck shell=bash
# Runtime setup shared by UZH ScienceCluster jobs.

set -euo pipefail

# Interpreter used for every python call. Override by exporting PY.
: "${PY:=$HOME/data/conda/envs/dino-peft/bin/python}"

dino_peft_init() {
  module --quiet load miniforge3 2>/dev/null || module load miniforge3 2>/dev/null || true

  if [ ! -x "$PY" ]; then
    echo "[error] python not found at '$PY'. Export PY=/path/to/python." >&2
    exit 1
  fi

  cd "${SLURM_SUBMIT_DIR:-$PWD}"
  mkdir -p logs

  export PYTHONUNBUFFERED=1
  export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
  export TQDM_DISABLE=1
  export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
}

# dino_peft_path <key>
# Echo one entry from configs/paths.yaml (honouring DINO_PEFT_* overrides), so
# sweep scripts read machine paths from the same place the configs do.
dino_peft_path() {
  "$PY" -c 'import sys; from dino_peft.config import load_paths; print(load_paths()[sys.argv[1]])' "$1"
}
