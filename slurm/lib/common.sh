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

# Load the source checkout used by benchmark jobs that import microvfm.
dino_peft_use_microvfm() {
  local microvfm_repo="${MICROVFM_REPO:-$HOME/GitHub/microvfm}"
  local expected_microvfm_revision="b4066bd10a989abb4ce5252227f67ae122e65c63"
  local microvfm_revision microvfm_changes
  if ! microvfm_revision="$(git -C "$microvfm_repo" rev-parse --verify HEAD 2>/dev/null)"; then
    printf 'Expected a microvfm Git checkout at %s. Set MICROVFM_REPO to its path.\n' "$microvfm_repo" >&2
    return 1
  fi
  if [[ "$microvfm_revision" != "$expected_microvfm_revision" ]]; then
    printf 'Expected microvfm commit %s, found %s in %s.\n' \
      "$expected_microvfm_revision" "$microvfm_revision" "$microvfm_repo" >&2
    return 1
  fi
  microvfm_changes="$(git --no-optional-locks -C "$microvfm_repo" status --porcelain --untracked-files=all -- \
    src/microvfm ':(exclude,glob)src/microvfm/**/__pycache__/**')"
  if [[ -n "$microvfm_changes" ]]; then
    printf 'Expected clean microvfm source at %s. Git reports:\n%s\n' "$microvfm_repo" "$microvfm_changes" >&2
    return 1
  fi

  export PYTHONPATH="$microvfm_repo/src:$PYTHONPATH"
  export PYTHONDONTWRITEBYTECODE=1
  printf 'microvfm Git commit %s\n' "$microvfm_revision"
  "$PY" - "$microvfm_repo" <<'PYTHON'
import sys
from pathlib import Path

import microvfm

expected = (Path(sys.argv[1]) / "src" / "microvfm" / "__init__.py").resolve()
actual = Path(microvfm.__file__).resolve()
if actual != expected:
    raise SystemExit(f"Expected microvfm from {expected}, imported {actual}.")
print(f"microvfm source {actual}")
PYTHON
}

# dino_peft_path <key>
# Echo one entry from configs/paths.yaml (honouring DINO_PEFT_* overrides), so
# sweep scripts read machine paths from the same place the configs do.
dino_peft_path() {
  "$PY" -c 'import sys; from dino_peft.config import load_paths; print(load_paths()[sys.argv[1]])' "$1"
}
