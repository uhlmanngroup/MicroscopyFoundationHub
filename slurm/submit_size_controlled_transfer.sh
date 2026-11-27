#!/usr/bin/env bash
# Train the six Experiment A source subsets and evaluate off-diagonal transfer.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source slurm/lib/common.sh

if [[ ! -x "$PY" ]]; then
  echo "Python not found at '$PY'. Set PY to the dino-peft environment's interpreter." >&2
  exit 1
fi

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m scripts.size_controlled_transfer submit "$@"
