#!/usr/bin/env bash
# Submit the four repeat-1 ablation runs by default.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source slurm/lib/common.sh

if [[ ! -x "$PY" ]]; then
  echo "Python not found at '$PY'. Set PY to the dino-peft environment's interpreter." >&2
  exit 1
fi

repeat_is_set=false
for arg in "$@"; do
  case "$arg" in
    --rep|--rep=*)
      repeat_is_set=true
      break
      ;;
  esac
done
if [[ "$repeat_is_set" == false ]]; then
  set -- --rep 1 "$@"
fi

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m scripts.benchmark submit \
  --suite configs/benchmarks/pooled_ablation.yaml "$@"
