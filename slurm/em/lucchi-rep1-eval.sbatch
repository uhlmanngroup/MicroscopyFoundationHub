#!/usr/bin/bash -l
#SBATCH --job-name=lucchi-rep1-eval
#SBATCH --ntasks=1
#SBATCH --gpus=H100:1
#SBATCH --constraint=H100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=lucchi-rep1-eval-%j.out

source "${SLURM_SUBMIT_DIR:?}/slurm/lib/common.sh"
dino_peft_init

microvfm_repo="${MICROVFM_REPO:-$HOME/GitHub/microvfm}"
expected_microvfm_revision="b4066bd10a989abb4ce5252227f67ae122e65c63"
if ! microvfm_revision="$(git -C "$microvfm_repo" rev-parse --verify HEAD 2>/dev/null)"; then
  printf 'Expected a microvfm Git checkout at %s. Set MICROVFM_REPO to its path.\n' "$microvfm_repo" >&2
  exit 1
fi
if [[ "$microvfm_revision" != "$expected_microvfm_revision" ]]; then
  printf 'Expected microvfm commit %s, found %s in %s.\n' \
    "$expected_microvfm_revision" "$microvfm_revision" "$microvfm_repo" >&2
  exit 1
fi
microvfm_changes="$(git --no-optional-locks -C "$microvfm_repo" status --porcelain --untracked-files=all -- \
  src/microvfm ':(exclude,glob)src/microvfm/**/__pycache__/**')"
if [[ -n "$microvfm_changes" ]]; then
  printf 'Expected clean microvfm source at %s. Git reports:\n%s\n' "$microvfm_repo" "$microvfm_changes" >&2
  exit 1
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

scratch_root="$(dino_peft_path scratch_root)"
data_root="$(dino_peft_path data_root)"
reference_run="$scratch_root/dinov3/em/seg/lucchi-nolora/2026-09-10_em_lucchi_dinov3_frozen_seg_rep1"
lucchi_root="$data_root/EM/Lucchi++"
eval_dir="$(mktemp -d "$scratch_root/lucchi-rep1-eval.XXXXXX")"
printf 'Evaluation output %s\n' "$eval_dir"

"$PY" -m scripts.eval_em_seg \
  --cfg "$reference_run/config_used.yaml" \
  --ckpt "$reference_run/ckpts/best_model.pt" \
  --test-img-dir "$lucchi_root/Test_In" \
  --test-mask-dir "$lucchi_root/Test_Out" \
  --output-dir "$eval_dir" | tee "$eval_dir/eval.log"

"$PY" - "$reference_run/metrics.json" "$eval_dir/metrics.json" "$eval_dir/eval.log" <<'PYTHON'
import json
import sys
from pathlib import Path


def foreground_iou(path):
    return json.loads(Path(path).read_text())["eval"]["foreground_iou"]


archived, fresh = map(foreground_iou, sys.argv[1:3])
log = Path(sys.argv[3]).read_text().splitlines()
expected_iou = 0.7254622173045868
print(f"Archived foreground IoU {archived}")
print(f"Fresh foreground IoU    {fresh}")
print(f"Delta                  {fresh - archived:+.12g}")
if "[eval_em_seg] test pairs=165" not in log:
    raise SystemExit("Expected 165 Lucchi++ test pairs.")
if fresh != archived or archived != expected_iou:
    raise SystemExit(f"Expected the archived foreground IoU of {expected_iou} exactly.")
print("Verified 165 test pairs and exact foreground IoU match.")
PYTHON
