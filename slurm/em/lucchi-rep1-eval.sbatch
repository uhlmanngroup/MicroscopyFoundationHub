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
  --output-dir "$eval_dir"

"$PY" - "$reference_run/metrics.json" "$eval_dir/metrics.json" <<'PYTHON'
import json
import sys
from pathlib import Path


def foreground_iou(path):
    return json.loads(Path(path).read_text())["eval"]["foreground_iou"]


archived, fresh = map(foreground_iou, sys.argv[1:])
print(f"Archived foreground IoU {archived}")
print(f"Fresh foreground IoU    {fresh}")
print(f"Delta                  {fresh - archived:+.12g}")
print(f"Match at six decimals  {f'{fresh:.6f}' == f'{archived:.6f}'}")
PYTHON
