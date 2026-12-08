#!/usr/bin/bash -l
#SBATCH --job-name=feat-domain-pipeline
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out

source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/lib/common.sh"
dino_peft_init

# ---- User-overridable settings ----
CFG_PATH="${CFG_PATH:-configs/cluster/EM/triplet_feat_domain_pipeline_dinov2_large_head_center448.yaml}"
CHECKPOINT="${CHECKPOINT:-}"          # optional .pt for LoRA/adapted features
SKIP_FEATURES="${SKIP_FEATURES:-0}"   # 1 to skip extract_features
SKIP_PCA="${SKIP_PCA:-0}"             # 1 to skip PCA/UMAP
SKIP_DOMAIN="${SKIP_DOMAIN:-0}"       # 1 to skip domain analysis
KEEP_TEMP_CFG="${KEEP_TEMP_CFG:-0}"   # 1 to retain generated runtime cfg
DRY_RUN="${DRY_RUN:-0}"               # 1 to print commands only

if [ ! -f "$CFG_PATH" ]; then
  echo "[error] Config file not found: $CFG_PATH" >&2
  exit 2
fi

if [[ "$SKIP_FEATURES" != "1" && "$DRY_RUN" != "1" ]]; then
  dino_peft_use_microvfm
fi

ARGS=(--cfg "$CFG_PATH")
[ -n "$CHECKPOINT" ] && ARGS+=(--checkpoint "$CHECKPOINT")
[ "$SKIP_FEATURES" = "1" ] && ARGS+=(--skip-features)
[ "$SKIP_PCA" = "1" ] && ARGS+=(--skip-pca)
[ "$SKIP_DOMAIN" = "1" ] && ARGS+=(--skip-domain)
[ "$KEEP_TEMP_CFG" = "1" ] && ARGS+=(--keep-temp-cfg)
[ "$DRY_RUN" = "1" ] && ARGS+=(--dry-run)

echo "[pipeline-sbatch] python=$PY"
echo "[pipeline-sbatch] cfg=$CFG_PATH"
[ -n "$CHECKPOINT" ] && echo "[pipeline-sbatch] checkpoint=$CHECKPOINT"
echo "[pipeline-sbatch] flags: skip_features=$SKIP_FEATURES skip_pca=$SKIP_PCA skip_domain=$SKIP_DOMAIN dry_run=$DRY_RUN"

"$PY" scripts/run_feature_domain_pipeline.py "${ARGS[@]}"
