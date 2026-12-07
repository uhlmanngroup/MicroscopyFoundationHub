# Running the benchmark

The versioned recipes describe the microscopy segmentation benchmark and
its controls. Single-dataset runs, joint training, and frozen-head transfer
provide baselines for future experiments. Transfer evaluates a trained source
head on target test images without updating its parameters.

## Repository layout

| Path | Contents |
|---|---|
| `configs/benchmarks/` | Named benchmark suites with datasets, tuning modes, repetition seeds, and output identities |
| `configs/cluster/` | Experiment YAMLs organized by domain, plus analysis configs |
| `configs/environments/` | ScienceCluster and macOS environment definitions |
| `configs/mac/` | Earlier local experiment and analysis recipes |
| `src/dino_peft/` | Dataset loaders, adapters, heads, training, and analysis |
| `scripts/` | Benchmark launcher and data preparation, evaluation, and reporting commands |
| `slurm/` | UZH ScienceCluster jobs |
| `docs/history/` | Earlier paper rerun procedures and provenance |

The Python package is named `dino_peft`. Run the documented commands from the
repository checkout with the environment active.

## Configuration

A run uses the experiment YAML, with inherited settings filled in via
`extends: defaults` or another YAML under `configs/`. A suite adds its shared
settings, then the named cell settings, then the selected repetition settings.
An explicit, repeatable `--set dotted.key=value` takes precedence. Values use
YAML syntax. The Slurm submission records a snapshot of the resulting
configurations before it queues the job array.

Each training run needs an explicit integer seed. The standard five-repetition
suites pair training seeds 1–5 with validation split seeds 101–105 across
backbones. A single-file run can set both in its YAML or pass them explicitly.

```bash
python -m scripts.benchmark run \
  --cfg configs/cluster/EM/lucchi_resnet50_fullft_cluster.yaml \
  --set seed=1 --set split_seed=101 --set experiment_id=lucchi-resnet50-check \
  --dry-run --show-config
```

See [defaults.yaml](../configs/defaults.yaml) for shared optimizer, validation,
and early stopping settings. The tuning flags are `use_lora` and
`full_finetune`. With both false, the decoder alone is trained. LoRA targets
ViT attention projections and the current benchmark uses rank 16 and alpha 32.
The ResNet50 baseline uses full fine-tuning with a U-Net decoder. Saved
`config_used.yaml` files record the rank and other parameters of older runs.
For configs with a nested `lora` block, set `lora.rank` and `lora.alpha` to
override those values explicitly.

EM uses the experiment's patch-aligned resize and native-resolution masks
for metric computation. DeepBacs and MoNuSAC use an aligned 448 × 448 center
crop of the image and mask by default. Declare a crop with
`img_size: {mode: center_crop, size: [448, 448]}`. The size is `[height, width]`
and the crop keeps the original pixel spacing. The benchmark resolves the
legacy `native` and `center_crop_size` settings for these segmentation runs to
the equivalent crop. Feature extraction accepts the same mode under
`runtime.img_size`.

### Machine paths and pretrained weights

[configs/paths.yaml](../configs/paths.yaml) describes the original
ScienceCluster account layout. Set the paths for your account there or use
the corresponding `DINO_PEFT_<KEY>` variables. Those variables supply
machine locations referenced by `${...}` placeholders in YAML.

| Key | Purpose |
|---|---|
| `data_root` | Staged datasets such as `EM/`, `deepbacs/`, and `monusac_448/` |
| `results_root` | Persistent storage |
| `scratch_root` | Scratch storage for benchmark outputs |
| `models_root` | Downloaded pretrained checkpoints |
| `ckpt_root` | Separate trained checkpoint storage used by older analysis configs |
| `dinov3_repo` | Local clone of Meta's DINOv3 repository |
| `joint_em_data_root` | EM data used by the joint-training diagnostic |

DINOv3-L configs typically expect
`${models_root}/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`.
Use the variant and filename in the resolved config. Record the upstream
checkout revision for any run you intend to reproduce.

DINOv2 loads public checkpoints through Torch Hub by default. For offline
runs, use a local DINOv2 checkout in `backbone.repo_dir` and the matching
register-model state dict in `backbone.weights`. OpenCLIP downloads by the
configured model and pretrained tag. Set `backbone.weights` with a local
checkpoint and clear `backbone.pretrained` to bypass the download. ResNet50
can load a local `backbone.weights` file or fetch the named ImageNet weights.
Sources and terms are in [licenses and acknowledgments](attribution.md).

### Launching on the cluster

Omit `--cell` and `--rep` to select all cells and repetitions in a suite.
Repeat either option to select several. A new `--run-tag` creates independent
output paths when repeating a suite. `--parallel` limits how many Slurm tasks
can run at once. Site resource defaults are declared in
[benchmark.sbatch](../slurm/benchmark.sbatch). Use `--mem` and `--time` when
a job needs a different allocation.

| Suite in `configs/benchmarks/` | Scope |
|---|---|
| `dinov3.yaml` | Frozen EM singles, plus DeepBacs and MoNuSAC cells |
| `openclip.yaml` | OpenCLIP segmentation cells across all three domains |
| `resnet50.yaml` | Full fine-tuning CNN controls across all three domains |
| `em_triplet_corrected.yaml` | Corrected joint EM cells from the first rerun |
| `em_triplet_missing.yaml` | Additional corrected joint EM cells |
| `missing_paper_20261020.yaml` | [Eight additional paper cells from October 2026](history/missing-paper-2026-10-20.md) |
| `pooled_ablation.yaml` | Frozen DINOv3-L balanced and size-controlled triplets for EM and DeepBacs |

For joint EM, stage the corrected triplet and use the corresponding cells in
`em_triplet_corrected.yaml` and `em_triplet_missing.yaml`.
See the [data guide](data.md#corrected-three-dataset-benchmark).
The [archived triplet recipe](../configs/benchmarks/history/em_triplet_original.yaml)
keeps the original output identities. `slurm/legacy/` retains earlier launchers
for interpreting historical results.

### Offline W&B smoke test

Add the pinned W&B SDK to the existing ScienceCluster environment from the
repository root. The SDK is W&B 0.29.0 from conda-forge, licensed under MIT.
This release has a Linux build for Python 3.10.
[Conda package](https://anaconda.org/conda-forge/wandb/files) · [SDK release and license](https://pypi.org/project/wandb/0.29.0/)

```bash
module load miniforge3
conda env update --prefix "$HOME/data/conda/envs/dino-peft" \
  --file configs/environments/cluster-conda.yml
conda activate "$HOME/data/conda/envs/dino-peft"
export PY="$CONDA_PREFIX/bin/python"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Preview the three-epoch Lucchi++ run. Repeat 1 uses training seed 1 and split
seed 101. This launches one Slurm task when submitted with the dry-run flags
removed.

```bash
python -m scripts.benchmark submit \
  --suite configs/benchmarks/dinov3.yaml \
  --cell em_lucchi_frozen --rep 1 --run-tag lucchi-check \
  --set epochs=3 --set wandb=true --dry-run --show-config
```

`wandb=true` enables offline logging. The launcher saves one
`wandb/offline-run-*` directory inside the benchmark output after test
evaluation. The record contains the two loss curves and the scalar test
foreground IoU. Keep the normal run files, including previews and checkpoints,
in the benchmark output.

On a machine with network access to W&B and the W&B CLI, run `wandb login` if
needed and sync the specific offline directory. Use the entity and project
slugs from the private project's URL.
[Offline sync guide](https://docs.coreweave.com/support/models/articles/is-it-possible-to-save-metrics-offline-a)

```bash
wandb sync --entity "$WANDB_ENTITY" --project "$WANDB_PROJECT" "$OFFLINE_RUN_DIR"
```

Check for three points each in `train/loss` and `val/loss` on the epoch axis.
Compare the W&B summary value `test/foreground_iou` with
`eval.foreground_iou` in the run's `metrics.json`. Both values come from the
held-out test evaluation of `ckpts/best_model.pt`.

### Pooled training data ablation

The [ablation suite](../configs/benchmarks/pooled_ablation.yaml) reserves the
same validation samples as the corresponding full triplet repeat. It selects
`N` original source images per dataset for A and `floor(N / 3)` for B, where
`N` is the smallest eligible dataset after reserving validation. DeepBacs
excludes every tile whose source frame contributes to validation. The selected
frames keep their paired benchmark tiles, including the four SplineDist
quadrants in each eligible B. subtilis frame.

```bash
bash slurm/submit_pooled_ablation.sh --dry-run
bash slurm/submit_pooled_ablation.sh
```

Run these commands from the repository root on ScienceCluster. The submit
script defaults to repeat 1, which queues one job per configuration.
To save subset manifests without training in an environment that can import
PyTorch, run `python -m scripts.data.plan_pooled_ablation --rep 1 --output-dir outputs/pooled-preflight`.

Repeat 1 uses 39 and 12 source images in EM and 12 and 3 in DeepBacs. The
DeepBacs subsets contain 36 and 9 loader samples. The trainer draws successive
shuffled passes through a subset to match the original updates per validation
check (120 for EM, 52 for DeepBacs). The original patience of 20 validation
checks determines when training stops. `training_subset.json` records the
chosen source frames and staged image–mask pairs. `metrics.json` records the
actual updates at stopping and at the best checkpoint.

Pass `--rep 2 --rep 3 --rep 4 --rep 5` to the submit script for the remaining
repeats. Exact quotas can vary with the original validation split for each
repeat. Use a fresh preflight output path for another selection.

To build the tables and figures, pass the `training_subset.json` from each
completed run as a separate `--manifest` argument to
`python -m scripts.analysis.summarize_pooled_ablation --output-dir DIR`.
The report reads the `metrics.json` alongside each manifest. A preflight
manifest supplies counts while its test results are pending.

### Size-controlled cross-domain transfer

The transfer extension trains one frozen DINOv3 ViT-L/16 head per source from
the completed Experiment A manifests. It uses the exact 13 source images per
EM dataset and four per DeepBacs dataset, including their existing paired
tiles. Each head uses its own source's portion of the A validation split and
the same optimizer update cadence as A (120 for EM, 52 for DeepBacs).

From the repository root on ScienceCluster, inspect the planned checkpoints,
manifests, and target tests before submitting:

```bash
bash slurm/submit_size_controlled_transfer.sh --dry-run
bash slurm/submit_size_controlled_transfer.sh
```

The archived individual VNC and B. subtilis models used different training
images. The VNC source used 15 slices from the original individual VNC split,
while the controlled run uses the 13 slices in the Experiment A manifest.
The B. subtilis source used 29 tiles from eight frames, while the controlled
run uses 16 tiles from four frames. The submission uses the benchmark's H100
array and existing Python environment.

Each source is evaluated on the other two datasets with the original
cross-domain test protocol. This uses the individual VNC test split and the
60 paired E. coli test tiles. After all GPU tasks succeed, a dependent job
compares foreground IoU for the 12 directed pairs against the archived
five-seed transfer results. The tables and figures are under
`${scratch_root}/size-controlled-transfer/dinov3/evaluation/comparison/`.
If the A run folders moved, pass their manifests as `--em-manifest PATH`
and `--deepbacs-manifest PATH` to the submit script.

### Running on another machine

Use the same launcher and set the path placeholders for your machine. For
macOS, create the environment from
[mac-conda.yml](../configs/environments/mac-conda.yml) and run
`python -m pip install -e .`. For tests or supplementary scoring and
visualization, install `.[analysis,test]`. On ScienceCluster, use the
constraints file for that installation as well.

## Result files

The output path is `<results_root>/<modality>/<task_type>/<experiment_id>/`.
Most recipes include the backbone in `results_root` and the dataset and tuning
group in `task_type`. The run directory contains:

- `config_used.yaml` and `run_info.txt` with the run settings and Git revision.
- `ckpts/` with best and last checkpoints.
- `metrics.json` and `metrics_test.csv` with segmentation IoU and Dice.
- `figs/` with visual previews and `logs/slurm.out` for cluster launches.

Composite outputs can report per-source scores. Keep the source dataset prefix
on staged sample names. Triplet runs use `triplet` in the configured data paths,
task type, or experiment ID to identify that breakdown. Use
`scripts/utils/check_sample_groups.py` to inspect the source groups.

To evaluate a checkpoint again or build a run summary:

```bash
python -m scripts.eval_em_seg --cfg "$RUN_DIR/config_used.yaml"
python scripts/analysis/summarize_seg_results.py --root "$RESULTS_ROOT"
```

## Supplementary analyses

- **Frozen-head transfer.** `python scripts/eval_transferability.py --dry-run`
  lists the expected source checkpoints. On the cluster,
  `bash slurm/submit_transferability_dinov3_frozen.sh` submits the evaluations
  and their aggregation. The saved source head and preprocessing are used with
  the target config's test pairing and masks. The summary reports per-target
  scores and sample standard deviations across five trained heads. Use
  `--include-diagonal` for in-domain controls and `--list-missing` to locate
  unfinished jobs. The default run names come from the September 2026 DINOv3
  cells. Use the original suite run tags when regenerating those checkpoints.
- **Feature-space analyses.** `scripts/extract_features.py`,
  `scripts/run_pca.py`, and `scripts/run_domain_analysis.py` take experiment
  YAMLs. See [the three-way domain-shift configs](../configs/cluster/domain_shift/)
  and [Slurm jobs](../slurm/domain_shift/). `scripts/ood_detection.py` runs
  Mahalanobis OOD scoring.
- **Joint-training diagnostic.** [Method and run guide](joint_training_metric.md)
  for frozen-feature direction alignment and the shared linear probe.
- **Optional instance scoring.** `scripts/analysis/postprocess_instance_eval.py`
  scores connected-component predictions from a trained segmentation model.
