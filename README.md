# Microscopy Foundation Hub

Segmentation benchmark for DINOv2, DINOv3, OpenCLIP, and a ResNet50 U-Net
baseline across electron microscopy, DeepBacs light microscopy, and MoNuSAC
histopathology. The ViT experiments compare frozen backbones, LoRA, and
full fine-tuning. See the [benchmark preprint](https://arxiv.org/abs/2602.08505).

## Quick start on UZH ScienceCluster

The benchmark configs and Slurm jobs target H100 GPUs on UZH ScienceCluster.
The quick start uses the existing `dino-peft` Conda environment. The
[Conda definition](configs/environments/cluster-conda.yml) lists the base
packages, and the [dependency record](configs/environments/cluster-constraints.txt)
lists the CUDA PyTorch pair and other runtime versions used for the benchmark.

Keep a `microvfm` Git checkout at `$HOME/GitHub/microvfm`. If it lives elsewhere,
export `MICROVFM_REPO` with the checkout path before submitting. The model jobs
use the checkout directly, check the Git revision pinned in
[the shared Slurm startup](slurm/lib/common.sh), and log the revision and source path.

From the benchmark checkout, activate the Conda environment and add the
benchmark source to the Python path for the submission command.

```bash
module load miniforge3
conda activate "$HOME/data/conda/envs/dino-peft"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Set the storage locations in [configs/paths.yaml](configs/paths.yaml) for your
account and follow the [dataset setup](docs/data.md). Download the pretrained
weights for the backbone you will run. DINOv3 requires approved access and a
local checkout of the upstream source. [Weights and licenses](docs/attribution.md)

Inspect one Lucchi++ run before submitting it.

```bash
python -m scripts.benchmark submit --suite configs/benchmarks/dinov3.yaml \
  --cell em_lucchi_frozen --rep 1 --run-tag lucchi-check --dry-run --show-config
python -m scripts.benchmark submit --suite configs/benchmarks/dinov3.yaml \
  --cell em_lucchi_frozen --rep 1 --run-tag lucchi-check
```

For a direct `run` on the current machine, also add the pinned library checkout
to the Python path before running the command.

```bash
export PYTHONPATH="${MICROVFM_REPO:-$HOME/GitHub/microvfm}/src:$PYTHONPATH"
```
Use `--cfg path/to/experiment.yaml` for an individual YAML and `--set key=value`
for deliberate overrides. Each run stores its effective `config_used.yaml`,
checkpoint, test metrics, and logs under the configured results root.

- [Benchmark recipes, outputs, and analysis](docs/benchmark.md)
- [Dataset preparation](docs/data.md)
- [Licenses, citation, and acknowledgments](docs/attribution.md)
- [UZH ScienceCluster documentation](https://docs.s3it.uzh.ch/cluster/quickstart/)

Repository code is released under the [MIT license](LICENSE).
