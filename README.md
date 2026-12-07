# Microscopy Foundation Hub

Segmentation benchmark for DINOv2, DINOv3, OpenCLIP, and a ResNet50 U-Net
baseline across electron microscopy, DeepBacs light microscopy, and MoNuSAC
histopathology. The ViT experiments compare frozen backbones, LoRA, and
full fine-tuning. See the [benchmark preprint](https://arxiv.org/abs/2602.08505).

## Quick start on UZH ScienceCluster

The benchmark configs and Slurm jobs target H100 GPUs on the UZH ScienceCluster.
From the repository checkout, create the environment once in an interactive
ScienceCluster session.

```bash
module load miniforge3
conda env create --prefix "$HOME/data/conda/envs/dino-peft" -f configs/environments/cluster-conda.yml
conda activate "$HOME/data/conda/envs/dino-peft"
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  'torch==2.5.1+cu121' 'torchvision==0.20.1+cu121'
python -m pip install -c configs/environments/cluster-constraints.txt -e . /path/to/microvfm-0.1.0-py3-none-any.whl
```

Build the `microvfm` wheel from the library checkout and transfer it to the
cluster. Substitute its absolute path in the install command. This benchmark
pins `microvfm==0.1.0` for model adapters, segmentation heads, LoRA, and
checkpoint loading.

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

The same command with `run` in place of `submit` runs on the current machine.
Use `--cfg path/to/experiment.yaml` for an individual YAML and `--set key=value`
for deliberate overrides. Each run stores its effective `config_used.yaml`,
checkpoint, test metrics, and logs under the configured results root.

- [Benchmark recipes, outputs, and analysis](docs/benchmark.md)
- [Dataset preparation](docs/data.md)
- [Licenses, citation, and acknowledgments](docs/attribution.md)
- [UZH ScienceCluster documentation](https://docs.s3it.uzh.ch/cluster/quickstart/)

Repository code is released under the [MIT license](LICENSE).
