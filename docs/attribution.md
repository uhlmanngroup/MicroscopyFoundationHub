# Licenses and acknowledgments

The original Microscopy Foundation Hub code is distributed under the [MIT License](../LICENSE).
Obtain pretrained weights and datasets from their publishers under the applicable terms. Keep
downloaded assets and generated checkpoints on cluster storage outside the Git checkout.

## Models

| Benchmark backbone | Code and checkpoint terms | Reference |
| --- | --- | --- |
| DINOv2 ViT/14 with registers | Apache-2.0 for the upstream implementation and the pretrained backbones used here. [Meta AI release](https://github.com/facebookresearch/dinov2#license) | [Oquab et al., 2023](https://arxiv.org/abs/2304.07193), [Darcet et al., 2023](https://arxiv.org/abs/2309.16588) |
| DINOv3 ViT/16 | Meta's DINOv3 License applies to both upstream code and weights. Request access to the PyTorch checkpoints from Meta. [License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), [access request](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) | [Siméoni et al., 2025](https://arxiv.org/abs/2508.10104) |
| OpenCLIP ViT-L/14 and ViT-H/14 | MIT for the implementation. LAION lists MIT for both exact checkpoints used here. [Code license](https://github.com/mlfoundations/open_clip/blob/main/LICENSE), [ViT-L/14](https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K), [ViT-H/14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) | [Cherti et al., 2023](https://arxiv.org/abs/2212.07143) |
| TorchVision ResNet-50 | BSD-3-Clause for TorchVision. Its ImageNet-1K checkpoints may carry additional terms derived from the training data. [Code license](https://github.com/pytorch/vision/blob/main/LICENSE), [TorchVision model terms](https://docs.pytorch.org/vision/stable/models.html) | [He et al., 2016](https://arxiv.org/abs/1512.03385) |

Sections 1(b)(i–ii) of the DINOv3 License require acknowledging use of DINOv3 materials in
research publications and including a copy of the agreement when distributing covered materials
or derivatives under its terms. Full fine-tuning checkpoints include the backbone weights.
Check the applicable terms before publishing or sharing any DINOv3 checkpoint, including
adapter-only artifacts. [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md#1-license-rights-and-redistribution)

Point benchmark YAML at the local checkpoint so saved run configurations contain a
filesystem path.

The Lucchi++ repeat-1 software replay uses the cluster's DINOv3 checkout at
`54694f7627fd815f62a5dcc82944ffa6153bbb76` and Meta's
`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` checkpoint for evaluation.
[Code and checkpoint release](https://github.com/facebookresearch/dinov3/tree/54694f7627fd815f62a5dcc82944ffa6153bbb76) ·
[License for that revision](https://github.com/facebookresearch/dinov3/blob/54694f7627fd815f62a5dcc82944ffa6153bbb76/LICENSE.md)

## Datasets

| Dataset | Source and terms |
| --- | --- |
| Lucchi++ and Kasthuri++ | Cite Casser et al. (2020) and the original Lucchi et al. (2012) and Kasthuri et al. (2015) datasets as applicable. The authors' download page makes the re-annotated datasets available without stating a redistribution license. Check with the rights holders before redistributing the images or annotations. [Dataset release](https://sites.google.com/view/connectomics), [Casser et al.](https://proceedings.mlr.press/v121/casser20a.html) |
| Drosophila VNC | The GitHub release that supplies the data specifies CC BY-NC-SA 3.0 and asks publications to cite Gerhard et al. (2013). The Figshare citation record lists CC BY 4.0 and links to GitHub for the files. Follow the terms for the release that supplied your files. [Dataset release](https://github.com/unidesigner/groundtruth-drosophila-vnc#license), [Gerhard et al.](https://doi.org/10.6084/m9.figshare.856713) |
| DeepBacs | Cite Spahn et al. (2022) and the deposit for each dataset used. Use the license and attribution attached to the exact deposit. [Paper](https://doi.org/10.1038/s42003-022-03634-z), [E. coli](https://doi.org/10.5281/zenodo.5550935), [S. aureus](https://doi.org/10.5281/zenodo.5550933), [B. subtilis](https://doi.org/10.5281/zenodo.5550968) |
| MoNuSAC 2020 | The challenge data is released under CC BY-NC-SA 4.0. Cite Verma et al. (2021). [Challenge data and terms](https://monusac-2020.grand-challenge.org/Data/), [paper](https://doi.org/10.1109/TMI.2021.3085712) |
| Open Images | The benchmark's natural-image subset uses the V4 downloads. Google lists the images as CC BY 2.0 and asks users to verify licensing for each image. Google annotations are CC BY 4.0. Cite Kuznetsova et al. (2020). [V4 downloads](https://storage.googleapis.com/openimages/web/download_v4.html), [V4 license and citation](https://storage.googleapis.com/openimages/web/factsfigures_v4.html) |

## Publications and acknowledgments

Cite the benchmark preprint, *Are Vision Foundation Models Foundational for Electron
Microscopy Image Segmentation?* [Fuster-Barceló and Uhlmann, arXiv:2602.08505](https://arxiv.org/abs/2602.08505).

For manuscripts reporting the DINOv3 benchmarks, use an acknowledgment such as the following.

> This work used DINOv3 models and pretrained weights from Meta AI (Siméoni et al., 2025).
> The benchmark experiments ran on the University of Zurich's ScienceCluster, operated by Science IT.

[DINOv3 paper](https://arxiv.org/abs/2508.10104) · [UZH ScienceCluster](https://docs.s3it.uzh.ch/cluster/overview/)

- Our feature-space Fréchet analysis follows the use of DINOv2 embeddings described by Stein
  et al. and FD-DINOv2. The implementation calls the Apache-2.0-licensed pytorch-fid library.
  [Stein et al.](https://arxiv.org/abs/2306.04675), [FD-DINOv2](https://github.com/justin4ai/FD-DINOv2), [pytorch-fid](https://github.com/mseitzer/pytorch-fid)
- Prior work on microscopy domain gaps and parameter-efficient adaptation informed the
  benchmark. [DINOSim](https://doi.org/10.1002/jemt.70194), [dinov3-finetune](https://github.com/RobvanGastel/dinov3-finetune), [ExPLoRA](https://github.com/samar-khanna/ExPLoRA)
