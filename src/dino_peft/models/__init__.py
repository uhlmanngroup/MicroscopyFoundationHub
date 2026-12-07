"""Segmentation model components."""

import torch
from torch import nn

from .head_seg1x1 import SegHeadDeconv
from .head_unet import UNetDecoder


def build_segmentation_head(
    backbone_name: str,
    embed_dim: int,
    num_classes: int,
    *,
    device: torch.device | str,
) -> tuple[nn.Module, bool]:
    """Build the benchmark head and report whether it uses multiscale features."""
    use_unet = backbone_name.lower() == "resnet50"
    if use_unet:
        head = UNetDecoder(
            encoder_channels=(64, 256, 512, 1024, 2048),
            num_classes=num_classes,
        )
    else:
        head = SegHeadDeconv(
            in_ch=embed_dim,
            num_classes=num_classes,
            n_ups=4,
            base_ch=512,
        )
    return head.to(device), use_unet
