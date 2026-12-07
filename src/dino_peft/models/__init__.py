"""Segmentation model construction and checkpoint loading."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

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


def read_segmentation_checkpoint(
    path: str | Path,
    fallback_config: Mapping[str, Any],
    *,
    device: torch.device | str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a checkpoint and return a copy of its saved settings for evaluation."""
    checkpoint = torch.load(path, map_location=device)
    return checkpoint, dict(checkpoint.get("cfg") or fallback_config)


def restore_segmentation_weights(
    backbone: nn.Module,
    head: nn.Module,
    checkpoint: Mapping[str, Any],
    *,
    lora_enabled: bool,
    warn: Callable[[str], None] = print,
) -> None:
    """Restore the head and any saved backbone weights after applying the tuning strategy."""
    head.load_state_dict(checkpoint["head"])
    full_backbone = checkpoint.get("backbone")
    if full_backbone:
        result = backbone.load_state_dict(full_backbone, strict=False)
        if result.missing_keys:
            warn(f"Missing backbone keys: {result.missing_keys[:10]}")
        if result.unexpected_keys:
            warn(f"Unexpected backbone keys: {result.unexpected_keys[:10]}")
        return

    backbone_state = backbone.state_dict()
    lora_state = checkpoint.get("backbone_lora", {})
    if not lora_enabled and lora_state:
        warn("Checkpoint has LoRA weights, but LoRA is disabled in eval config.")
    if lora_enabled and not lora_state:
        warn("LoRA enabled but checkpoint missing backbone_lora weights.")

    matched = 0
    for key, value in lora_state.items():
        if key in backbone_state:
            backbone_state[key] = value
            matched += 1
    if lora_state and matched == 0:
        warn("LoRA weights did not match any backbone keys; check backbone variant/config.")
    backbone.load_state_dict(backbone_state, strict=False)
