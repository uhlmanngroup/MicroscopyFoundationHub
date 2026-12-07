from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from microvfm.backbones import build_backbone as build_microvfm_backbone

from dino_peft.config import load_paths


def resolve_backbone_cfg(cfg: Mapping[str, Any]) -> dict:
    raw = dict(cfg.get("backbone") or {})
    name = str(raw.get("name") or cfg.get("backbone_name") or "dinov2").lower()
    variant = raw.get("variant") or cfg.get("dino_size") or cfg.get("variant")
    model = raw.get("model") or variant

    if name == "openclip":
        variant = model or variant or "ViT-L-14"
    if not variant:
        variant = "base"

    load_backend = raw.get("load_backend", "torchhub")
    weights = raw.get("weights") or cfg.get("weights")
    repo_dir = raw.get("repo_dir")
    num_register_tokens = raw.get("num_register_tokens")
    pretrained = raw.get("pretrained") or cfg.get("pretrained")
    preprocess = raw.get("preprocess") or {}
    return {
        "name": name,
        "variant": variant,
        "model": model or variant,
        "load_backend": load_backend,
        "weights": weights,
        "repo_dir": repo_dir,
        "num_register_tokens": num_register_tokens,
        "pretrained": pretrained,
        "preprocess": preprocess,
    }


def backbone_id(backbone_cfg: Mapping[str, Any]) -> str:
    name = backbone_cfg.get("name", "dinov2")
    variant = backbone_cfg.get("variant", "base")
    return f"{name}-{variant}"


def build_backbone(backbone_cfg: Mapping[str, Any], device: torch.device | str):
    weights_cache_dir = None
    name = str(backbone_cfg.get("name", "")).lower()
    if name == "resnet50" and not backbone_cfg.get("weights"):
        models_root = load_paths().get("models_root")
        if models_root:
            weights_cache_dir = Path(models_root).expanduser() / "resnet50"
    return build_microvfm_backbone(backbone_cfg, device=device, weights_cache_dir=weights_cache_dir)
