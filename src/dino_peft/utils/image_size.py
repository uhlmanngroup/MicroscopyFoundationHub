"""Image size settings used by the benchmark datasets."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from microvfm.backbones.image_size import (
    DEFAULT_IMG_SIZE_CFG,
    ResizeSpec,
    compute_resized_hw,
    parse_img_size_config,
)

__all__ = ["DEFAULT_IMG_SIZE_CFG", "ResizeSpec", "compute_resized_hw", "parse_img_size_config"]


def is_center_crop(img_size: Any) -> bool:
    return isinstance(img_size, Mapping) and str(img_size.get("mode", "")).lower() == "center_crop"


def resolve_segmentation_img_size(cfg: Mapping[str, Any]) -> tuple[Any, int | list[int]]:
    """Resolve the geometry and crop metadata for current and archived runs."""
    img_size = cfg.get("img_size")
    if is_center_crop(img_size):
        spec = parse_img_size_config(img_size)
        crop_h, crop_w = spec.size
        size = [crop_h, crop_w]
        return {"mode": "center_crop", "size": size}, crop_h if crop_h == crop_w else size

    crop_size = int(cfg.get("center_crop_size", cfg.get("deepbacs_center_crop_size", 448)))
    if crop_size <= 0:
        raise ValueError(f"center_crop_size must be positive, got {crop_size}")
    modality = str(cfg.get("modality", "em")).strip().lower()
    if modality in ("deepbacs", "monusac"):
        return {"mode": "center_crop", "size": [crop_size, crop_size]}, crop_size

    return deepcopy(DEFAULT_IMG_SIZE_CFG if img_size is None else img_size), crop_size
