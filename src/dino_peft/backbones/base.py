"""Compatibility imports for model code provided by microvfm."""

from microvfm.backbones.base import (
    BackboneAdapter,
    BackboneOutput,
    infer_grid_size,
    infer_num_register_tokens,
    infer_patch_size,
    patch_tokens_to_grid,
    split_special_tokens,
)

__all__ = [
    "BackboneAdapter",
    "BackboneOutput",
    "infer_grid_size",
    "infer_num_register_tokens",
    "infer_patch_size",
    "patch_tokens_to_grid",
    "split_special_tokens",
]
