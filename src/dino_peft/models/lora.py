"""Compatibility imports for model code provided by microvfm."""

from microvfm.models.lora import (
    LoraAudit,
    LoraConfig,
    LoRALinear,
    LoRAMultiheadAttention,
    apply_peft,
    discover_lora_targets,
    inject_lora,
    inject_lora_by_names,
    lora_parameters,
    resolve_full_finetune,
    resolve_lora_cfg,
)

__all__ = [
    "LoraAudit",
    "LoraConfig",
    "LoRALinear",
    "LoRAMultiheadAttention",
    "apply_peft",
    "discover_lora_targets",
    "inject_lora",
    "inject_lora_by_names",
    "lora_parameters",
    "resolve_full_finetune",
    "resolve_lora_cfg",
]
