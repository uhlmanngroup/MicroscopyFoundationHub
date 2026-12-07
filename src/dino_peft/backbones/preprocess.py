from __future__ import annotations

from typing import Any, Mapping

from microvfm.backbones.preprocess import build_preprocess_transform


def resolve_preprocess_cfg(cfg: Mapping[str, Any], default_img_size: Any) -> dict:
    backbone_cfg = cfg.get("backbone") if isinstance(cfg, Mapping) else None
    backbone_cfg = backbone_cfg or {}
    preprocess = dict(backbone_cfg.get("preprocess") or {})
    preprocess.setdefault("preset", "em")
    if "img_size" not in preprocess:
        preprocess["img_size"] = default_img_size
    return preprocess
