"""Reuse a single source's exact training and validation samples from Experiment A."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from dino_peft.datasets.pooled_ablation import (
    DATASET_GROUPS,
    _deepbacs_train_mapping,
    _native_deepbacs_sample,
)


@dataclass(frozen=True)
class SourceSubset:
    family: str
    source: str
    subset_seed: int
    split_seed: int
    batch_size: int
    source_image_ids: tuple[str, ...]
    selected_pairs: tuple[dict[str, str], ...]
    validation: tuple[str, ...]
    matched_train_samples: int
    manifest: Path
    manifest_sha256: str


def load_source_subset(path: str | Path, source: str, *, mapping_path: str | Path | None = None) -> SourceSubset:
    """Read and validate a completed Experiment A manifest without importing Torch."""
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    manifest = json.loads(raw)
    family = manifest["family"]
    groups = DATASET_GROUPS.get(family, ())
    if manifest["experiment"] != "A" or source not in groups:
        raise ValueError(f"Expected an Experiment A manifest covering {source}: {path}")

    all_rows = manifest["selected_pairs"]
    validation = tuple(manifest["validation"])
    selected = tuple(row for row in all_rows if row["dataset"] == source)
    selected_ids = tuple(manifest["selected_source_ids"][source])
    quota = min(manifest["eligible_source_image_counts"][group] for group in groups)
    if (quota < 1 or len(selected_ids) != quota or len(set(selected_ids)) != quota
            or manifest["source_image_counts"][source] != quota
            or len(selected) != manifest["loader_sample_counts"][source]
            or {row["source_image_id"] for row in selected} != set(selected_ids)):
        raise ValueError(f"Invalid Experiment A training counts for {source}: {path}")

    mapped_rows = None
    if family == "deepbacs" and (
        mapping_path or any(stem.startswith(tuple(f"{group}-train-" for group in groups)) for stem in validation)
    ):
        if not mapping_path:
            mapping_path = Path(selected[0]["image"]).parent.parent.parent / "mapping.csv"
        mapped_rows = _deepbacs_train_mapping(Path(mapping_path).expanduser())

    def identify(stem: str) -> tuple[str, str]:
        if family == "em":
            group, _, split_id = stem.partition("-")
            if group not in groups or not split_id.startswith("train-"):
                raise ValueError(f"Invalid staged EM training ID {stem!r} in {path}")
            return group, stem
        if mapped_rows is not None:
            if stem not in mapped_rows:
                raise ValueError(f"Unmapped staged DeepBacs training ID {stem!r} in {path}")
            row, image_id = mapped_rows[stem]
            return row["source_dataset"], image_id
        return _native_deepbacs_sample(stem)

    validation_sources = {stem: identify(stem) for stem in validation}
    if len(validation_sources) != len(validation):
        raise ValueError(f"Duplicate validation IDs in {path}")
    source_validation = tuple(stem for stem, (group, _) in validation_sources.items() if group == source)
    if not source_validation:
        raise ValueError(f"Experiment A has no {source} validation samples: {path}")
    held_out_ids = {validation_sources[stem][1] for stem in source_validation}
    if held_out_ids.intersection(selected_ids):
        raise ValueError(f"A source image appears in both training and validation for {source}: {path}")

    image_stems = set()
    for row in selected:
        image, mask = Path(row["image"]), Path(row["mask"])
        if (image.stem != mask.stem or image.stem in image_stems
                or identify(image.stem) != (source, row["source_image_id"])):
            raise ValueError(f"Invalid or duplicate selected pair {image.name}, {mask.name} in {path}")
        image_stems.add(image.stem)

    batch_size = int(manifest["batch_size"])
    train_counts = manifest["original_train_loader_sample_counts"]
    train_samples = sum(train_counts[group] for group in groups)
    if (batch_size < 1 or train_samples < len(all_rows)
            or (train_samples + batch_size - 1) // batch_size != manifest["original_batches_per_epoch"]):
        raise ValueError(f"Invalid Experiment A optimizer cadence: {path}")

    return SourceSubset(
        family, source, int(manifest["subset_seed"]), int(manifest["split_seed"]), batch_size,
        selected_ids, selected, source_validation, train_samples, path, hashlib.sha256(raw).hexdigest(),
    )


def resolve_source_subset(cfg: dict, pairs: list[tuple[Path, Path]]) -> tuple[list[int], list[int], int, dict]:
    """Resolve manifest order to the current paired dataset and record its provenance."""
    option = cfg["source_subset"]
    subset = load_source_subset(option["manifest"], option["dataset"], mapping_path=option.get("mapping_path"))
    digest = option.get("manifest_sha256")
    if digest is not None and subset.manifest_sha256 != digest:
        raise ValueError(f"Experiment A manifest changed after the source run was planned: {subset.manifest}")
    if (cfg["modality"], cfg["seed"], cfg["split_seed"], cfg["batch_size"]) != (
        subset.family, subset.subset_seed, subset.split_seed, subset.batch_size,
    ):
        raise ValueError("Source run modality, seed, split seed, and batch size must agree with Experiment A")

    by_stem, by_pair = {}, {}
    for index, (image, mask) in enumerate(pairs):
        if image.stem in by_stem or image.stem != mask.stem:
            raise ValueError(f"Ambiguous staged image and mask pairing: {image}, {mask}")
        by_stem[image.stem] = index
        by_pair[image.name, mask.name] = index

    train_idx, selected_pairs = [], []
    for row in subset.selected_pairs:
        key = (Path(row["image"]).name, Path(row["mask"]).name)
        if key not in by_pair:
            raise ValueError(f"Experiment A selected image-mask pair is unavailable: {key}")
        index = by_pair[key]
        train_idx.append(index)
        image, mask = pairs[index]
        selected_pairs.append({**row, "image": str(image), "mask": str(mask)})

    missing_validation = set(subset.validation) - by_stem.keys()
    if missing_validation:
        raise ValueError(f"Experiment A validation samples are unavailable: {sorted(missing_validation)}")
    val_idx = [by_stem[stem] for stem in subset.validation]
    train_samples, batch_size = subset.matched_train_samples, subset.batch_size
    training_manifest = {
        "family": subset.family,
        "source": subset.source,
        "subset_seed": subset.subset_seed,
        "split_seed": subset.split_seed,
        "batch_size": batch_size,
        "matched_train_samples": train_samples,
        "original_batches_per_epoch": (train_samples + batch_size - 1) // batch_size,
        "source_image_ids": list(subset.source_image_ids),
        "source_image_count": len(subset.source_image_ids),
        "loader_sample_count": len(train_idx),
        "validation": list(subset.validation),
        "selected_pairs": selected_pairs,
        "experiment_a_manifest": str(subset.manifest),
        "experiment_a_manifest_sha256": subset.manifest_sha256,
    }
    return train_idx, val_idx, train_samples, training_manifest
