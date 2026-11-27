"""Select reproducible source-image subsets from the original triplet split."""

from __future__ import annotations

import csv
import random
import re
from collections import Counter
from pathlib import Path

DATASET_GROUPS = {
    "em": ("lucchi", "droso", "kasthuri"),
    "deepbacs": ("coli", "aureus", "subtilis"),
}
TILE_SUFFIX = re.compile(r"__y\d{4,}_x\d{4,}$")
SPLINEDIST_TRAIN_PATCH = re.compile(r"train_([1-8])_[1-4]")
COLI_TRAIN_FRAME = re.compile(r"pos\d+_frame_\d+")
AUREUS_TRAIN_FRAME = re.compile(r"JE2NileRed_oilp22_PMP_101220_(?:00[1-6])?")


def split_indices(n: int, val_ratio: float, split_seed: int) -> tuple[list[int], list[int]]:
    """Reproduce the benchmark's validation split on the full paired dataset."""
    import torch

    n_val = max(1, int(round(n * val_ratio)))
    n_train = n - n_val
    generator = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(n, generator=generator).tolist()
    return perm[:n_train], perm[n_train:]


def _subtilis_parent_frame(source: str) -> str:
    quadrant = SPLINEDIST_TRAIN_PATCH.fullmatch(source)
    if quadrant is None:
        raise ValueError(f"Unrecognized B. subtilis SplineDist training patch: {source}")
    # Pixel matches against the CARE/U-Net full frames in the same release
    # identify the parent frame of each SplineDist quadrant.
    return f"train_{10 * int(quadrant[1]) - 3}"


def _native_deepbacs_sample(stem: str) -> tuple[str, str]:
    """Read the species and parent ID from a preserved DeepBacs filename."""
    source = TILE_SUFFIX.sub("", stem)
    if COLI_TRAIN_FRAME.fullmatch(source):
        return "coli", source
    if AUREUS_TRAIN_FRAME.fullmatch(source):
        return "aureus", source
    if SPLINEDIST_TRAIN_PATCH.fullmatch(source):
        return "subtilis", _subtilis_parent_frame(source)
    raise ValueError(
        f"Unrecognized native DeepBacs training filename: {stem}. "
        "Pass the original composer mapping for a renamed triplet."
    )


def _deepbacs_train_mapping(path: Path) -> dict[str, tuple[dict, str]]:
    """Read the train rows and source IDs from a DeepBacs composer mapping."""
    if not path.is_file():
        raise FileNotFoundError(
            f"DeepBacs source mapping not found: {path}. "
            "Pass the original triplet mapping.csv."
        )
    train_rows = {}
    test_sources = set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = {
            "source_dataset", "split", "new_stem", "new_image_rel", "new_mask_rel",
            "src_image_abs", "src_mask_abs",
        }
        if not fields.issubset(reader.fieldnames or ()):
            raise ValueError(f"Invalid DeepBacs composer mapping columns in {path}")
        for row in reader:
            group, split, stem = (row[key] for key in ("source_dataset", "split", "new_stem"))
            image_stem = Path(row["src_image_abs"]).stem
            mask_stem = Path(row["src_mask_abs"]).stem
            if (
                group not in DATASET_GROUPS["deepbacs"] or not image_stem
                or image_stem != mask_stem or not stem.startswith(f"{group}-{split}-")
            ):
                raise ValueError(f"Invalid DeepBacs source pair for {stem} in {path}")
            source = TILE_SUFFIX.sub("", image_stem)
            if split == "test":
                test_sources.add((group, source))
            elif split == "train":
                if group == "subtilis":
                    source = _subtilis_parent_frame(source)
                if stem in train_rows:
                    raise ValueError(f"Duplicate DeepBacs mapping row for {stem} in {path}")
                train_rows[stem] = (row, source)
            else:
                raise ValueError(f"Unexpected DeepBacs split {split!r} in {path}")

    for row, source in train_rows.values():
        if (row["source_dataset"], source) in test_sources:
            raise ValueError(f"DeepBacs source {source} appears in both train and test in {path}")
    return train_rows


def _mapped_deepbacs_samples(path: Path, pairs: list[tuple[Path, Path]]) -> list[tuple[str, str]]:
    """Recover parent IDs from the composer mapping, including copied triplets."""
    train_rows = _deepbacs_train_mapping(path)
    staged_stems = {image.stem for image, _ in pairs}
    if train_rows.keys() != staged_stems:
        raise ValueError(f"DeepBacs mapping {path} does not cover the same staged training pairs")

    samples = []
    for image, mask in pairs:
        row, source = train_rows[image.stem]
        if (row["new_image_rel"], row["new_mask_rel"]) != (
            f"train/images/{image.name}", f"train/masks/{mask.name}",
        ):
            raise ValueError(f"Staged DeepBacs pair {image.name} and {mask.name} differs from {path}")
        samples.append((row["source_dataset"], source))
    return samples


def select_training_subset(
    cfg: dict,
    pairs: list[tuple[Path, Path]],
    train_idx: list[int],
    val_idx: list[int],
) -> tuple[list[int], dict]:
    options = cfg["pooled_ablation"]
    family = options["family"]
    experiment = options["experiment"]
    if family not in DATASET_GROUPS or experiment not in ("A", "B"):
        raise ValueError("pooled_ablation requires family em or deepbacs and experiment A or B")
    train_set = set(train_idx)
    val_set = set(val_idx)
    if len(train_idx) + len(val_idx) != len(pairs) or (
        train_set & val_set or train_set | val_set != set(range(len(pairs)))
    ):
        raise ValueError("Pooled ablation requires a complete, disjoint training and validation split")

    groups = DATASET_GROUPS[family]
    staged_stems = set()
    for image, mask in pairs:
        if image.stem != mask.stem:
            raise ValueError(f"Training image and mask IDs differ: {image} and {mask}")
        if image.stem in staged_stems:
            raise ValueError(f"Duplicate staged training ID: {image.stem}")
        staged_stems.add(image.stem)

    if family == "deepbacs":
        train_dir = Path(cfg["train_img_dir"])
        mapping_path = Path(options.get("mapping_path", train_dir.parent.parent / "mapping.csv"))
        if "mapping_path" in options or mapping_path.is_file():
            samples = _mapped_deepbacs_samples(mapping_path, pairs)
        else:
            samples = [_native_deepbacs_sample(image.stem) for image, _ in pairs]
    else:
        samples = []
        for image, _ in pairs:
            group, _, split_and_id = image.stem.partition("-")
            if group not in groups or not split_and_id.startswith("train-"):
                raise ValueError(f"Unexpected staged {family} training pair: {image}")
            samples.append((group, image.stem))

    train_sources = {samples[index] for index in train_idx}
    validation_sources = {samples[index] for index in val_idx}
    eligible_sources = train_sources - validation_sources
    eligible_by_group = {group: [] for group in groups}
    for group, source in sorted(eligible_sources):
        eligible_by_group[group].append(source)

    smallest = min(map(len, eligible_by_group.values()))
    quota = smallest if experiment == "A" else smallest // 3
    if quota < 1:
        raise ValueError(f"Too few eligible {family} source images for experiment {experiment}: N={smallest}")

    seed = options.get("subset_seed")
    seed = int(cfg["seed"] if seed is None else seed)
    rng = random.Random(seed)
    selected_ids = {}
    for group, source_ids_for_group in eligible_by_group.items():
        rng.shuffle(source_ids_for_group)
        selected_ids[group] = source_ids_for_group[:quota]
    selected_sources = {(group, source) for group, ids in selected_ids.items() for source in ids}
    selected = [index for index in train_idx if samples[index] in selected_sources]

    def count_by_group(group_and_source) -> dict[str, int]:
        counts = Counter(group for group, _ in group_and_source)
        return {group: counts[group] for group in groups}

    batch_size = int(cfg["batch_size"])
    if batch_size < 1:
        raise ValueError("Pooled ablation requires a positive batch size")
    return selected, {
        "family": family,
        "experiment": experiment,
        "subset_seed": seed,
        "split_seed": int(cfg.get("split_seed", 42)),
        "batch_size": batch_size,
        "original_batches_per_epoch": (len(train_idx) + batch_size - 1) // batch_size,
        "original_source_image_counts": count_by_group(set(samples)),
        "original_loader_sample_counts": count_by_group(samples),
        "original_train_source_image_counts": count_by_group(train_sources),
        "original_train_loader_sample_counts": count_by_group(samples[index] for index in train_idx),
        "eligible_source_image_counts": count_by_group(eligible_sources),
        "source_image_counts": count_by_group(selected_sources),
        "loader_sample_counts": count_by_group(samples[index] for index in selected),
        "validation": [pairs[index][0].stem for index in val_idx],
        "selected_source_ids": selected_ids,
        "selected_pairs": [
            {
                "dataset": samples[index][0],
                "source_image_id": samples[index][1],
                "image": str(pairs[index][0]),
                "mask": str(pairs[index][1]),
            }
            for index in selected
        ],
    }
