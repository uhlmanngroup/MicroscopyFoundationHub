#!/usr/bin/env python3
"""Count benchmark splits and record proposed pooled subsets without training."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from dino_peft.config import repo_root
from dino_peft.datasets.paired_dirs_seg import PairedDirsSegDataset
from dino_peft.datasets.pooled_ablation import select_training_subset, split_indices
from dino_peft.utils.sample_groups import infer_sample_grouping
from scripts.benchmark import build_plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rep", type=int, action="append")
    parser.add_argument("--cell", action="append")
    args = parser.parse_args()
    args.cfg = None
    args.suite = repo_root() / "configs/benchmarks/pooled_ablation.yaml"
    args.rep = args.rep or [1]
    args.run_tag = None
    args.overrides = []

    manifests = []
    for run in build_plan(args):
        cfg = run["config"]
        params = cfg["dataset"]["params"]
        train = PairedDirsSegDataset(cfg["train_img_dir"], cfg["train_mask_dir"], **params)
        test = PairedDirsSegDataset(cfg["test_img_dir"], cfg["test_mask_dir"], **params)
        if {image.resolve() for image, _ in train.pairs} & {image.resolve() for image, _ in test.pairs}:
            raise ValueError(f"Resolved train and test image paths overlap for {run['cell']}")
        train_idx, val_idx = split_indices(len(train), cfg["val_ratio"], cfg["split_seed"])
        _, manifest = select_training_subset(cfg, train.pairs, train_idx, val_idx)
        grouping = infer_sample_grouping([image.stem for image, _ in test.pairs], expected_groups=3)
        if len(grouping.unique_labels) != 3:
            raise ValueError(f"Expected three original test groups for {run['cell']}")
        manifests.append((cfg["experiment_id"], manifest, Counter(grouping.labels)))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    for experiment_id, manifest, test_counts in manifests:
        dest = args.output_dir / experiment_id
        dest.mkdir()
        (dest / "training_subset.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(experiment_id)
        for key in (
            "original_source_image_counts", "original_loader_sample_counts",
            "eligible_source_image_counts", "source_image_counts", "loader_sample_counts",
            "original_batches_per_epoch",
        ):
            print(f"  {key} = {manifest[key]}")
        print(f"  test_loader_sample_counts = {dict(test_counts)}")


if __name__ == "__main__":
    main()
