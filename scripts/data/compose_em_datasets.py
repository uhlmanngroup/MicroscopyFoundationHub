#!/usr/bin/env python3
"""Stage Lucchi++ and VNC image/mask pairs and record source paths."""

import argparse
import csv
import random
import shutil
from pathlib import Path

VNC_SHUFFLE_SEED = 42
VNC_TRAIN_COUNT = 17
VNC_TEST_COUNT = 3
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def list_images_recursive(folder: Path):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing input directory: {folder}")
    return sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMG_EXTS)


def pair_by_stem_strict(images, masks, label):
    masks_by_stem = {mask.stem: mask for mask in masks}
    image_stems = {image.stem for image in images}
    if len(image_stems) != len(images) or len(masks_by_stem) != len(masks):
        raise ValueError(f"{label}: duplicate image or mask stems")
    if image_stems != masks_by_stem.keys():
        raise ValueError(f"{label}: image and mask stems differ")
    return [(image, masks_by_stem[image.stem]) for image in images]


def pair_lucchi(imgs, masks):
    """Match Lucchi's maskNNNN images to N masks by numeric slice ID."""
    def slice_id(path, prefix):
        stem = path.stem.removeprefix(prefix)
        if not stem.isdigit():
            raise ValueError(f"Unexpected Lucchi filename: {path.name}")
        return int(stem)

    mask_by_id = {}
    for mask in masks:
        key = slice_id(mask, "")
        if key in mask_by_id:
            raise ValueError(f"Duplicate Lucchi mask ID {key}: {mask_by_id[key]} and {mask}")
        mask_by_id[key] = mask

    pairs = []
    seen_images = set()
    for image in imgs:
        key = slice_id(image, "mask")
        if key in seen_images:
            raise ValueError(f"Duplicate Lucchi image ID {key}: {image}")
        seen_images.add(key)
        if key not in mask_by_id:
            raise ValueError(f"Missing Lucchi mask for {image.name} (ID {key})")
        pairs.append((image, mask_by_id[key]))

    extra_masks = set(mask_by_id) - seen_images
    if extra_masks:
        raise ValueError(f"Lucchi masks without images: {sorted(extra_masks)[:10]}")
    return pairs


def stage(src: Path, dst: Path, mode: str = "symlink"):
    if dst.exists() or dst.is_symlink():
        if mode == "symlink" and dst.resolve() != src.resolve():
            raise RuntimeError(f"Existing staged file points to the wrong source: {dst}. Expected {src.resolve()}.")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def stage_pairs(pairs, out_root: Path, tag: str, split: str, mode: str):
    for index, (image, mask) in enumerate(pairs):
        stem = f"{tag}-{split}-{index:06d}"
        new_image = Path(split) / "images" / f"{stem}{image.suffix.lower()}"
        new_mask = Path(split) / "masks" / f"{stem}{mask.suffix.lower()}"
        stage(image, out_root / new_image, mode)
        stage(mask, out_root / new_mask, mode)
        yield [tag, split, stem, str(new_image), str(new_mask), str(image.resolve()), str(mask.resolve())]


def vnc_splits(args):
    if args.droso_stack1_root:
        root = args.droso_stack1_root
        pairs = pair_by_stem_strict(
            list_images_recursive(root / "raw"),
            list_images_recursive(root / "mitochondria"),
            "VNC stack1",
        )
        random.Random(VNC_SHUFFLE_SEED).shuffle(pairs)
        train, test = pairs[:VNC_TRAIN_COUNT], pairs[VNC_TRAIN_COUNT:]
    else:
        train = pair_by_stem_strict(
            list_images_recursive(args.droso_train_images), list_images_recursive(args.droso_train_masks), "VNC train"
        )
        test = pair_by_stem_strict(
            list_images_recursive(args.droso_test_images), list_images_recursive(args.droso_test_masks), "VNC test"
        )
        overlap = {image.stem for image, _ in train} & {image.stem for image, _ in test}
        if overlap:
            raise ValueError(f"VNC train/test slice overlap: {sorted(overlap)}")
    if (len(train), len(test)) != (VNC_TRAIN_COUNT, VNC_TEST_COUNT):
        raise ValueError(f"Expected VNC 17 train / 3 test, got {len(train)} / {len(test)}")
    return train, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lucchi-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--stage-mode", choices=("symlink", "copy"), default="symlink")
    parser.add_argument("--droso-stack1-root", type=Path, help="Use the original shuffled VNC split (seed 42)")
    parser.add_argument("--droso-train-images", type=Path)
    parser.add_argument("--droso-train-masks", type=Path)
    parser.add_argument("--droso-test-images", type=Path)
    parser.add_argument("--droso-test-masks", type=Path)
    args = parser.parse_args()

    split_dirs = (args.droso_train_images, args.droso_train_masks, args.droso_test_images, args.droso_test_masks)
    if args.droso_stack1_root and any(split_dirs):
        parser.error("--droso-stack1-root cannot be combined with the VNC split directories")
    if not args.droso_stack1_root and not all(split_dirs):
        parser.error("Provide --droso-stack1-root or all four --droso-{train,test}-{images,masks} directories")
    if args.out_root.exists() and any(args.out_root.iterdir()):
        parser.error(f"Output directory is not empty: {args.out_root}. Use a fresh --out-root.")

    vnc_train, vnc_test = vnc_splits(args)
    lucchi = args.lucchi_root
    lucchi_train = pair_lucchi(list_images_recursive(lucchi / "Train_In"), list_images_recursive(lucchi / "Train_Out"))
    lucchi_test = pair_lucchi(list_images_recursive(lucchi / "Test_In"), list_images_recursive(lucchi / "Test_Out"))
    if (len(lucchi_train), len(lucchi_test)) != (165, 165):
        raise ValueError(f"Expected Lucchi++ 165 train / 165 test, got {len(lucchi_train)} / {len(lucchi_test)}")

    args.out_root.mkdir(parents=True, exist_ok=True)
    mapping = args.out_root / "mapping.csv"
    with mapping.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "dataset", "split", "new_stem", "new_image_rel", "new_mask_rel", "src_image_abs", "src_mask_abs",
        ])
        for tag, train, test in (("droso", vnc_train, vnc_test), ("lucchi", lucchi_train, lucchi_test)):
            for split, pairs in (("train", train), ("test", test)):
                writer.writerows(stage_pairs(pairs, args.out_root, tag, split, args.stage_mode))
                print(f"{tag} {split}: {len(pairs)} pairs")
    print(f"Mapping CSV: {mapping}")


if __name__ == "__main__":
    main()
