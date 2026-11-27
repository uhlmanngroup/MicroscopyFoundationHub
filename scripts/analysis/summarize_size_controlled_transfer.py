"""Compare size-controlled and original frozen-head transfer foreground IoU."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from scripts.analysis.plot_cross_dataset_transfer_png import (
    DATASET_NAMES,
    DEEPBACS,
    EM,
    SLATE,
    TRANSFER_ORDER,
    labeled_bar,
    style_axes,
)
from scripts.analysis.plot_triplet_png import ORANGE

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# Foreground-IoU columns from outputs/2026-11-10-results-explorer/transfer_summary.csv.
BASELINE_PATH = Path(__file__).with_name("size_controlled_transfer_baselines.csv")
FAMILY_NAMES = {"em": "Electron microscopy", "deepbacs": "DeepBacs"}
SOURCE_COUNTS = {"em": 13, "deepbacs": 4}
UPDATES_PER_VALIDATION = {"em": 120, "deepbacs": 52}
EXPECTED_PAIRS = {
    (family, source, target)
    for family, pairs in TRANSFER_ORDER.items()
    for source, target in pairs
}


@dataclass(frozen=True)
class Score:
    n: int
    n_images: int
    mean: float
    sd: float

    def formatted(self) -> str:
        if self.n == 1:
            return f"{self.mean:.3f}"
        return f"{self.mean:.3f} ± {self.sd:.3f}"


def load_scores(path: Path) -> dict[tuple[str, str, str], Score]:
    scores = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["modality"], row["source"], row["target"])
            if key in scores:
                raise ValueError(f"Duplicate transfer pair in {path}: {key}")
            score = Score(int(row["n"]), int(row["n_images"]),
                          float(row["foreground_iou_mean"]), float(row["foreground_iou_std"]))
            if score.n < 1 or score.n_images < 1 or not (0 <= score.mean <= 1 and 0 <= score.sd <= 1):
                raise ValueError(f"Invalid sample counts or foreground IoU in {path}: {key}")
            scores[key] = score
    if scores.keys() != EXPECTED_PAIRS:
        raise ValueError(f"Unexpected transfer pairs in {path}: "
                         f"missing {sorted(EXPECTED_PAIRS - scores.keys())}, "
                         f"extra {sorted(scores.keys() - EXPECTED_PAIRS)}")
    return scores


def validate_comparison(original: dict, controlled: dict) -> None:
    for key, score in controlled.items():
        if score.n_images != original[key].n_images:
            raise ValueError(f"Target test image count changed for {'/'.join(key)}: "
                             f"{original[key].n_images} originally, {score.n_images} now")


def write_tables(output: Path, family: str, pairs: list[tuple[str, str, Score, Score | None]]) -> None:
    markdown = [
        f"# {FAMILY_NAMES[family]} size-controlled cross-domain transfer",
        "",
        f"Frozen DINOv3 ViT-L/16 heads with {SOURCE_COUNTS[family]} Experiment A source images per dataset. "
        "Each head is evaluated on the other two original test sets without adaptation.",
        "",
        "| Training source | Evaluation target | Test samples | Original foreground IoU | Size-controlled foreground IoU |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    with (output / f"{family}_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "source", "target", "n_test_samples",
            "original_n", "original_foreground_iou_mean", "original_foreground_iou_sd",
            "size_controlled_n", "size_controlled_foreground_iou_mean", "size_controlled_foreground_iou_sd",
        ])
        for source, target, original, controlled in pairs:
            writer.writerow([
                source, target, original.n_images, original.n, original.mean, original.sd,
                controlled.n if controlled else None,
                controlled.mean if controlled else None,
                controlled.sd if controlled and controlled.n > 1 else None,
            ])
            markdown.append(f"| {DATASET_NAMES[source]} | {DATASET_NAMES[target]} | {original.n_images} | "
                            f"{original.formatted()} | {controlled.formatted() if controlled else 'Pending'} |")
    markdown.extend([
        "",
        "Original scores are five-seed means ± sample standard deviations from the archived cross-domain "
        "transfer summary. The initial size-controlled runs use one seed per source.",
        "",
        f"The size-controlled runs use {UPDATES_PER_VALIDATION[family]} optimizer updates between validation checks, "
        "matching Experiment A. "
        "Early stopping determines the total number of updates.",
    ])
    (output / f"{family}_summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")


def plot_transfer_comparison(output: Path, family: str, pairs: list[tuple[str, str, Score, Score | None]]) -> None:
    positions = (0, 1, 3, 4, 6, 7)
    color = EM if family == "em" else DEEPBACS
    controlled_counts = {controlled.n for _, _, _, controlled in pairs if controlled is not None}
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "DejaVu Sans"]}):
        fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
        fig.subplots_adjust(left=0.105, right=0.975, bottom=0.25, top=0.84)
        for position, (_, _, original, controlled) in zip(positions, pairs, strict=True):
            labeled_bar(ax, position - 0.2, original.mean, original.sd, color, width=0.37)
            if controlled is not None:
                labeled_bar(ax, position + 0.2, controlled.mean, controlled.sd if controlled.n > 1 else None,
                            ORANGE, width=0.37)

        style_axes(ax, (-0.65, 7.65), r"Training source $\rightarrow$ evaluation dataset")
        ax.set_xticks(positions, [f"{DATASET_NAMES[source]}\n$\\rightarrow$ {DATASET_NAMES[target]}"
                                  for source, target, _, _ in pairs])
        for tick in ax.get_xticklabels():
            tick.set_fontsize(10.5)
            if family == "deepbacs":
                tick.set_fontstyle("italic")
        if controlled_counts == {1}:
            controlled_label = "Size-controlled · 1 trained head per source"
        elif controlled_counts:
            controlled_label = "Size-controlled"
        else:
            controlled_label = "Size-controlled (pending)"
        ax.legend(handles=[Patch(facecolor=color, label="Original · 5 trained heads per source"),
                           Patch(facecolor=ORANGE, label=controlled_label)],
                  loc="lower right", bbox_to_anchor=(1, 1.02), frameon=False, ncol=2, fontsize=10.5)
        fig.savefig(output / f"{family}_foreground_iou.png", dpi=300, facecolor="white")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer-summary", type=Path,
                        help="Size-controlled transfer_summary.csv. Omit to preview the archived results.")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    original = load_scores(BASELINE_PATH)
    controlled = load_scores(args.transfer_summary) if args.transfer_summary else {}
    validate_comparison(original, controlled)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for family, directions in TRANSFER_ORDER.items():
        pairs = [(source, target, original[family, source, target], controlled.get((family, source, target)))
                 for source, target in directions]
        write_tables(args.output_dir, family, pairs)
        plot_transfer_comparison(args.output_dir, family, pairs)
    print(f"Saved transfer comparison tables and figures in {args.output_dir}")


if __name__ == "__main__":
    main()
