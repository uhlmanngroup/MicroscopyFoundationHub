"""Export plot-only PNGs for the six triplet-trained evaluation datasets.

Each Large model gets Frozen, LoRA, and Full FT figures. The adapted figures
use that model's triplet Frozen score as their baseline. Orange caps show gains;
an orange line and downward marker show decreases from the baseline. A fourth
figure compares triplet Frozen against individual-dataset Frozen for each model.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/2026-11-10-results-explorer/workbook_results.json"
OUT = ROOT / "outputs/2026-11-16-triplet-plot-only"

DATASETS = (
    ("Lucchi++", "EM", 0),
    ("VNC", "EM", 1),
    ("Kasthuri++", "EM", 2),
    ("E. coli", "DeepBacs", 3.6),
    ("S. aureus", "DeepBacs", 4.6),
    ("B. subtilis", "DeepBacs", 5.6),
)
MODEL_VARIANTS = {
    "DINOv2": "ViT-L/14",
    "DINOv3": "ViT-L/16",
    "OpenCLIP": "ViT-L/14",
}
ADAPTATIONS = ("Frozen", "LoRA", "Full FT")
COMPOSITIONS = {
    "EM": {"VNC", "Kasthuri++", "Lucchi++"},
    "DeepBacs": {"S. aureus", "E. coli", "B. subtilis"},
}

# Supplied slide palette: two dataset colors and the adaptation orange.
INK = "#111218"
ORANGE = "#EF8354"
CHANGE_TEXT = "#B6532B"
EM_PURPLE = "#4F5D75"
DEEPBACS_PURPLE = "#7888A5"
SLATE = "#4F5D75"
INDIVIDUAL_EM_PALE = "#7888A555"
INDIVIDUAL_DEEPBACS_PALE = "#7888A53A"


def get_values() -> dict[tuple[str, str, str], tuple[float, float]]:
    records = json.loads(SOURCE.read_text(encoding="utf-8"))["records"]
    targets = {(dataset, benchmark) for dataset, benchmark, _ in DATASETS}
    values = {}
    for record in records:
        if not (
            record["sheet"] == "Triplet"
            and record["trainingSetting"] == "triplet"
            and record["targetKind"] == "dataset"
            and not record["isAggregate"]
            and record["source"]["provenance"] == "Notion export"
            and record["adaptation"] in ADAPTATIONS
            and record["family"] in MODEL_VARIANTS
            and record["variant"] == MODEL_VARIANTS.get(record["family"])
            and (record["target"], record["benchmark"]) in targets
        ):
            continue

        if set(record["trainingComposition"]) != COMPOSITIONS[record["benchmark"]]:
            raise ValueError(f"Unexpected triplet composition in {record['id']}")
        key = (record["family"], record["target"], record["adaptation"])
        if key in values:
            raise ValueError(f"Duplicate triplet result: {key}")
        mean, sd = float(record["mean"]), float(record["sd"])
        if not 0 <= mean - sd <= mean + sd <= 1:
            raise ValueError(f"Invalid mean ± SD in {record['id']}")
        values[key] = (mean, sd)

    expected = {
        (model, dataset, adaptation)
        for model in MODEL_VARIANTS
        for dataset, _, _ in DATASETS
        for adaptation in ADAPTATIONS
    }
    if set(values) != expected:
        raise ValueError(f"Missing triplet results: {expected - set(values)}")
    return values


def get_individual_frozen_values() -> dict[tuple[str, str], tuple[float, float]]:
    records = json.loads(SOURCE.read_text(encoding="utf-8"))["records"]
    targets = {(dataset, benchmark) for dataset, benchmark, _ in DATASETS}
    values = {}
    for record in records:
        if not (
            record["sheet"] == "Individual"
            and record["trainingSetting"] == "individual"
            and record["adaptation"] == "Frozen"
            and record["targetKind"] == "dataset"
            and not record["isAggregate"]
            and record["source"]["provenance"] == "Notion export"
            and record["family"] in MODEL_VARIANTS
            and record["variant"] == MODEL_VARIANTS.get(record["family"])
            and (record["target"], record["benchmark"]) in targets
        ):
            continue
        if record["trainingComposition"] != [record["target"]]:
            raise ValueError(f"Unexpected individual composition in {record['id']}")
        key = (record["family"], record["target"])
        if key in values:
            raise ValueError(f"Duplicate individual Frozen result: {key}")
        mean, sd = float(record["mean"]), float(record["sd"])
        if not 0 <= mean - sd <= mean + sd <= 1:
            raise ValueError(f"Invalid mean ± SD in {record['id']}")
        values[key] = (mean, sd)

    expected = {(model, dataset) for model in MODEL_VARIANTS
                for dataset, _, _ in DATASETS}
    if set(values) != expected:
        raise ValueError(f"Missing individual Frozen results: {expected - set(values)}")
    return values


def plot_model(
    model: str,
    adaptation: str,
    values: dict[tuple[str, str, str], tuple[float, float]],
) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    # Leave room for labels above the 0–1 axis when an SD whisker reaches 1.
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.18, top=0.80)

    for dataset, benchmark, x in DATASETS:
        frozen_mean, _ = values[(model, dataset, "Frozen")]
        mean, sd = values[(model, dataset, adaptation)]
        baseline_color = EM_PURPLE if benchmark == "EM" else DEEPBACS_PURPLE
        ax.bar(x, frozen_mean, width=0.7, color=baseline_color,
               edgecolor="none", zorder=2)

        change = mean - frozen_mean
        if adaptation != "Frozen":
            if change > 0:
                ax.bar(x, change, width=0.7, bottom=frozen_mean,
                       color=ORANGE, edgecolor="none", zorder=2)
            elif change < 0:
                # The purple top stays at Frozen. The orange rule and downward
                # marker locate the lower adapted mean without implying a gain.
                ax.plot([x - 0.35, x + 0.35], [mean, mean], color=ORANGE,
                        linewidth=3.1, solid_capstyle="butt", zorder=4)
                ax.plot([x + 0.43, x + 0.43], [frozen_mean, mean],
                        color=ORANGE, linewidth=2.0, zorder=4)
                ax.scatter([x + 0.43], [mean], marker="v", s=43,
                           color=ORANGE, edgecolor="none", zorder=5)

        errorbar = ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK,
                               elinewidth=1.35, capsize=4, capthick=1.35,
                               zorder=5)
        if change < 0:
            # A white edge keeps the same black SD encoding visible on the
            # purple bar; orange remains reserved for the signed change.
            for artist in (*errorbar[1], *errorbar[2]):
                artist.set_path_effects([
                    path_effects.withStroke(linewidth=3.2, foreground="white")
                ])

        upper = mean + sd
        if adaptation == "Frozen":
            ax.text(x, upper + 0.019, f"{mean:.3f}", ha="center", va="bottom",
                    fontsize=12, color=INK)
        else:
            # Large DeepBacs SDs need labels above the plot, while the axis
            # remains fixed to 0–1 for direct comparison with prior figures.
            change_y = max(upper + 0.011, 1.01) if upper > 0.90 else upper + 0.011
            mean_y = change_y + 0.043
            ax.text(x, change_y, f"{change * 100:+.1f} pp", ha="center",
                    va="bottom", fontsize=10.5, fontweight="bold",
                    color=CHANGE_TEXT, clip_on=False)
            ax.text(x, mean_y, f"{mean:.3f}", ha="center", va="bottom",
                    fontsize=12, color=INK, clip_on=False)

    ax.set_xlim(-0.65, 6.25)
    ax.set_ylim(0, 1)
    ax.set_xticks([x for _, _, x in DATASETS],
                  [name for name, _, _ in DATASETS])
    for index, label in enumerate(ax.get_xticklabels()):
        label.set_fontsize(12)
        if index >= 3:
            label.set_fontstyle("italic")
    ax.set_yticks([i / 5 for i in range(6)],
                  [f"{i / 5:.1f}" for i in range(6)])
    ax.set_xlabel("Triplet evaluation dataset", fontsize=13,
                  labelpad=12, color=SLATE)
    ax.set_ylabel("Foreground IoU", fontsize=14, labelpad=10, color=SLATE)
    ax.tick_params(axis="x", length=0, pad=9, colors=INK)
    ax.tick_params(axis="y", length=0, pad=6, colors=SLATE, labelsize=11)
    ax.yaxis.grid(True, color=SLATE, alpha=0.23, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SLATE)
        ax.spines[side].set_linewidth(0.8)

    handles = [
        Patch(facecolor=EM_PURPLE, label="EM (Frozen)"),
        Patch(facecolor=DEEPBACS_PURPLE, label="DeepBacs (Frozen)"),
    ]
    if adaptation != "Frozen":
        handles.append(Patch(facecolor=ORANGE, label=f"{adaptation} change"))
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.16),
              frameon=False, ncol=len(handles), fontsize=11)

    OUT.mkdir(parents=True, exist_ok=True)
    name = adaptation.lower().replace(" ", "_")
    path = OUT / f"{model.lower()}_large_{name}_triplet_iouf.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_individual_vs_triplet_frozen(
    model: str,
    triplet_values: dict[tuple[str, str, str], tuple[float, float]],
    individual_values: dict[tuple[str, str], tuple[float, float]],
) -> Path:
    """Use pale individual bars and solid triplet-only segments or loss marks."""
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.18, top=0.80)

    for dataset, benchmark, x in DATASETS:
        individual_mean, _ = individual_values[(model, dataset)]
        triplet_mean, triplet_sd = triplet_values[(model, dataset, "Frozen")]
        baseline_color = (INDIVIDUAL_EM_PALE if benchmark == "EM"
                          else INDIVIDUAL_DEEPBACS_PALE)
        triplet_color = EM_PURPLE if benchmark == "EM" else DEEPBACS_PURPLE
        ax.bar(x, individual_mean, width=0.7, color=baseline_color,
               edgecolor="none", zorder=2)

        change = triplet_mean - individual_mean
        if change > 0:
            ax.bar(x, change, width=0.7, bottom=individual_mean,
                   color=triplet_color, edgecolor="none", zorder=2)
        elif change < 0:
            ax.plot([x - 0.35, x + 0.35], [triplet_mean, triplet_mean],
                    color=triplet_color, linewidth=3.1,
                    solid_capstyle="butt", zorder=4)
            ax.plot([x + 0.43, x + 0.43], [individual_mean, triplet_mean],
                    color=triplet_color, linewidth=2.0, zorder=4)
            ax.scatter([x + 0.43], [triplet_mean], marker="v", s=43,
                       color=triplet_color, edgecolor="none", zorder=5)

        ax.errorbar(x, triplet_mean, yerr=triplet_sd, fmt="none",
                    ecolor=INK, elinewidth=1.35, capsize=4,
                    capthick=1.35, zorder=5)
        ax.text(x, triplet_mean + triplet_sd + 0.011,
                f"{change * 100:+.1f} pp", ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", color=SLATE)
        ax.text(x, triplet_mean + triplet_sd + 0.054,
                f"{triplet_mean:.3f}", ha="center", va="bottom",
                fontsize=12, color=INK)

    ax.set_xlim(-0.65, 6.25)
    ax.set_ylim(0, 1)
    ax.set_xticks([x for _, _, x in DATASETS],
                  [name for name, _, _ in DATASETS])
    for index, label in enumerate(ax.get_xticklabels()):
        label.set_fontsize(12)
        if index >= 3:
            label.set_fontstyle("italic")
    ax.set_yticks([i / 5 for i in range(6)],
                  [f"{i / 5:.1f}" for i in range(6)])
    ax.set_xlabel("Evaluation dataset", fontsize=13, labelpad=12, color=SLATE)
    ax.set_ylabel("Foreground IoU", fontsize=14, labelpad=10, color=SLATE)
    ax.tick_params(axis="x", length=0, pad=9, colors=INK)
    ax.tick_params(axis="y", length=0, pad=6, colors=SLATE, labelsize=11)
    ax.yaxis.grid(True, color=SLATE, alpha=0.23, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SLATE)
        ax.spines[side].set_linewidth(0.8)

    handles = [
        Patch(facecolor=INDIVIDUAL_EM_PALE, label="Individual Frozen · EM"),
        Patch(facecolor=EM_PURPLE, label="Triplet Frozen · EM"),
        Patch(facecolor=INDIVIDUAL_DEEPBACS_PALE,
              label="Individual Frozen · DeepBacs"),
        Patch(facecolor=DEEPBACS_PURPLE, label="Triplet Frozen · DeepBacs"),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.16),
              frameon=False, ncol=2, fontsize=10.5, columnspacing=1.5)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{model.lower()}_large_individual_vs_triplet_frozen_iouf.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "Helvetica Neue",
                         "savefig.facecolor": "white"})
    data = get_values()
    individual_data = get_individual_frozen_values()
    paths = [plot_model(model, adaptation, data)
             for model in MODEL_VARIANTS for adaptation in ADAPTATIONS]
    paths += [plot_individual_vs_triplet_frozen(model, data, individual_data)
              for model in MODEL_VARIANTS]
    print(f"Saved {len(paths)} triplet plot-only PNGs in {OUT}")
