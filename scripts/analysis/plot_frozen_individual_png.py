"""Make plot-only PNGs for frozen and adapted individual-dataset IoU.

Each model has a frozen plot, a LoRA plot, and a full fine-tuning plot. The
adapted plots add an orange gain segment to the same six frozen bars.
Model names are in the filenames so a slide can supply its own title.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/2026-11-10-results-explorer/workbook_results.json"
OUT = ROOT / "outputs/2026-11-16-frozen-plot-only"

DATASETS = (
    ("Lucchi++", "EM", 0),
    ("VNC", "EM", 1),
    ("Kasthuri++", "EM", 2),
    ("E. coli", "DeepBacs", 3.6),
    ("S. aureus", "DeepBacs", 4.6),
    ("B. subtilis", "DeepBacs", 5.6),
)
MODELS = (("DINOv2", "ViT-L/14"), ("DINOv3", "ViT-L/16"), ("OpenCLIP", "ViT-L/14"))
ADAPTATIONS = ("Frozen", "LoRA", "Full FT")

# Palette from the supplied design reference.
INK = "#111218"
ORANGE = "#EF8354"
GAIN_TEXT = "#B6532B"
EM_PURPLE = "#4F5D75"
DEEPBACS_PURPLE = "#7888A5"
SLATE = "#4F5D75"


def get_values() -> dict[tuple[str, str, str], tuple[float, float]]:
    records = json.loads(SOURCE.read_text(encoding="utf-8"))["records"]
    values = {}
    for record in records:
        if not (
            record["sheet"] == "Individual"
            and record["trainingSetting"] == "individual"
            and record["adaptation"] in ADAPTATIONS
            and record["source"]["provenance"] == "Notion export"
            and not record["isAggregate"]
            and (record["family"], record["variant"]) in MODELS
            and (record["target"], record["benchmark"])
            in {(name, benchmark) for name, benchmark, _ in DATASETS}
        ):
            continue
        key = (record["family"], record["target"], record["adaptation"])
        if key in values:
            raise ValueError(f"Duplicate result: {key}")
        if record["trainingComposition"] != [record["target"]]:
            raise ValueError(f"Unexpected training composition in {record['id']}")
        mean, sd = float(record["mean"]), float(record["sd"])
        if not 0 <= mean - sd <= mean + sd <= 1:
            raise ValueError(f"Invalid mean ± SD in {record['id']}")
        values[key] = (mean, sd)
    expected = {(model, dataset, adaptation) for model, _ in MODELS
                for dataset, _, _ in DATASETS for adaptation in ADAPTATIONS}
    if set(values) != expected:
        raise ValueError(f"Missing results: {expected - set(values)}")
    return values


def plot_model(model: str, adaptation: str,
               values: dict[tuple[str, str, str], tuple[float, float]]) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.18, top=0.86)

    for dataset, benchmark, x in DATASETS:
        frozen_mean, frozen_sd = values[(model, dataset, "Frozen")]
        mean, sd = values[(model, dataset, adaptation)]
        ax.bar(x, frozen_mean, width=0.7,
               color=EM_PURPLE if benchmark == "EM" else DEEPBACS_PURPLE,
               edgecolor="none", zorder=2)
        if adaptation != "Frozen":
            gain = mean - frozen_mean
            if gain <= 0:
                raise ValueError(f"Expected positive gain for {model}, {dataset}, {adaptation}")
            ax.bar(x, gain, width=0.7, bottom=frozen_mean, color=ORANGE,
                   edgecolor="none", zorder=2)
        ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=1.35,
                    capsize=4, capthick=1.35, zorder=3)
        if adaptation == "Frozen":
            ax.text(x, mean + frozen_sd + 0.019, f"{mean:.3f}", ha="center",
                    va="bottom", fontsize=12, color=INK)
        else:
            ax.text(x, mean + sd + 0.011, f"+{gain * 100:.1f} pp", ha="center",
                    va="bottom", fontsize=10.5, fontweight="bold", color=GAIN_TEXT)
            ax.text(x, mean + sd + 0.054, f"{mean:.3f}", ha="center",
                    va="bottom", fontsize=12, color=INK)

    ax.set_xlim(-0.65, 6.25)
    ax.set_ylim(0, 1)
    ax.set_xticks([x for _, _, x in DATASETS], [name for name, _, _ in DATASETS])
    for index, label in enumerate(ax.get_xticklabels()):
        label.set_fontsize(12)
        if index >= 3:
            label.set_fontstyle("italic")
    ax.set_yticks([i / 5 for i in range(6)], [f"{i / 5:.1f}" for i in range(6)])
    ax.set_xlabel("Individual dataset", fontsize=13, labelpad=12, color=SLATE)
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
    handles = [Patch(facecolor=EM_PURPLE, label="EM (Frozen)"),
               Patch(facecolor=DEEPBACS_PURPLE, label="DeepBacs (Frozen)")]
    if adaptation != "Frozen":
        handles.append(Patch(facecolor=ORANGE, label=f"+{adaptation}"))
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.01),
              frameon=False, ncol=len(handles), fontsize=11)

    OUT.mkdir(parents=True, exist_ok=True)
    name = adaptation.lower().replace(" ", "_")
    fig.savefig(OUT / f"{model.lower()}_large_{name}_individual_iouf.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "Helvetica Neue", "savefig.facecolor": "white"})
    data = get_values()
    for family, _ in MODELS:
        for adaptation in ADAPTATIONS:
            plot_model(family, adaptation, data)
    print(f"Saved nine plot-only PNGs in {OUT}")
