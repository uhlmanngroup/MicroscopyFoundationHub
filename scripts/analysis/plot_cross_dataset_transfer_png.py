"""Make plot-only PNGs for cross-dataset transfer and DINOSim context.

Local transfer data: outputs/2026-11-10-results-explorer/transfer_summary.csv.
Published comparison: González-Marfil et al., Microscopy Research and
Technique (2026), DOI 10.1002/jemt.70194, Tables 2 and 3.

Table 3 has matching VNC/Lucchi++ transfer directions. Table 2 uses prompts
from the same dataset, so its shared-dataset plots are explicitly contextual.
All figures report foreground IoU on a fixed 0–1 axis and have no title.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/2026-11-10-results-explorer/transfer_summary.csv"
OUT = ROOT / "outputs/2026-11-17-cross-dataset-transfer"

INK = "#111218"
EM = "#4F5D75"
DEEPBACS = "#7888A5"
PALE = "#7888A555"
SLATE = "#4F5D75"

DATASET_NAMES = {
    "droso": "VNC",
    "kasthuri": "Kasthuri++",
    "lucchi": "Lucchi++",
    "coli": "E. coli",
    "aureus": "S. aureus",
    "subtilis": "B. subtilis",
}
TRANSFER_ORDER = {
    "em": (
        ("kasthuri", "droso"), ("lucchi", "droso"),
        ("droso", "kasthuri"), ("lucchi", "kasthuri"),
        ("droso", "lucchi"), ("kasthuri", "lucchi"),
    ),
    "deepbacs": (
        ("aureus", "coli"), ("subtilis", "coli"),
        ("coli", "aureus"), ("subtilis", "aureus"),
        ("coli", "subtilis"), ("aureus", "subtilis"),
    ),
}

# Paper Table 2: in-domain, source-dataset point prompting (100 runs).
# Match only local VNC, Lucchi++, S. aureus fluorescence, E. coli brightfield.
DINOSIM_TABLE2 = {
    "droso": {"1P": (0.448, 0.166), "3P": (0.614, 0.050)},
    "lucchi": {"1P": (0.421, 0.119), "3P": (0.486, 0.062)},
    "aureus": {"1P": (0.392, 0.077), "3P": (0.356, 0.056)},
    "coli": {"1P": (0.539, 0.089), "3P": (0.516, 0.060)},
}

# Paper Table 3: prompts from the first dataset, inference on the second.
DINOSIM_TABLE3 = {
    ("droso", "lucchi"): (0.455, 0.056),
    ("lucchi", "droso"): (0.563, 0.049),
}


def load_transfer() -> dict[tuple[str, str, str], tuple[float, float]]:
    values = {}
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["modality"], row["source"], row["target"])
            if key in values:
                raise ValueError(f"Duplicate transfer: {key}")
            if row["source"] == row["target"] or int(row["n"]) != 5:
                raise ValueError(f"Unexpected transfer protocol: {key}")
            mean = float(row["foreground_iou_mean"])
            sd = float(row["foreground_iou_std"])
            if not 0 <= mean - sd <= mean + sd <= 1:
                raise ValueError(f"Invalid foreground IoU ± SD: {key}")
            values[key] = (mean, sd)

    expected = {(benchmark, source, target)
                for benchmark, pairs in TRANSFER_ORDER.items()
                for source, target in pairs}
    if set(values) != expected:
        raise ValueError(f"Transfer rows differ: missing={expected - set(values)}, "
                         f"extra={set(values) - expected}")
    return values


def style_axes(ax: plt.Axes, xlim: tuple[float, float], xlabel: str) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 1)
    ax.set_yticks([i / 5 for i in range(6)],
                  [f"{i / 5:.1f}" for i in range(6)])
    ax.set_ylabel("Foreground IoU", fontsize=14, labelpad=10, color=SLATE)
    ax.set_xlabel(xlabel, fontsize=13, labelpad=12, color=SLATE)
    ax.tick_params(axis="x", length=0, pad=9, colors=INK)
    ax.tick_params(axis="y", length=0, pad=6, colors=SLATE, labelsize=11)
    ax.yaxis.grid(True, color=SLATE, alpha=0.23, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SLATE)
        ax.spines[side].set_linewidth(0.8)


def labeled_bar(ax: plt.Axes, x: float, mean: float, sd: float | None,
                color: str, width: float = 0.7,
                label_offset: float = 0.018) -> None:
    ax.bar(x, mean, width=width, color=color, edgecolor="none", zorder=2)
    if sd is not None:
        ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK,
                    elinewidth=1.35, capsize=4, capthick=1.35, zorder=3)
    ax.text(x, mean + (sd or 0) + label_offset, f"{mean:.3f}", ha="center",
            va="bottom", fontsize=11.5, color=INK)


def save(fig: plt.Figure, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def plot_transfer(benchmark: str, values: dict) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.25, top=0.84)
    color = EM if benchmark == "em" else DEEPBACS
    positions = (0, 1, 3, 4, 6, 7)
    pairs = TRANSFER_ORDER[benchmark]
    for x, (source, target) in zip(positions, pairs, strict=True):
        mean, sd = values[(benchmark, source, target)]
        labeled_bar(ax, x, mean, sd, color)

    style_axes(ax, (-0.65, 7.65),
               r"Training source $\rightarrow$ evaluation dataset")
    ax.set_xticks(positions,
                  [f"{DATASET_NAMES[s]}\n$\\rightarrow$ {DATASET_NAMES[t]}"
                              for s, t in pairs])
    for tick in ax.get_xticklabels():
        tick.set_fontsize(10.5)
        if benchmark == "deepbacs":
            tick.set_fontstyle("italic")
    ax.legend(handles=[Patch(facecolor=color,
                             label="Frozen DINOv3-L · 5 trained heads")],
              loc="lower right", bbox_to_anchor=(1, 1.02),
              frameon=False, fontsize=11)
    return save(fig, f"cross_dataset_transfer_{benchmark}_iouf.png")


def plot_dinosim_table3(values: dict) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.22, top=0.84)
    pairs = (("droso", "lucchi"), ("lucchi", "droso"))
    centers = (0.42, 2.82)
    for center, (source, target) in zip(centers, pairs, strict=True):
        our_mean, our_sd = values[("em", source, target)]
        paper_mean, paper_sd = DINOSIM_TABLE3[(source, target)]
        labeled_bar(ax, center - 0.38, our_mean, our_sd, EM, width=0.65)
        labeled_bar(ax, center + 0.38, paper_mean, paper_sd,
                    INK, width=0.65)

    style_axes(ax, (-0.65, 3.87),
               r"Training/reference dataset $\rightarrow$ evaluation dataset")
    ax.set_xticks(centers,
                  [f"{DATASET_NAMES[s]} $\\rightarrow$ {DATASET_NAMES[t]}"
                            for s, t in pairs])
    for tick in ax.get_xticklabels():
        tick.set_fontsize(12)
    ax.legend(handles=[
        Patch(facecolor=EM, label="Our DINOv3-L · 5 trained heads"),
        Patch(facecolor=INK,
              label="DINOSim 3P · DINOv2-g · 100 runs"),
    ], loc="lower right", bbox_to_anchor=(1, 1.02),
       frameon=False, ncol=2, fontsize=10.5)
    fig.text(0.105, 0.025,
             "Cross-study · Our heads use source masks; DINOSim uses source prompts · VNC test splits differ · "
             "DINOSim: González-Marfil et al. (2026), Table 3",
             fontsize=9, color=SLATE)
    return save(fig, "dinosim_table3_cross_transfer_em_iouf.png")


def plot_dinosim_table2_context(benchmark: str, values: dict) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.30, top=0.82)
    if benchmark == "em":
        groups = (
            ("droso", ("kasthuri", "lucchi")),
            ("lucchi", ("droso", "kasthuri")),
        )
        our_color = EM
        note = "Table 2: same-dataset prompts; our heads use masks from another source. VNC test splits differ."
    else:
        groups = (
            ("coli", ("aureus", "subtilis")),
            ("aureus", ("coli", "subtilis")),
        )
        our_color = DEEPBACS
        note = "Table 2: same-dataset prompts; our heads use source masks. 2D IoU aggregation/preprocessing differ."

    positions = ((0, 0.85, 1.7, 2.55), (4.15, 5, 5.85, 6.7))
    ticks, labels = [], []
    for (target, sources), xs in zip(groups, positions, strict=True):
        for source, x in zip(sources, xs[:2], strict=True):
            mean, sd = values[(benchmark, source, target)]
            labeled_bar(ax, x, mean, sd, our_color, width=0.60)
            ticks.append(x)
            labels.append(f"{DATASET_NAMES[source]}\nsource")
        for prompt, x, color in (("1P", xs[2], PALE),
                                  ("3P", xs[3], INK)):
            mean, sd = DINOSIM_TABLE2[target][prompt]
            labeled_bar(ax, x, mean, sd, color, width=0.60)
            ticks.append(x)
            labels.append("1 prompt" if prompt == "1P" else "3 prompts")
        ax.text(sum(xs) / 4, -0.17, f"Test: {DATASET_NAMES[target]}",
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=12.5, fontweight="bold", color=SLATE)

    style_axes(ax, (-0.55, 7.25), "Source dataset or prompt condition")
    ax.xaxis.labelpad = 56
    ax.set_xticks(ticks, labels)
    for tick in ax.get_xticklabels():
        tick.set_fontsize(10.2)
    ax.legend(handles=[
        Patch(facecolor=our_color, label="Our cross-source head"),
        Patch(facecolor=PALE, label="DINOSim · 1 prompt"),
        Patch(facecolor=INK, label="DINOSim · 3 prompts"),
    ], loc="lower right", bbox_to_anchor=(1, 1.02),
       frameon=False, ncol=3, fontsize=10.5)
    fig.text(0.105, 0.025,
             note + " DINOSim: González-Marfil et al. (2026), Table 2.",
             fontsize=8.7, color=SLATE)
    return save(fig, f"dinosim_table2_shared_targets_{benchmark}_iouf.png")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "Helvetica Neue",
                         "savefig.facecolor": "white"})
    transfer = load_transfer()
    paths = [plot_transfer(benchmark, transfer)
             for benchmark in ("em", "deepbacs")]
    paths.append(plot_dinosim_table3(transfer))
    paths += [plot_dinosim_table2_context(benchmark, transfer)
              for benchmark in ("em", "deepbacs")]
    print(f"Saved {len(paths)} plot-only PNGs in {OUT}")
