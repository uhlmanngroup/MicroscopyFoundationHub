"""Render pooled training ablation comparisons from subset manifests and run metrics."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import statistics
from pathlib import Path

from scripts.analysis.plot_triplet_png import DEEPBACS_PURPLE, EM_PURPLE, INK, ORANGE, SLATE
from matplotlib import pyplot as plt
from matplotlib.patches import Patch


DATASETS = {
    "em": {"lucchi": "Lucchi++", "droso": "VNC", "kasthuri": "Kasthuri++"},
    "deepbacs": {"coli": "E. coli", "aureus": "S. aureus", "subtilis": "B. subtilis"},
}
EVAL_ALIASES = {"pos": "coli", "jenilered": "aureus", "test": "subtilis"}
FAMILY_LABELS = {"em": "Electron microscopy", "deepbacs": "DeepBacs light microscopy"}
BASELINE_PATH = Path(__file__).with_name("pooled_ablation_baselines.csv")
# Recipe counts after the individual validation splits. E. coli uses 68 tiles
# from 19 images and B. subtilis uses 29 tiles from 8 images.
INDIVIDUAL_COUNTS = {
    "em": ((149, 15, 77), (149, 15, 77)),
    "deepbacs": ((19, 6, 8), (68, 6, 29)),
}
EXPERIMENTS = {"A": "A · Balanced triplet", "B": "B · Size-controlled triplet"}


@dataclass
class Run:
    manifest: dict
    scores: tuple[float, ...]
    optimizer_updates: int | None


@dataclass
class Row:
    label: str
    status: str
    scores: tuple[tuple[float, float | None], ...] = ()
    source_counts: tuple[str, ...] = ()
    loader_counts: tuple[str, ...] = ()
    updates: str = ""


def read_runs(paths: list[Path]) -> dict[tuple[str, str], list[Run]]:
    runs = {}
    seeds = set()
    for path in paths:
        manifest = json.loads(path.read_text())
        family, experiment = manifest["family"], manifest["experiment"]
        if family not in DATASETS or experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown family or experiment in {path}")
        key = (family, experiment, manifest["subset_seed"], manifest["split_seed"])
        if key in seeds:
            raise ValueError(f"Duplicate family, experiment and seed pair in {path}")
        seeds.add(key)

        metrics_path = path.with_name("metrics.json")
        metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
        updates = metrics.get("train", {}).get("optimizer_updates")
        scores = ()
        if "eval" in metrics:
            values = metrics["eval"]["foreground_iou_per_dataset"]
            mapped = {EVAL_ALIASES.get(key, key): float(value) for key, value in values.items()}
            if len(values) != 3 or set(mapped) != set(DATASETS[family]):
                raise ValueError(f"Expected three dataset IoUs in {metrics_path}, found {values}")
            scores = tuple(mapped[group] for group in DATASETS[family])
            if any(not 0 <= score <= 1 for score in scores):
                raise ValueError(f"Invalid dataset IoUs in {metrics_path}")
        runs.setdefault((family, experiment), []).append(Run(manifest, scores, updates))
    return runs


def format_counts(values: list[int]) -> str:
    if not values:
        return ""
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


def counts(family: str, runs: list[Run], key: str) -> tuple[str, ...]:
    groups = DATASETS[family]
    contributions = [tuple(run.manifest[key][group] for group in groups) for run in runs]
    if not contributions:
        return ("",) * (len(groups) + 1)
    return (
        *(format_counts(list(values)) for values in zip(*contributions)),
        format_counts([sum(values) for values in contributions]),
    )


def aggregate_scores(replicates: list[tuple[float, ...]]) -> tuple[tuple[float, float | None], ...]:
    with_macro = [(*scores, statistics.mean(scores)) for scores in replicates]
    return tuple(
        (statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None)
        for values in zip(*with_macro)
    )


def historical_results(family: str, configuration: str) -> tuple[tuple[tuple[float, float | None], ...], str]:
    with BASELINE_PATH.open(newline="", encoding="utf-8") as handle:
        archive = [row for row in csv.DictReader(handle)
                   if row["family"] == family and row["configuration"] == configuration]
    groups = DATASETS[family]
    scores_by_seed: dict[int, dict[str, float]] = {}
    updates_by_dataset: dict[str, list[int]] = {}
    for row in archive:
        scores_by_seed.setdefault(int(row["seed"]), {}).update({group: float(row[group]) for group in groups if row[group]})
        updates = int(row["last_epoch"]) * int(row["updates_per_epoch"])
        updates_by_dataset.setdefault(row["dataset"], []).append(updates)
    replicates = [tuple(values[group] for group in groups) for values in scores_by_seed.values()]
    update_keys = groups if configuration == "individual" else ("",)
    updates = " / ".join(format_counts(updates_by_dataset[group]) for group in update_keys)
    return aggregate_scores(replicates), updates


def summarize(family: str, runs: dict[tuple[str, str], list[Run]]) -> list[Row]:
    family_runs = [run for experiment in EXPERIMENTS for run in runs.get((family, experiment), ())]
    individual, individual_updates = historical_results(family, "individual")
    triplet, triplet_updates = historical_results(family, "unbalanced")
    individual_sources, individual_samples = INDIVIDUAL_COUNTS[family]
    rows = [
        Row("Individual", "5 archived seeds", individual,
            tuple(map(str, (*individual_sources, sum(individual_sources)))),
            tuple(map(str, (*individual_samples, sum(individual_samples)))), individual_updates),
        Row("Unbalanced triplet", "5 archived seeds", triplet,
            counts(family, family_runs, "original_train_source_image_counts"),
            counts(family, family_runs, "original_train_loader_sample_counts"), triplet_updates),
    ]
    for experiment, label in EXPERIMENTS.items():
        experiment_runs = runs.get((family, experiment), [])
        complete_scores = [run.scores for run in experiment_runs if run.scores]
        scores = aggregate_scores(complete_scores)
        status = f"{len(complete_scores)}/{len(experiment_runs)} seeds evaluated" if scores else "Pending"
        updates = format_counts([run.optimizer_updates for run in experiment_runs if run.optimizer_updates is not None])
        rows.append(Row(label, status, scores, counts(family, experiment_runs, "source_image_counts"),
                        counts(family, experiment_runs, "loader_sample_counts"), updates))
    return rows


def write_tables(output: Path, family: str, rows: list[Row]) -> None:
    datasets = tuple(DATASETS[family].values())
    targets = (*datasets, "Macro")
    update_header = "Optimizer updates"
    csv_columns = [
        "Configuration", "Status",
        *(field for target in targets for field in (f"{target} IoU", f"{target} SD")),
        *(f"{dataset} images" for dataset in datasets), "Total images",
        *(f"{dataset} loader samples" for dataset in datasets), "Loader samples", update_header,
    ]
    header = [
        "Configuration", "Status", *(f"{target} IoU" for target in targets),
        *(f"{dataset} images (samples)" for dataset in datasets), "Total images", "Loader samples", update_header,
    ]
    md = [
        f"# {FAMILY_LABELS[family]} pooled training ablation",
        "",
        "Frozen DINOv3 ViT-L/16 with a trained segmentation head.",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(("---", "---", *(["---:"] * (len(header) - 2)))) + " |",
    ]
    with (output / f"{family}_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(csv_columns)
        for row in rows:
            scores = row.scores or ((None, None),) * len(targets)
            writer.writerow([row.label, row.status, *(value for score in scores for value in score),
                             *row.source_counts, *row.loader_counts, row.updates])
            formatted = [
                "—" if mean is None else f"{mean:.3f}" if sd is None else f"{mean:.3f} ± {sd:.3f}"
                for mean, sd in scores
            ]
            counts_text = [f"{source} ({samples})" if source else "—"
                           for source, samples in zip(row.source_counts[:-1], row.loader_counts[:-1])]
            totals = (row.source_counts[-1], row.loader_counts[-1], row.updates)
            cells = (row.label, row.status, *formatted, *counts_text, *(value or "—" for value in totals))
            md.append("| " + " | ".join(cells) + " |")
    md.extend((
        "",
        "Historical IoUs come from saved cluster `metrics.json` files on five seeds."
        " The run IDs, seeds, and original scores are in `scripts/analysis/pooled_ablation_baselines.csv`."
        " The initial ablation uses one seed per configuration. The macro averages the three datasets equally within each seed."
        " Whiskers and ± values show sample SD when available.",
        "",
        "Per-dataset counts show original source images and the corresponding loader samples in parentheses."
        " Loader samples can include multiple staged tiles per image."
        " Individual counts come from the standard benchmark recipes and sum over three separate models."
        " Unbalanced triplet counts describe the original training partition for the supplied split seeds."
        " Ranges show the minimum and maximum across the supplied seeds.",
        "",
        "The ablation keeps the original triplet's number of optimizer updates per validation check."
        " Early stopping determines the number of updates performed in each run.",
        "",
        "Historical optimizer update counts are reconstructed as completed epochs × batches per epoch."
        " The individual row gives one range per dataset, in dataset column order.",
        "",
        "A dash marks an unavailable value. A pending configuration has no test scores yet.",
    ))
    if family == "em":
        md.extend(("", "The historical individual VNC evaluation uses test slices 17–19. The triplet evaluations use 00, 03, and 08."))
    (output / f"{family}_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def plot(output: Path, family: str, rows: list[Row]) -> None:
    family_color = EM_PURPLE if family == "em" else DEEPBACS_PURPLE
    styles = (
        {"facecolor": family_color + "55"},
        {"facecolor": family_color},
        {"facecolor": ORANGE},
        {"facecolor": ORANGE + "55", "edgecolor": ORANGE, "hatch": "///"},
    )
    targets = (*DATASETS[family].values(), "Macro-average")
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "DejaVu Sans"]}):
        fig, ax = plt.subplots(figsize=(10.5, 5.5), facecolor="white")
        fig.subplots_adjust(left=0.09, right=0.985, top=0.77, bottom=0.16)
        fig.text(0.09, 0.93, f"{FAMILY_LABELS[family]} · Frozen DINOv3 ViT-L/16", fontsize=15, color=INK)
        width = 0.18
        legend = []
        for index, (row, style) in enumerate(zip(rows, styles)):
            xpos = [target + width * (index - 1.5) for target in range(len(targets))]
            label = row.label if row.scores else f"{row.label} (pending)"
            legend.append(Patch(label=label, **style))
            for target, (mean, sd) in enumerate(row.scores):
                ax.bar(xpos[target], mean, width=width * 0.90, zorder=2, **style)
                if sd is not None:
                    ax.errorbar(xpos[target], mean, yerr=sd, fmt="none", ecolor=INK,
                                elinewidth=1.0, capsize=3, zorder=3)
                ax.text(xpos[target], mean + (sd or 0) + 0.022, f"{mean:.3f}",
                        ha="center", va="bottom", color=INK, fontsize=8, clip_on=False)

        ax.set_xlim(-0.52, len(targets) - 0.48)
        ax.set_ylim(0, 1)
        ax.set_xticks(range(len(targets)), targets)
        if family == "deepbacs":
            for label in ax.get_xticklabels()[:-1]:
                label.set_fontstyle("italic")
        ax.set_ylabel("Foreground IoU", color=SLATE, fontsize=12)
        ax.set_yticks([index / 5 for index in range(6)])
        ax.tick_params(axis="both", length=0, pad=7, colors=INK)
        ax.yaxis.grid(True, color=SLATE, alpha=0.23, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(SLATE)
            ax.spines[spine].set_linewidth(0.8)
        ax.legend(handles=legend, loc="lower left", bbox_to_anchor=(0, 1.055), ncol=4, frameon=False,
                  fontsize=9, borderaxespad=0)
        if family == "em":
            fig.text(0.09, 0.045, "Individual and triplet results use different VNC test slices.",
                     fontsize=9, color=SLATE)
        fig.savefig(output / f"{family}_foreground_iou.png", dpi=300)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", default=[],
                        help="Subset JSON for one run. Reads metrics.json beside it when available.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    runs = read_runs(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for family in DATASETS:
        rows = summarize(family, runs)
        write_tables(args.output_dir, family, rows)
        plot(args.output_dir, family, rows)
    print(f"Saved comparison tables and figures in {args.output_dir}")


if __name__ == "__main__":
    main()
