#!/usr/bin/env python3
"""Plan size-controlled source fits and evaluate their frozen heads across datasets."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from dino_peft.config import load_config, load_paths, repo_root
from dino_peft.datasets.source_subset import SourceSubset, load_source_subset
from scripts import benchmark
from scripts.eval_transferability import (
    DATASETS,
    Job,
    _validate_result_row,
    aggregate,
    checkpoint_path,
    evaluate_job,
    result_path,
    target_paths,
)


A_SOURCE_IMAGES = {"em": 13, "deepbacs": 4}
A_TRAIN_DRAWS = {"em": 240, "deepbacs": 103}
HISTORICAL_FIT_IMAGES = {
    "em": {"droso": 15, "kasthuri": 77, "lucchi": 149},
    "deepbacs": {"coli": 19, "aureus": 6, "subtilis": 8},
}
JOB_NAME = "size_controlled_transfer"


def experiment_a_runs() -> list[dict]:
    return benchmark.build_plan(argparse.Namespace(
        suite=repo_root() / "configs/benchmarks/pooled_ablation.yaml", cfg=None,
        cell=["em_a", "deepbacs_a"], rep=[1], run_tag=None, overrides=[],
    ))


def experiment_a_config(run: dict, subset: SourceSubset) -> dict:
    config = dict(run["config"])
    archived_config = subset.manifest.with_name("config_used.yaml")
    if archived_config.is_file():
        config = load_config(archived_config)
        # The setup paths can differ when the staged data is copied elsewhere.
        for field in ("train_img_dir", "train_mask_dir", "test_img_dir", "test_mask_dir"):
            config[field] = run["config"][field]
    expected = {"family": subset.family, "experiment": "A"}
    if (
        not all(config.get("pooled_ablation", {}).get(key) == value for key, value in expected.items())
        or config.get("seed") != subset.subset_seed
        or config.get("split_seed") != subset.split_seed
        or config.get("batch_size") != subset.batch_size
        or str(config.get("modality", "em")).lower() != subset.family
        or config["backbone"].get("name") != "dinov3"
        or config["backbone"].get("variant") != "vitl16"
        or config.get("use_lora") or config.get("full_finetune")
        or (config.get("lora") or {}).get("enabled")
    ):
        raise ValueError(f"Training recipe does not match frozen DINOv3-L Experiment A: {subset.manifest}")
    config.pop("pooled_ablation")
    config.pop("out_dir", None)
    return config


def plan_runs(args: argparse.Namespace) -> list[dict]:
    paths = load_paths()
    scratch = Path(paths["scratch_root"]).expanduser().resolve()
    data = Path(paths["data_root"]).expanduser().resolve()
    results = scratch / "size-controlled-transfer" / "dinov3"
    plan = []
    for pooled_run in experiment_a_runs():
        family = pooled_run["config"].get("modality", "em")
        manifest_path = (
            getattr(args, f"{family}_manifest")
            or benchmark._run_dir(pooled_run) / "training_subset.json"
        )
        for source in DATASETS[family]:
            subset = load_source_subset(manifest_path, source)
            if (
                subset.family != family or (subset.subset_seed, subset.split_seed) != (1, 101)
                or len(subset.source_image_ids) != A_SOURCE_IMAGES[family]
                or subset.matched_train_samples != A_TRAIN_DRAWS[family]
            ):
                raise ValueError(f"Expected the repeat-1 Experiment A selection for {family}/{source}: {manifest_path}")
            config = experiment_a_config(pooled_run, subset)
            config.update(
                experiment_id=f"size-controlled-transfer_{family}_{source}_frozen_rep1",
                results_root=str(results),
                task_type=f"seg/single/{source}-head",
                source_subset={
                    "manifest": str(subset.manifest),
                    "manifest_sha256": subset.manifest_sha256,
                    "dataset": source,
                },
            )
            run = {
                "cell": f"{family}_{source}", "rep": 1, "config": config,
                "size_controlled_transfer": {
                    "family": family,
                    "source": source,
                    "out_dir": str(results / "evaluation"),
                    "em_data_root": str(data / "EM"),
                    "deepbacs_data_root": str(data / "deepbacs" / "single"),
                },
            }
            if "validate_lucchi" in pooled_run:
                run["validate_lucchi"] = pooled_run["validate_lucchi"]
            plan.append(run)
    return plan


def transfer_job(run: dict) -> Job:
    options = run["size_controlled_transfer"]
    family, source = options["family"], options["source"]
    targets = tuple(target for target in DATASETS[family] if target != source)
    return Job(family, source, run["rep"], benchmark._run_dir(run) / "ckpts" / "best_model.pt", targets)


def data_roots(run: dict) -> tuple[Path, Path]:
    options = run["size_controlled_transfer"]
    return Path(options["em_data_root"]), Path(options["deepbacs_data_root"])


def evaluation_dir(run: dict) -> Path:
    return Path(run["size_controlled_transfer"]["out_dir"])


def pending_targets(run: dict) -> tuple[str, ...]:
    job = transfer_job(run)
    pending = []
    for target in job.targets:
        result = result_path(evaluation_dir(run), job, target)
        if result.is_file():
            row = json.loads(result.read_text())
            _validate_result_row(row, job, target)
            paths = target_paths(job, target, *data_roots(run))
            if (row["test_img_dir"], row["test_mask_dir"]) != tuple(map(str, paths)):
                raise ValueError(f"Existing transfer result uses a different target split: {result}")
        else:
            pending.append(target)
    return tuple(pending)


def pair_filenames(rows) -> list[tuple[str, str]]:
    return [(Path(row["image"]).name, Path(row["mask"]).name) for row in rows]


def compatible_checkpoint(run: dict, subset: SourceSubset) -> bool:
    job = transfer_job(run)
    run_dir = job.checkpoint.parents[1]
    if not run_dir.exists():
        return False
    if not job.checkpoint.is_file() or not (run_dir / "metrics.json").is_file():
        raise ValueError(f"Existing run has no completed training checkpoint: {run_dir}")
    saved_config = load_config(run_dir / "config_used.yaml")
    saved_subset = json.loads((run_dir / "training_subset.json").read_text())
    train_metrics = json.loads((run_dir / "metrics.json").read_text()).get("train", {})
    original_batches = (subset.matched_train_samples + subset.batch_size - 1) // subset.batch_size
    if (
        any(saved_config.get(key) != value for key, value in run["config"].items())
        or saved_subset.get("experiment_a_manifest_sha256") != subset.manifest_sha256
        or saved_subset.get("source") != subset.source
        or saved_subset.get("source_image_ids") != list(subset.source_image_ids)
        or pair_filenames(saved_subset.get("selected_pairs", ())) != pair_filenames(subset.selected_pairs)
        or saved_subset.get("validation") != list(subset.validation)
        or saved_subset.get("matched_train_samples") != subset.matched_train_samples
        or train_metrics.get("optimizer_updates", 0) <= 0
        or train_metrics.get("updates_per_epoch") != original_batches
    ):
        raise ValueError(f"Existing checkpoint does not match this exact training plan: {job.checkpoint}")
    return True


def preflight(plan: list[dict], dry_run: bool) -> list[int]:
    paths = load_paths()
    historical_root = Path(paths["scratch_root"]).expanduser().resolve() / "dinov3"
    missing_paths = set()
    active = []
    for index, run in enumerate(plan):
        job, config = transfer_job(run), run["config"]
        source_cfg = config["source_subset"]
        subset = load_source_subset(Path(source_cfg["manifest"]), job.source)
        if subset.manifest_sha256 != source_cfg["manifest_sha256"]:
            raise ValueError(f"Experiment A manifest changed after planning: {subset.manifest}")
        historical = checkpoint_path(historical_root, job.modality, job.source, job.rep)
        old_count = HISTORICAL_FIT_IMAGES[job.modality][job.source]
        status = "found" if historical.is_file() else "missing"
        print(f"{job.modality}/{job.source}: archived head {status}; historical fit used {old_count} source images")
        print(f"    train {len(subset.source_image_ids)} source images ({len(subset.selected_pairs)} loader samples), "
              f"validate on {len(subset.validation)} source samples, evaluate on {', '.join(job.targets)}")
        reused = compatible_checkpoint(run, subset)
        pending = pending_targets(run)
        if not reused and len(pending) != len(job.targets):
            raise ValueError(f"Evaluation results exist without a compatible checkpoint: {job.checkpoint}")
        run["size_controlled_transfer"]["reuse_checkpoint"] = reused
        if pending:
            active.append(index)
        action = "evaluate existing controlled head" if reused else "train new head and evaluate it"
        print(f"    {action if pending else 'controlled head and both evaluations already complete'}: {job.checkpoint}")

        if not reused:
            for pair in subset.selected_pairs:
                for name, config_key in (("image", "train_img_dir"), ("mask", "train_mask_dir")):
                    stage = Path(config[config_key]) / Path(pair[name]).name
                    if not stage.is_file():
                        missing_paths.add(stage)
            for config_key in ("train_img_dir", "train_mask_dir"):
                directory = Path(config[config_key])
                for stem in subset.validation:
                    if not any(path.is_file() for path in directory.glob(f"{stem}.*")):
                        missing_paths.add(directory / f"{stem}.*")
        if pending:
            backbone = config["backbone"]
            weights, repo_dir = Path(backbone["weights"]), Path(backbone["repo_dir"])
            if not weights.is_file():
                missing_paths.add(weights)
            if not repo_dir.is_dir():
                missing_paths.add(repo_dir)
        for target in pending:
            missing_paths.update(path for path in target_paths(job, target, *data_roots(run)) if not path.is_dir())
    if missing_paths:
        examples = ", ".join(map(str, sorted(missing_paths)[:4]))
        message = f"{len(missing_paths)} expected data or model paths are unavailable here. First: {examples}"
        if not dry_run:
            raise FileNotFoundError(message)
        print(f"Preflight: {message}", file=sys.stderr)
    print(f"Evaluation outputs: {evaluation_dir(plan[0])}", flush=True)
    return active


def evaluate_run(run: dict) -> None:
    job = replace(transfer_job(run), targets=pending_targets(run))
    if job.targets:
        evaluate_job(
            job, evaluation_dir(run), *data_roots(run),
            num_workers=run["config"]["num_workers"], device_name=run["config"].get("device", "auto"),
            weights_override=None, repo_override=None,
        )


def submit_aggregation(snapshot: Path, after_job: str | None) -> None:
    command = ["sbatch", "--parsable", "--export=ALL"]
    if after_job:
        command.append(f"--dependency=afterok:{after_job.split(';', 1)[0]}")
    command.extend([str(repo_root() / "slurm/size_controlled_transfer_aggregate.sbatch"), str(snapshot)])
    env = {**os.environ, "PY": os.environ.get("PY") or sys.executable}
    result = subprocess.check_output(command, cwd=repo_root(), env=env, text=True).strip()
    print(f"Submitted transfer aggregation job {result}")


def aggregate_run_plan(snapshot: Path) -> None:
    plan = benchmark._mapping(snapshot)["runs"]
    out_dir = evaluation_dir(plan[0])
    aggregate(out_dir, [transfer_job(run) for run in plan])
    subprocess.run(
        [sys.executable, "-m", "scripts.analysis.summarize_size_controlled_transfer",
         "--transfer-summary", str(out_dir / "transfer_summary.csv"),
         "--output-dir", str(out_dir / "comparison")],
        cwd=repo_root(), check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    submission = commands.add_parser("submit", help="Submit the six source fits and transfer evaluations")
    submission.add_argument("--dry-run", action="store_true", help="Inspect the plan without submitting")
    submission.add_argument("--em-manifest", type=Path, help="Path to the completed EM Experiment A manifest")
    submission.add_argument("--deepbacs-manifest", type=Path, help="Path to the completed DeepBacs Experiment A manifest")
    submission.add_argument("--parallel", type=int, help="Maximum simultaneous GPU tasks")
    summary = commands.add_parser("aggregate", help="Rebuild the report for an existing Slurm submission")
    summary.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "aggregate":
            aggregate_run_plan(args.snapshot)
            return 0
        if args.parallel is not None and args.parallel < 1:
            parser.error("--parallel must be positive")
        plan = plan_runs(args)
        active = preflight(plan, args.dry_run)
        if not args.dry_run:
            args.dependency = args.time = args.mem = None
            job_id, snapshot = benchmark.submit(plan, args, job_name=JOB_NAME, array_indices=active)
            submit_aggregation(snapshot, job_id)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError, subprocess.CalledProcessError) as exc:
        print(f"Size-controlled transfer error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
