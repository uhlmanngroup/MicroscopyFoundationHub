#!/usr/bin/env python3
"""Plan, run, or submit microscopy segmentation benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

import yaml

from dino_peft.config import deep_merge, expand_placeholders, load_config, load_paths, repo_root
from dino_peft.utils.paths import resolve_run_dir


def _mapping(path: Path) -> dict:
    document = yaml.safe_load(path.read_text())
    if not isinstance(document, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return document


def _apply_overrides(cfg: dict, overrides: list[str]) -> None:
    for override in overrides:
        key, equals, raw_value = override.partition("=")
        parts = key.split(".")
        if not equals or not all(re.fullmatch(r"[A-Za-z_][A-Za-z_0-9-]*", part) for part in parts):
            raise ValueError(f"--set expects a dotted KEY=VALUE, got {override!r}")
        if parts[0] in {"extends", "seed_explicit"}:
            raise ValueError(f"--set cannot change {parts[0]!r}")
        node = cfg
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot set {key!r}: {part!r} is not a mapping")
        node[parts[-1]] = yaml.safe_load(raw_value)


def _resolve_config(cfg: dict, overrides: list[str], paths: dict) -> dict:
    _apply_overrides(cfg, overrides)
    cfg = expand_placeholders(cfg, paths)
    seed = cfg.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Set an integer training seed in the config, suite, or with --set seed=…")
    cfg["seed_explicit"] = True
    if not isinstance(cfg.get("wandb", False), bool):
        raise ValueError("Set wandb to true or false.")
    modality = str(cfg.get("modality", "em")).strip().lower()
    image_size = cfg.get("img_size", {"mode": "native"})
    if modality in {"deepbacs", "monusac"}:
        mode = str(image_size.get("mode", "")).lower() if isinstance(image_size, dict) else ""
        if mode not in {"native", "center_crop"}:
            raise ValueError(f"{modality} uses an aligned crop. Set img_size.mode=center_crop and img_size.size.")
    lora_config = cfg.get("lora") or {}
    if not isinstance(lora_config, dict):
        raise ValueError("The lora config must be a mapping")
    lora_enabled = lora_config.get("enabled")
    if lora_enabled is not None and "use_lora" in cfg and lora_enabled != cfg["use_lora"]:
        raise ValueError("use_lora and lora.enabled disagree. Set them to the same value.")
    if cfg.get("results_root"):
        cfg["results_root"] = str(repo_root() / Path(cfg["results_root"]).expanduser())
    if cfg.get("out_dir"):
        # Older runtime YAMLs carry this redundant field. Keep it consistent
        # with the run directory when a CLI override changes its name or root.
        cfg["out_dir"] = str(resolve_run_dir(cfg, cfg.get("task_type", "seg")))
    return cfg


def _validate_lucchi_paths(cfg: dict, validation: dict) -> None:
    root = repo_root() / Path(validation["dataset_root"]).expanduser()
    for split in ("train", "test"):
        for kind, directory in (("img", "images"), ("mask", "masks")):
            key = f"{split}_{kind}_dir"
            configured = repo_root() / Path(cfg[key]).expanduser()
            if os.path.normpath(configured) != os.path.normpath(root / split / directory):
                raise ValueError(
                    f"{key} must point to the corrected triplet at {root}. "
                    "Use a standalone experiment YAML for different datasets."
                )


def build_plan(args: argparse.Namespace) -> list[dict]:
    paths = load_paths()
    if args.cfg:
        if args.cell or args.rep or args.run_tag:
            raise ValueError("--cell, --rep, and --run-tag require --suite")
        cfg = load_config(args.cfg, expand=False)
        return [{"config": _resolve_config(cfg, args.overrides, paths)}]

    suite = _mapping(args.suite.expanduser())
    cells = suite["cells"]
    repeats = suite["repeats"]
    selected_cells = args.cell or list(cells)
    selected_repeats = args.rep or list(repeats)
    default_tag = suite.get("run_tag", args.suite.stem)

    shared = suite.get("settings", {})
    plan = []
    for cell_name in selected_cells:
        if cell_name not in cells:
            raise ValueError(f"Unknown cell {cell_name!r}. Choose from {', '.join(cells)}")
        cell = cells[cell_name]
        run_tag = str(args.run_tag or cell.get("run_tag", default_tag))
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_tag):
            raise ValueError("Run tags must start with a letter or digit and contain only letters, digits, ., _, or -")
        base = load_config(repo_root() / cell["config"], expand=False)
        base = deep_merge(deep_merge(base, shared), cell.get("settings", {}))
        validation = expand_placeholders(cell.get("validate_lucchi", suite.get("validate_lucchi")), paths)
        for rep in selected_repeats:
            if rep not in repeats:
                raise ValueError(f"Unknown repetition {rep}. Choose from {', '.join(map(str, repeats))}")
            cfg = deep_merge(base, repeats[rep])
            cfg["experiment_id"] = cfg["experiment_id"].format(run_tag=run_tag, rep=rep)
            cfg = _resolve_config(cfg, args.overrides, paths)
            run = {"cell": cell_name, "rep": rep, "config": cfg}
            if validation is not None:
                _validate_lucchi_paths(cfg, validation)
                run["validate_lucchi"] = validation
            plan.append(run)
    return plan


def _run_dir(run: dict) -> Path:
    cfg = run["config"]
    return resolve_run_dir(cfg, cfg.get("task_type", "seg")).absolute()


def _check_destinations(plan: list[dict], *, check_existing: bool) -> None:
    if not plan:
        raise ValueError("The benchmark plan has no runs")
    seen = set()
    for run in plan:
        path = Path(os.path.normpath(_run_dir(run)))
        if path in seen:
            raise ValueError(f"Multiple runs resolve to {path}. Give each run a distinct experiment_id.")
        seen.add(path)
        if check_existing and path.exists():
            raise FileExistsError(f"Run directory already exists: {path}. Choose a new experiment_id or run tag.")


def _log_wandb_run(wandb, run_dir: Path, experiment_id: str) -> None:
    metrics = json.loads((run_dir / "metrics.json").read_text())
    history = metrics["train"]["epoch_history"]
    foreground_iou = metrics["eval"]["foreground_iou"]

    settings = wandb.Settings(
        console="off",
        disable_git=True,
        disable_job_creation=True,
        save_code=False,
        x_disable_machine_info=True,
        x_disable_meta=True,
        x_disable_stats=True,
    )
    with wandb.init(name=experiment_id, dir=run_dir, mode="offline", settings=settings) as tracking:
        tracking.define_metric("epoch")
        tracking.define_metric("train/loss", step_metric="epoch")
        tracking.define_metric("val/loss", step_metric="epoch")
        for epoch in history:
            tracking.log({
                "epoch": epoch["epoch"],
                "train/loss": epoch["train_loss"],
                "val/loss": epoch["val_loss"],
            })
        tracking.summary["test/foreground_iou"] = foreground_iou


def run_benchmark(run: dict, slurm_log: Path | None = None) -> None:
    repo = repo_root()
    cfg = run["config"]
    transfer = run.get("size_controlled_transfer")
    wandb = None
    if cfg.get("wandb", False):
        if transfer is not None:
            raise ValueError("W&B logging is available for standard train-and-test benchmarks.")
        try:
            import wandb
        except ImportError as exc:
            raise ValueError(
                "W&B is unavailable in the benchmark environment. "
                "Update it with configs/environments/cluster-conda.yml."
            ) from exc

    reuse_checkpoint = transfer is not None and transfer.get("reuse_checkpoint", False)
    if "validate_lucchi" in run and not reuse_checkpoint:
        validation = run["validate_lucchi"]
        subprocess.run(
            [
                sys.executable, "scripts/data/validate_triplet_lucchi_fixed.py",
                "--dataset-root", validation["dataset_root"],
                "--lucchi-root", validation["lucchi_root"],
            ],
            cwd=repo,
            check=True,
        )

    run_dir = _run_dir(run)
    cfg_path = run_dir / "config_used.yaml"
    if not reuse_checkpoint:
        run_dir.mkdir(parents=True, exist_ok=False)
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"Run directory: {run_dir}", flush=True)
    try:
        if not reuse_checkpoint:
            subprocess.run(
                [sys.executable, "-m", "scripts.train_em_seg", "--cfg", str(cfg_path)],
                cwd=repo,
                check=True,
            )
        if transfer is None:
            subprocess.run(
                [sys.executable, "-m", "scripts.eval_em_seg", "--cfg", str(cfg_path)],
                cwd=repo,
                check=True,
            )
            if wandb is not None:
                _log_wandb_run(wandb, run_dir, cfg["experiment_id"])
        else:
            from scripts.size_controlled_transfer import evaluate_run

            evaluate_run(run)
    finally:
        if not reuse_checkpoint and slurm_log is not None and slurm_log.is_file():
            dest = run_dir / "logs"
            dest.mkdir(exist_ok=True)
            shutil.copyfile(slurm_log, dest / "slurm.out")


def submit(
    plan: list[dict],
    args: argparse.Namespace,
    *,
    job_name: str | None = None,
    array_indices: list[int] | None = None,
) -> tuple[str | None, Path]:
    repo = repo_root()
    submissions = repo / "logs" / "submissions"
    submissions.mkdir(parents=True, exist_ok=True)
    name = job_name or (args.suite or args.cfg).stem
    directory = Path(mkdtemp(prefix=f"{name}-", dir=submissions))
    snapshot = directory / "runs.yaml"
    snapshot.write_text(yaml.safe_dump({"runs": plan}, sort_keys=False))
    if array_indices == []:
        return None, snapshot
    array = f"0-{len(plan) - 1}" if array_indices is None else ",".join(map(str, array_indices))
    if args.parallel:
        array += f"%{args.parallel}"
    command = [
        "sbatch", "--parsable", "--export=ALL", f"--job-name={name}", f"--array={array}",
        f"--output={directory}/slurm-%A_%a.out",
    ]
    if args.dependency:
        command.append(f"--dependency={args.dependency}")
    if args.time:
        command.append(f"--time={args.time}")
    if args.mem:
        command.append(f"--mem={args.mem}")
    command.extend([str(repo / "slurm" / "benchmark.sbatch"), str(snapshot)])
    env = {**os.environ, "PY": os.environ.get("PY") or sys.executable}
    job_id = subprocess.check_output(command, cwd=repo, env=env, text=True).strip()
    count = len(plan) if array_indices is None else len(array_indices)
    print(f"Submitted {count} run(s) using {snapshot}", file=sys.stderr)
    print(job_id)
    return job_id, snapshot


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("run", "submit"):
        command = commands.add_parser(action, help=f"{action.capitalize()} a segmentation benchmark")
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument("--cfg", type=Path, help="Run one experiment YAML")
        source.add_argument("--suite", type=Path, help="Run a benchmark suite YAML")
        command.add_argument("--cell", action="append", help="Select a named suite cell (repeatable)")
        command.add_argument("--rep", action="append", type=int, help="Select a suite repetition (repeatable)")
        command.add_argument("--run-tag", help="Replace the suite's run tag in experiment names")
        command.add_argument(
            "--set", action="append", default=[], dest="overrides", metavar="KEY=VALUE",
            help="Override a dotted key with a YAML value (repeatable)",
        )
        command.add_argument("--dry-run", action="store_true", help="List resolved runs without starting jobs")
        command.add_argument("--show-config", action="store_true", help="Print each effective YAML in a dry run")
    cluster = commands.choices["submit"]
    cluster.add_argument("--parallel", type=int, help="Maximum simultaneous Slurm tasks")
    cluster.add_argument("--dependency", help="Slurm job dependency, for example afterok:1234")
    cluster.add_argument("--time", help="Override the Slurm time request")
    cluster.add_argument("--mem", help="Override the Slurm host memory request")

    worker = commands.add_parser("worker", help="Execute one task from a submitted snapshot")
    worker.add_argument("plan", type=Path)
    worker.add_argument("index", type=int)
    worker.add_argument("--slurm-log", type=Path)
    args = parser.parse_args()
    if getattr(args, "parallel", None) is not None and args.parallel < 1:
        parser.error("--parallel must be positive")
    if getattr(args, "show_config", False) and not args.dry_run:
        parser.error("--show-config requires --dry-run")
    return args


def main() -> int:
    args = _parse_args()
    try:
        if args.command == "worker":
            runs = _mapping(args.plan)["runs"]
            if not 0 <= args.index < len(runs):
                raise ValueError(f"Task index {args.index} outside 0..{len(runs) - 1}")
            run_benchmark(runs[args.index], args.slurm_log)
            return 0

        plan = build_plan(args)
        _check_destinations(plan, check_existing=not args.dry_run)
        if args.dry_run:
            if args.show_config:
                print(yaml.safe_dump({"runs": plan}, sort_keys=False), end="")
            else:
                for run in plan:
                    cfg = run["config"]
                    print(f"{_run_dir(run)} (seed={cfg['seed']}, split_seed={cfg.get('split_seed', 42)})")
        elif args.command == "submit":
            submit(plan, args)
        else:
            for run in plan:
                run_benchmark(run)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError, subprocess.CalledProcessError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
