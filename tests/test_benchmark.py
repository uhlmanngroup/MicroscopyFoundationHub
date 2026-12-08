"""Configuration and local/Slurm launch regressions without GPUs or Slurm."""

import argparse
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import yaml

from dino_peft.config import repo_root
from dino_peft.utils.paths import update_metrics
from scripts import benchmark
from scripts.eval_transferability import checkpoint_path


def arguments(**overrides):
    args = {
        "cfg": None,
        "suite": None,
        "cell": None,
        "rep": None,
        "run_tag": None,
        "overrides": [],
        "parallel": None,
        "dependency": None,
        "time": None,
        "mem": None,
    }
    args.update(overrides)
    return argparse.Namespace(**args)


class BenchmarkTests(unittest.TestCase):
    def test_yaml_is_unchanged_and_only_explicit_overrides_win(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = {
                "extends": "defaults",
                "seed": 8,
                "batch_size": 3,
                "results_root": "${scratch_root}/output",
                "backbone": {"name": "dinov3", "variant": "vitl16"},
            }
            cfg_path = root / "benchmark.yaml"
            cfg_path.write_text(yaml.safe_dump(original))
            with patch.dict(os.environ, {"DINO_PEFT_SCRATCH_ROOT": str(root), "BATCH_SIZE": "99"}):
                run, = benchmark.build_plan(arguments(
                    cfg=cfg_path,
                    overrides=["backbone.variant=vits16", "epochs=2", "amp=true"],
                ))
            cfg = run["config"]
            self.assertEqual(cfg["batch_size"], 3)
            self.assertEqual(cfg["epochs"], 2)
            self.assertIs(cfg["amp"], True)
            self.assertEqual(cfg["results_root"], str(root / "output"))
            self.assertEqual(cfg["backbone"], {"name": "dinov3", "variant": "vits16"})
            self.assertEqual(yaml.safe_load(cfg_path.read_text()), original)

    def test_paper_transfer_checkpoints_keep_their_historical_paths(self):
        source = repo_root() / "configs/benchmarks/dinov3.yaml"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {"DINO_PEFT_SCRATCH_ROOT": str(root)}):
                for modality, dataset, mode in (("em", "lucchi", "frozen"), ("deepbacs", "subtilis", "head")):
                    cell = f"{modality}_{dataset}_{mode}"
                    run, = benchmark.build_plan(arguments(suite=source, cell=[cell], rep=[3]))
                    self.assertEqual(
                        benchmark._run_dir(run) / "ckpts" / "best_model.pt",
                        checkpoint_path(root / "dinov3", modality, dataset, 3),
                    )
                    self.assertEqual((run["config"]["seed"], run["config"]["split_seed"]), (3, 103))
                    rerun, = benchmark.build_plan(arguments(
                        suite=source, cell=[cell], rep=[3], run_tag="rerun",
                    ))
                    self.assertTrue(rerun["config"]["experiment_id"].startswith("rerun_"))

    def test_launcher_accepts_explicit_center_crop_in_light_microscopy_cells(self):
        suite = repo_root() / "configs/benchmarks/dinov3.yaml"
        crop = {"mode": "center_crop", "size": [448, 448]}
        for cell in ("deepbacs_coli_head", "monusac_epithelial_head"):
            with self.subTest(cell=cell):
                run, = benchmark.build_plan(arguments(
                    suite=suite, cell=[cell], rep=[1],
                    overrides=["img_size.mode=center_crop", "img_size.size=[448, 448]"],
                ))
                self.assertEqual(run["config"]["img_size"], crop)

    def test_submit_snapshots_resolved_values_and_uses_one_slurm_entrypoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = arguments(cfg=Path("experiment.yaml"), parallel=2, dependency="afterok:123")
            plan = [{"config": {"experiment_id": "experiment", "seed": 9}}]
            with (
                patch.object(benchmark, "repo_root", return_value=root),
                patch.object(benchmark.subprocess, "check_output", return_value="456\n") as sbatch,
                patch.dict(os.environ, {"PY": ""}),
                contextlib.redirect_stdout(io.StringIO()) as stdout,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                benchmark.submit(plan, args)
            command, = sbatch.call_args.args
            self.assertEqual(command[:3], ["sbatch", "--parsable", "--export=ALL"])
            self.assertIn("--array=0-0%2", command)
            self.assertIn("--dependency=afterok:123", command)
            self.assertEqual(Path(command[-2]), root / "slurm/benchmark.sbatch")
            self.assertEqual(yaml.safe_load(Path(command[-1]).read_text()), {"runs": plan})
            self.assertEqual(sbatch.call_args.kwargs["env"]["PY"], sys.executable)
            self.assertEqual(stdout.getvalue().strip(), "456")

    def test_corrected_triplet_validates_the_paths_actually_used(self):
        source = repo_root() / "configs/benchmarks/em_triplet_corrected.yaml"
        with self.assertRaisesRegex(ValueError, "train_img_dir must point to the corrected triplet"):
            benchmark.build_plan(arguments(
                suite=source, cell=["dinov3_frozen"], rep=[1],
                overrides=["train_img_dir=/another/dataset/train/images"],
            ))

    def test_run_shares_one_saved_config_and_protects_existing_destinations(self):
        with tempfile.TemporaryDirectory() as directory:
            run = {"config": {"results_root": directory, "experiment_id": "example", "seed": 9}}
            run_dir = benchmark._run_dir(run)
            with patch.object(benchmark.subprocess, "run") as process:
                benchmark.run_benchmark(run)
                with self.assertRaises(FileExistsError):
                    benchmark.run_benchmark(run)
            training, evaluation = (call.args[0] for call in process.call_args_list)
            self.assertEqual(training[2], "scripts.train_em_seg")
            self.assertEqual(evaluation[2], "scripts.eval_em_seg")
            self.assertEqual(training[4], evaluation[4])
            self.assertEqual(yaml.safe_load((run_dir / "config_used.yaml").read_text()), run["config"])

    def test_wandb_exports_both_curves_and_the_test_iou_to_one_offline_run(self):
        with tempfile.TemporaryDirectory() as directory:
            run = {"config": {
                "results_root": directory, "experiment_id": "lucchi-check", "seed": 1, "wandb": True,
            }}
            run_dir = benchmark._run_dir(run)
            history = [
                {"epoch": 1, "train_loss": 0.123456789, "val_loss": 0.234567891},
                {"epoch": 2, "train_loss": 0.121234567, "val_loss": 0.232345678},
                {"epoch": 3, "train_loss": 0.109876543, "val_loss": 0.223456789},
            ]
            foreground_iou = 0.543219876

            def write_metrics(command, **kwargs):
                if command[2] == "scripts.train_em_seg":
                    update_metrics(run_dir, "train", {"epoch_history": history})
                elif command[2] == "scripts.eval_em_seg":
                    update_metrics(run_dir, "eval", {"foreground_iou": foreground_iou})

            tracking = Mock(summary={})
            wandb_run = contextlib.nullcontext(tracking)
            wandb = Mock(init=Mock(return_value=wandb_run))
            with (
                patch.dict(sys.modules, {"wandb": wandb}),
                patch.object(benchmark.subprocess, "run", side_effect=write_metrics),
            ):
                benchmark.run_benchmark(run)

            wandb.init.assert_called_once_with(
                name="lucchi-check", dir=run_dir, mode="offline", settings=wandb.Settings.return_value,
            )
            tracking.define_metric.assert_any_call("train/loss", step_metric="epoch")
            tracking.define_metric.assert_any_call("val/loss", step_metric="epoch")
            self.assertEqual(
                [call.args[0] for call in tracking.log.call_args_list],
                [
                    {"epoch": item["epoch"], "train/loss": item["train_loss"], "val/loss": item["val_loss"]}
                    for item in history
                ],
            )
            self.assertEqual(tracking.summary["test/foreground_iou"], foreground_iou)


if __name__ == "__main__":
    unittest.main()
