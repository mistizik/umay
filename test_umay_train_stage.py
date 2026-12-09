import contextlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import umay_train_stage as stage


def test_directory():
    for path in (Path(tempfile.gettempdir()), Path("/dev/shm"), Path("/var/tmp")):
        if path.is_dir() and not stage.inside_git(path):
            return tempfile.TemporaryDirectory(dir=path)
    raise unittest.SkipTest("no writable temporary path outside Git metadata")


class TrainStageTests(unittest.TestCase):
    def test_entry_point_plans_without_writes_or_gpu(self):
        with test_directory() as directory:
            output = Path(directory) / "new"
            result = subprocess.run(
                [sys.executable, "-B", str(Path(stage.__file__)), "--synthetic-smoke",
                 "--output-dir", str(output)],
                check=True, capture_output=True, text=True,
            )
            plan = json.loads(result.stdout)
            self.assertEqual(plan["status"], "planned")
            self.assertEqual(plan["model_revision"], stage.trainer.REVISION)
            self.assertEqual(plan["trainer_sha256"], stage.trainer.sha256(stage.TRAINER))
            self.assertEqual(plan["max_steps"], 1)
            self.assertFalse(plan["auto_resume"])
            self.assertFalse(output.exists())

    def test_prepared_data_without_trainer_approval_does_not_plan(self):
        with test_directory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text('{"status":"approved_daily_dialogues_sft"}')
            _, args = stage.cli_args(["--prepared-dir", str(root), "--output-dir", str(root / "new")])
            with self.assertRaisesRegex(ValueError, "explicitly approved"):
                stage.build_plan(args)
            self.assertFalse(args.output_dir.exists())

    def test_planning_does_not_probe_for_a_writable_tempdir(self):
        with test_directory() as directory:
            _, args = stage.cli_args(["--synthetic-smoke", "--output-dir", str(Path(directory) / "new")])
            with patch.object(stage.tempfile, "gettempdir", side_effect=FileNotFoundError):
                self.assertEqual(stage.build_plan(args)["status"], "planned")

    def test_plan_refuses_an_existing_run_even_if_not_complete(self):
        with test_directory() as directory:
            _, args = stage.cli_args(["--synthetic-smoke", "--output-dir", directory])
            with self.assertRaisesRegex(stage.StageError, "never reuse"):
                stage.build_plan(args)

    def test_unverified_host_does_not_write_or_launch(self):
        with test_directory() as directory:
            root = Path(directory)
            _, args = stage.cli_args(["--synthetic-smoke", "--output-dir", str(root / "new"),
                                      "--hf-cache", str(root / "cache")])
            plan = stage.build_plan(args)
            with (patch.object(stage, "D_DRIVE", root), patch.object(stage.platform, "release", return_value="linux"),
                  patch.object(stage.subprocess, "run") as run):
                with self.assertRaisesRegex(stage.StageError, "only from MOTHERPC"):
                    stage.execute(plan)
            self.assertFalse(args.output_dir.exists())
            run.assert_not_called()

    def test_execute_validates_result_and_records_offline_metadata(self):
        with test_directory() as directory:
            root = Path(directory)
            output = root / "new"
            _, args = stage.cli_args(["--synthetic-smoke", "--output-dir", str(output),
                                      "--hf-cache", str(root / "cache")])
            plan = stage.build_plan(args)

            def child(command, *, env):
                self.assertEqual(command, plan["command"])
                for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
                    self.assertEqual(env[name], "1")
                self.assertEqual(env["HF_HUB_CACHE"], str(root / "cache"))
                self.assertEqual(json.loads((output / "train-stage.json").read_text())["status"], "running")
                (output / "adapter").mkdir()
                (output / "adapter" / "adapter_model.safetensors").write_bytes(b"mock data")
                (output / "pilot-report.json").write_text(json.dumps({
                    "status": "synthetic_hardware_smoke_completed",
                    "model": plan["model"], "model_revision": plan["model_revision"],
                    "training_data_sha256": plan["split_sha256"]["train"],
                    "evaluation_data_sha256": plan["split_sha256"]["eval"], "optimizer_steps": 1,
                }))
                return subprocess.CompletedProcess(command, 0)

            with (patch.object(stage, "D_DRIVE", root), patch.object(stage, "check_motherpc"),
                  patch.object(stage, "check_cached_model"), patch.object(stage, "check_device", return_value={}),
                  patch.object(stage, "exclusive_gpu", side_effect=contextlib.nullcontext),
                  patch.object(stage.subprocess, "run", side_effect=child)):
                stage.execute(plan)
            final = json.loads((output / "train-stage.json").read_text())
            self.assertEqual(final["status"], "completed")
            self.assertEqual(final["optimizer_steps"], 1)
            self.assertEqual(final["adapter_sha256"], stage.trainer.sha256(output / "adapter" / "adapter_model.safetensors"))

    def test_train_and_eval_mkdir_lock_is_shared_and_does_not_remove_stale_lock(self):
        with test_directory() as directory:
            path = Path(directory) / "umay-qwen-nf4-cuda0.lock"
            with patch.object(stage, "gpu_lock_path", return_value=path):
                with stage.exclusive_gpu():
                    self.assertTrue(path.is_dir())
                    with self.assertRaisesRegex(ValueError, "check|verify"):
                        with stage.exclusive_gpu():
                            self.fail("second GPU wrapper unexpectedly acquired the lock")
                    self.assertTrue(path.is_dir())
                self.assertFalse(path.exists())
                path.mkdir()
                with self.assertRaisesRegex(ValueError, "verify"):
                    with stage.exclusive_gpu():
                        self.fail("stale lock unexpectedly acquired")
                self.assertTrue(path.is_dir())

    def test_trainer_errors_checkpoint_and_require_new_directory(self):
        with test_directory() as directory:
            root = Path(directory)
            output = root / "new"
            _, args = stage.cli_args(["--synthetic-smoke", "--output-dir", str(output),
                                      "--hf-cache", str(root / "cache")])
            plan = stage.build_plan(args)
            with (patch.object(stage, "D_DRIVE", root), patch.object(stage, "check_motherpc"),
                  patch.object(stage, "check_cached_model"), patch.object(stage, "check_device", return_value={}),
                  patch.object(stage, "exclusive_gpu", side_effect=contextlib.nullcontext),
                  patch.object(stage.subprocess, "run", return_value=subprocess.CompletedProcess([], 17))):
                with self.assertRaisesRegex(stage.StageError, "no automatic retry"):
                    stage.execute(plan)
            final = json.loads((output / "train-stage.json").read_text())
            self.assertEqual(final["status"], "failed")
            self.assertIn("17", final["error"])
            with self.assertRaisesRegex(stage.StageError, "never reuse"):
                stage.build_plan(args)


if __name__ == "__main__":
    unittest.main()
