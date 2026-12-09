import contextlib
import hashlib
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

    def test_reviewed_plan_uses_trainer_gate_and_forwards_verified_sidecar_and_limits(self):
        with test_directory() as directory:
            root = Path(directory)
            prepared = root / "data"
            prepared.mkdir()
            manifest = prepared / "manifest.json"
            manifest.write_bytes(b"fake manifest, approvals remain empty")
            review = root / "review_gate.json"
            review.write_bytes(b"fake review used only with a mocked gate")
            _, args = stage.cli_args(["--prepared-dir", str(prepared), "--review-record", str(review),
                                      "--output-dir", str(root / "new"), "--eval-limit", "32"])
            identity = {"dataset": "test-only", "manifest_sha256": stage.trainer.sha256(manifest),
                        "review_sha256": stage.trainer.sha256(review)}
            limits = {"max_steps": 4, "max_length": 128, "train_limit": 32, "eval_limit": 32,
                      "eval_examples": 16, "loss_chunk_tokens": 16, "allocator_cap_gib": 6.50}
            metadata = prepared, {}, {"train": "train-sha", "eval": "eval-sha"}, identity
            with patch.object(stage.trainer, "reviewed_training_inputs", return_value=metadata) as gate:
                plan = stage.build_plan(args)
                gate.assert_called_once_with(prepared, review_record=review, limits=limits)
                self.assertEqual(plan["manifest_sha256"], identity["manifest_sha256"])
                self.assertEqual(plan["review_sha256"], identity["review_sha256"])
                self.assertEqual(plan["limits"], limits)
                self.assertEqual(plan["command"][plan["command"].index("--review-record") + 1], str(review))
                self.assertEqual(plan["command"][plan["command"].index("--eval-examples") + 1], "16")
                review.write_bytes(b"changed after the mocked gate preflight")
                with self.assertRaisesRegex(ValueError, "review record changed"):
                    stage.build_plan(args)
            self.assertFalse(args.output_dir.exists())

    def test_reviewed_checkpoint_requires_the_same_report_digests(self):
        with test_directory() as directory:
            output = Path(directory)
            (output / "adapter").mkdir()
            (output / "adapter" / "adapter_model.safetensors").write_bytes(b"mock data")
            report_path = output / "pilot-report.json"
            plan = {"mode": "reviewed_corpus", "model": "test", "model_revision": "pinned",
                    "max_steps": 1, "split_sha256": {"train": "a", "eval": "b"},
                    "manifest_sha256": "manifest-digest", "review_sha256": "review-digest"}
            report = {"status": "bounded_sft_pilot_completed", "model": "test", "model_revision": "pinned",
                      "training_data_sha256": "a", "evaluation_data_sha256": "b", "optimizer_steps": 1,
                      "manifest_sha256": "manifest-digest", "review_sha256": "wrong-digest"}
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "do not match"):
                stage.verify_run(output, plan)
            report_path.write_text(json.dumps({**report, "review_sha256": "review-digest"}), encoding="utf-8")
            self.assertEqual(stage.verify_run(output, plan)["optimizer_steps"], 1)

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
            with (patch.object(stage, "D_DRIVE", root),
                  patch.object(stage.trainer.platform, "release", return_value="linux"),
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

class CacheLayoutTests(unittest.TestCase):
    shard_names = (
        "model.safetensors-00001-of-00002.safetensors",
        "model.safetensors-00002-of-00002.safetensors",
    )

    def fake_cache(self, directory, *, dedup):
        cache = Path(directory) / "hf-cache"
        model = cache / ("models--" + stage.trainer.MODEL.replace("/", "--"))
        snapshot = model / "snapshots" / stage.trainer.REVISION
        snapshot.mkdir(parents=True)
        (model / "blobs").mkdir()
        index = {"weight_map": {str(i): name for i, name in enumerate(self.shard_names)}}
        (snapshot / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
        for name in ("config.json", "tokenizer_config.json"):
            (snapshot / name).write_text("{}", encoding="utf-8")
        layout = {}
        for i, name in enumerate((*self.shard_names, "tokenizer.json")):
            payload = f"artifact {i}".encode("ascii")
            digest = hashlib.sha256(payload).hexdigest()
            suffix = f"blobs/{i:02x}/{digest}"
            alias = model / "blobs" / digest
            if dedup:
                final = cache / suffix
                final.parent.mkdir(parents=True)
                final.write_bytes(payload)
                alias.symlink_to("../../" + suffix)
            else:
                alias.write_bytes(payload)
            (snapshot / name).symlink_to("../../blobs/" + digest)
            layout[name] = digest, suffix, len(payload)
        return cache, model, snapshot, layout

    def verifier(self, layout):
        return patch.object(stage, "PINNED_HF_SHARED_BLOBS",
                            {(stage.trainer.MODEL, stage.trainer.REVISION): layout})

    def test_ordinary_model_blobs_and_exact_same_cache_aliases_work(self):
        for dedup in (False, True):
            with self.subTest(dedup=dedup), test_directory() as directory:
                cache, _, _, layout = self.fake_cache(directory, dedup=dedup)
                with self.verifier(layout):
                    stage.check_cached_model(cache)

    def test_rejects_shared_same_length_corruption(self):
        with test_directory() as directory:
            cache, _, _, layout = self.fake_cache(directory, dedup=True)
            _, suffix, size = layout[self.shard_names[0]]
            (cache / suffix).write_bytes(b"x" * size)
            with self.verifier(layout), self.assertRaisesRegex(stage.StageError, "checksum mismatch"):
                stage.check_cached_model(cache)

    def test_rejects_direct_link_that_bypasses_the_model_alias(self):
        with test_directory() as directory:
            cache, _, snapshot, layout = self.fake_cache(directory, dedup=True)
            name = self.shard_names[0]
            _, suffix, _ = layout[name]
            original = snapshot / name
            original.unlink()
            original.symlink_to(cache / suffix)
            with self.verifier(layout), self.assertRaisesRegex(stage.StageError, "outside its cache"):
                stage.check_cached_model(cache)

    def test_rejects_inner_bucket_relinks_and_cross_cache_aliases(self):
        for relink in ("bucket", "cross-cache", "model-local"):
            with self.subTest(relink=relink), test_directory() as directory:
                cache, model, _, layout = self.fake_cache(directory, dedup=True)
                digest, suffix, _ = layout[self.shard_names[0]]
                target = cache / suffix
                outside = Path(directory) / "separate-cache" / suffix
                outside.parent.mkdir(parents=True)
                outside.write_bytes(target.read_bytes())
                alias = model / "blobs" / digest
                if relink == "bucket":
                    target.unlink()
                    target.parent.rmdir()
                    target.parent.symlink_to(outside.parent, target_is_directory=True)
                elif relink == "cross-cache":
                    alias.unlink()
                    alias.symlink_to(outside)
                else:
                    ordinary = model / "brute-local-file"
                    ordinary.write_bytes(target.read_bytes())
                    alias.unlink()
                    alias.symlink_to(ordinary)
                with self.verifier(layout), self.assertRaisesRegex(stage.StageError, "outside its cache"):
                    stage.check_cached_model(cache)

if __name__ == "__main__":
    unittest.main()
