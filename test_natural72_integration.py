import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import natural72_gate as gate
from test_umay_train_stage import test_directory as private_test_directory
import train_umay_4b_sft_qlora as trainer
import umay_train_stage as stage


class Natural72IntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = private_test_directory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.data = self.root / "candidate"
        self.data.mkdir()
        self.review = self.root / gate.REVIEW_NAME
        self.output = self.root / "run"
        selection = {"source_role": "train_only", "train_count": 24, "monitor_count": 8}
        outputs = {}
        for split, count, tr in (("train", 24, 16), ("monitor", 8, 4)):
            ids = [f"{split}-{index}" for index in range(count)]
            selection[split + "_ids"] = ids
            rows = [
                {"episode_id": key, "scenario_id": key, "group_id": key, "source_id": "fixture",
                 "language": "tr" if index < tr else "en", "task_family": "chat", "split": "train",
                 "messages": [{"role": "user", "content": "Fixture prompt."},
                              {"role": "assistant", "content": "Fixture reply."}]}
                for index, key in enumerate(ids)
            ]
            outputs[split + ".jsonl"] = self.write_rows(split + ".jsonl", rows)
        queue = selection["train_ids"][:8] + selection["monitor_ids"][:4]
        selection["review_sample_ids"] = queue
        outputs["human_review.jsonl"] = self.write_rows(
            "human_review.jsonl", [{"episode_id": key} for key in queue],
        )
        manifest = {"schema": gate.SCHEMA, "status": gate.STATUS, "model": trainer.MODEL,
                    "model_revision": trainer.REVISION, "source_manifest_sha256": "a" * 64,
                    "source_train_sha256": "b" * 64, "limits": gate.LIMITS,
                    "outputs": outputs, "selection": selection}
        (self.data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        manifest_sha = trainer.sha256(self.data / "manifest.json")
        consent = {"schema": gate.CONSENT_SCHEMA, "scope": gate.SCOPE, "machine": gate.MACHINE,
                   "pilot_manifest_sha256": manifest_sha, "limits": gate.LIMITS,
                   "dev_receipt_sha256": "c" * 64, "dev_input_sha256": "d" * 64, "dev_gold_sha256": "e" * 64,
                   "human_quality_review": "passed", "rights_review": "passed_for_private_pilot",
                   "unresolved_issues": 0}
        self.review.write_text(json.dumps(consent), encoding="utf-8")
        self.approval = (manifest_sha, trainer.sha256(self.review))
        self.argv = ["--prepared-dir", str(self.data), "--review-record", str(self.review),
                     "--output-dir", str(self.output)]
        for key, value in gate.RUNTIME_LIMITS.items():
            self.argv.extend(("--" + key.replace("_", "-"), str(value)))

    def write_rows(self, name, rows):
        raw = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
        (self.data / name).write_bytes(raw)
        return {"bytes": len(raw), "sha256": gate.digest(raw)}

    def test_both_entry_points_require_exact_separate_approval(self):
        for main, extra in ((trainer.main, ["--preflight"]), (stage.main, [])):
            errors = io.StringIO()
            with self.subTest(main=main.__module__), contextlib.redirect_stderr(errors):
                with self.assertRaises(SystemExit) as rejected:
                    main([*self.argv, *extra])
                self.assertEqual(rejected.exception.code, 2)
                self.assertIn(gate.NOT_APPROVED, errors.getvalue())
        self.assertFalse(self.output.exists())

    def test_verified_rows_and_dev_digests_reach_trainer_and_stage(self):
        with patch.object(gate, "APPROVED_NATURAL72_PAIRS", {self.approval}):
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                trainer.main([*self.argv, "--preflight"])
            preflight = json.loads(stdout.getvalue())
            _, args = stage.cli_args(self.argv)
            plan = stage.build_plan(args)
            (_, paths, hashes, identity), (train, monitor) = trainer.reviewed_training_inputs_with_rows(
                self.data, self.review, gate.RUNTIME_LIMITS,
            )
            with self.assertRaisesRegex(ValueError, "exact bounded limits"):
                trainer.reviewed_training_inputs(self.data, self.review, {**gate.RUNTIME_LIMITS, "max_length": 385})
            (self.data / "monitor.jsonl").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "selected bytes"):
                stage.build_plan(args)

        self.assertEqual(paths, {"train": "train.jsonl", "eval": "monitor.jsonl"})
        self.assertEqual((len(train), len(monitor)), (24, 8))
        self.assertEqual(plan["input"], identity)
        self.assertEqual(plan["split_sha256"], hashes)
        self.assertEqual(plan["limits"], gate.RUNTIME_LIMITS)
        self.assertEqual(plan["natural72_gate_sha256"], trainer.sha256(Path(gate.__file__)))
        self.assertEqual(preflight, {"status": "data_preflight_passed", **identity, "sha256": hashes})
        self.assertEqual(identity["dev_input_sha256"], "d" * 64)
        self.assertNotIn("Fixture prompt.", stdout.getvalue())
        self.assertFalse(self.output.exists())

    def test_direct_execution_requires_motherpc_before_loading_runtime(self):
        errors = io.StringIO()
        with (patch.object(gate, "APPROVED_NATURAL72_PAIRS", {self.approval}),
              patch.object(trainer.platform, "release", return_value="linux"),
              contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as rejected):
            trainer.main(self.argv)
        self.assertEqual(rejected.exception.code, 2)
        self.assertIn("only from MOTHERPC's WSL", errors.getvalue())
        self.assertFalse(self.output.exists())

    def test_stage_requires_full_step_count_and_matching_dev_provenance(self):
        with patch.object(gate, "APPROVED_NATURAL72_PAIRS", {self.approval}):
            _, args = stage.cli_args(self.argv)
            plan = stage.build_plan(args)
        adapter = self.output / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_model.safetensors").write_bytes(b"fixture weights")
        report_path = self.output / "pilot-report.json"
        report = {"status": "bounded_sft_pilot_completed", "model": plan["model"],
                  "model_revision": plan["model_revision"], "optimizer_steps": 24,
                  "training_data_sha256": plan["split_sha256"]["train"],
                  "evaluation_data_sha256": plan["split_sha256"]["eval"], **plan["input"]}
        report_path.write_text(json.dumps(report), encoding="utf-8")
        self.assertEqual(stage.verify_run(self.output, plan)["optimizer_steps"], 24)
        for changes in ({"optimizer_steps": 23}, {"dev_gold_sha256": "f" * 64}):
            report_path.write_text(json.dumps({**report, **changes}), encoding="utf-8")
            with self.assertRaisesRegex(stage.StageError, "do not match"):
                stage.verify_run(self.output, plan)

    def test_natural72_reports_overlength_instead_of_truncating(self):
        short = {"input_ids": [1] * 383}
        over = {"input_ids": [1] * 385}
        row = {"messages": []}
        with patch.object(trainer, "encode_conversation", side_effect=(short, over, over)) as encode:
            with self.assertRaisesRegex(ValueError, "384 tokens in 1 TRAIN and 1 MONITOR"):
                trainer.encode_splits([row, row], [row], None, 384, require_complete=True)
        self.assertEqual([call.args[2] for call in encode.call_args_list], [None, None, None])
