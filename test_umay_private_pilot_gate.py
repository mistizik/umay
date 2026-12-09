"""Dependency-free tests for the private workshop intake gate; fixture-only approvals."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train_umay_4b_sft_qlora as trainer


def to_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")


class PrivatePilotGateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.prepared = self.root / "candidate"
        self.prepared.mkdir()
        self.record = self.root / "review_gate.json"
        self.rows = {}
        self.queue = []
        for split, count in (("train", 240), ("validation", 48)):
            rows = []
            for index in range(count):
                family = ("lookup", "remaining", "absent")[index % 3]
                language = "en" if (index // 3 + index % 3) % 3 == 0 else "tr"
                rows.append({
                    "id": f"{split}/{index}", "scenario_id": f"{split}/{index // 3}",
                    "template_id": f"{split}/{language}/{family}",
                    "language": language, "family": family,
                    "messages": [{"role": "user", "content": f"Fictional fixture {split} row {index}"},
                                 {"role": "assistant", "content": "Fixture label."}],
                })
            self.rows[split] = rows
            samples = {}
            for row in rows:
                samples.setdefault((row["language"], row["family"]), row)
            self.queue.extend({"split": split, "decision": "pending", **row} for row in samples.values())
        self.limits = {
            "max_steps": 1, "max_length": 128, "train_limit": 4, "eval_limit": 4,
            "eval_examples": 4, "loss_chunk_tokens": 16, "allocator_cap_gib": 6.5,
        }

    def fixture(self, *, manifest_changes=None, review_changes=None):
        outputs = {}
        for name, rows in (
            ("train.jsonl", self.rows["train"]), ("validation.jsonl", self.rows["validation"]),
            ("human_review.jsonl", self.queue),
        ):
            payload = b"".join(to_json(row) + b"\n" for row in rows)
            (self.prepared / name).write_bytes(payload)
            outputs[name] = {"bytes": len(payload), "sha256": trainer.digest_bytes(payload)}
        # No actual generator digest, reviewer, or data is represented by this fixture.
        manifest = {
            "schema": "mistizik/workshop-stock-candidate-v2",
            "status": "unreviewed_synthetic_candidate_not_approved_for_training",
            "human_quality_review": "pending", "external_sources": [],
            "privileged_or_private_inputs": False, "generator_sha256": "a" * 64,
            "counts": {
                "train": {"rows": 240, "language": {"tr": 160, "en": 80},
                          "family": {"lookup": 80, "remaining": 80, "absent": 80}},
                "validation": {"rows": 48, "language": {"tr": 32, "en": 16},
                               "family": {"lookup": 16, "remaining": 16, "absent": 16}},
            },
            "review_queue": {"rows": 12}, "outputs": outputs,
            **(manifest_changes or {}),
        }
        manifest_bytes = to_json(manifest)
        manifest_sha = trainer.digest_bytes(manifest_bytes)
        (self.prepared / "manifest.json").write_bytes(manifest_bytes)
        record = {
            "schema": "mistizik/private-pilot-review-v1",
            "scope": "private_stock_card_sft_pilot_only",
            "manifest_sha256": manifest_sha, "generator_sha256": manifest["generator_sha256"],
            "review_queue_sha256": outputs["human_review.jsonl"]["sha256"],
            "human_quality_review": "passed", "rights_review": "passed_for_private_pilot",
            "unresolved_issues": 0, "reviewed_sample_ids": [row["id"] for row in self.queue],
            "limits": {"max_steps": 2, "max_length": 128, "train_limit": 4, "eval_limit": 4,
                       "eval_examples": 4, "loss_chunk_tokens": 16, "allocator_cap_mib": 6656},
            **(review_changes or {}),
        }
        review_bytes = to_json(record)
        self.record.write_bytes(review_bytes)
        pair = (manifest_sha, trainer.digest_bytes(review_bytes))
        return patch.object(trainer, "APPROVED_PRIVATE_PILOT_PAIRS", frozenset({pair}))

    def read_validated(self, review=None, limits=None):
        return trainer.reviewed_training_inputs_with_rows(
            self.prepared, review or self.record, limits if limits is not None else self.limits
        )

    def argv(self):
        return ["--prepared-dir", str(self.prepared), "--review-record", str(self.record),
                *(arg for key, value in self.limits.items() for arg in ("--" + key.replace("_", "-"), str(value)))]

    def test_unsigned_candidate_stops_cli_before_dependencies(self):
        self.fixture()
        completed = subprocess.run(
            [sys.executable, "-S", str(Path(trainer.__file__).resolve()), *self.argv(),
             "--output-dir", str(self.root / "never-written")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("requires reviewed, explicitly approved", completed.stderr)
        self.assertNotIn("ModuleNotFoundError", completed.stderr)
        self.assertFalse((self.root / "never-written").exists())

    def test_approved_fixture_preflight_reports_identity_without_rows(self):
        with self.fixture():
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                trainer.main([*self.argv(), "--preflight"])
            report = json.loads(stdout.getvalue())
            metadata, rows = self.read_validated()
        self.assertEqual(report["status"], "data_preflight_passed")
        self.assertEqual(report["scope"], "private_stock_card_sft_pilot_only")
        self.assertEqual(report["manifest_sha256"], trainer.sha256(self.prepared / "manifest.json"))
        self.assertEqual(report["review_sha256"], trainer.sha256(self.record))
        self.assertNotEqual(report["manifest_sha256"], report["review_sha256"])
        self.assertEqual(metadata[1], {"train": "train.jsonl", "eval": "validation.jsonl"})
        self.assertEqual(tuple(map(len, rows)), (240, 48))
        self.assertNotIn("Fictional fixture", stdout.getvalue())

    def test_same_manifest_without_sidecar_is_denied(self):
        with self.fixture(), self.assertRaisesRegex(ValueError, "requires reviewed"):
            trainer.reviewed_training_inputs(self.prepared, limits=self.limits)

    def test_record_change_even_whitespace_invalidates_pair(self):
        with self.fixture(), self.assertRaisesRegex(ValueError, "requires reviewed"):
            self.record.write_bytes(self.record.read_bytes() + b"\n")
            self.read_validated()

    def test_same_manifest_as_record_is_denied(self):
        self.fixture()
        manifest_bytes = (self.prepared / "manifest.json").read_bytes()
        same = trainer.digest_bytes(manifest_bytes)
        self.record.write_bytes(manifest_bytes)
        with patch.object(trainer, "APPROVED_PRIVATE_PILOT_PAIRS", {(same, same)}):
            with self.assertRaisesRegex(ValueError, "requires reviewed"):
                self.read_validated()

    def test_review_cannot_use_a_wider_scope_or_wrong_manifest(self):
        for changes in ({"scope": "public_release"}, {"manifest_sha256": "9" * 64},
                        {"generator_sha256": "c" * 64}, {"review_queue_sha256": "d" * 64},
                        {"rights_review": "pending"}, {"human_quality_review": "pending"},
                        {"unresolved_issues": 1}):
            with self.subTest(changes=changes), self.fixture(review_changes=changes):
                with self.assertRaisesRegex(ValueError, "does not approve"):
                    self.read_validated()

    def test_raw_manifest_status_must_remain_pending_and_first_party(self):
        for changes in ({"human_quality_review": "passed"}, {"status": "approved"},
                        {"external_sources": ["fixture external"]}, {"privileged_or_private_inputs": True},
                        {"counts": {}}, {"outputs": {}}):
            with self.subTest(changes=changes), self.fixture(manifest_changes=changes):
                with self.assertRaisesRegex(ValueError, "invalid first-party"):
                    self.read_validated()

    def test_queue_coverage_requires_all_twelve_distinct_cases(self):
        with self.fixture(review_changes={"reviewed_sample_ids": [self.queue[0]["id"]] * 12}):
            with self.assertRaisesRegex(ValueError, "all 12"):
                self.read_validated()

    def test_data_change_invalidates_every_bound_file(self):
        for name in ("train.jsonl", "validation.jsonl", "human_review.jsonl"):
            with self.subTest(name=name), self.fixture():
                path = self.prepared / name
                path.write_bytes(path.read_bytes().replace(b"Fictional", b"Rewritten", 1))
                with self.assertRaisesRegex(ValueError, "does not match"):
                    self.read_validated()

    def test_split_leakage_in_ids_scenarios_templates_or_normalized_prompts(self):
        for key in ("id", "scenario_id", "template_id", "prompt"):
            with self.subTest(key=key):
                source = self.rows["train"][-1]
                victim = self.rows["validation"][-1]
                if key == "prompt":
                    old = victim["messages"]
                    user_text = "  " + source["messages"][0]["content"].upper().replace(" ", " \t")
                    victim["messages"] = [{"role": "user", "content": user_text}, old[-1]]
                else:
                    old = victim[key]
                    victim[key] = source[key]
                try:
                    with self.fixture(), self.assertRaisesRegex(ValueError, "splits overlap"):
                        self.read_validated()
                finally:
                    victim["messages" if key == "prompt" else key] = old

    def test_request_limits_refuse_nan_bools_and_overrides(self):
        with self.fixture():
            for overrides in ({"allocator_cap_gib": float("nan")}, {"allocator_cap_gib": 6.51},
                              {"max_steps": 3}, {"max_length": 129}, {"train_limit": True}):
                with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "reviewed private pilot"):
                    self.read_validated(limits={**self.limits, **overrides})
            with self.assertRaisesRegex(ValueError, "requires explicit"):
                self.read_validated(limits={})

    def test_review_cannot_exceed_code_caps(self):
        over = {"max_steps": 5, "max_length": 128, "train_limit": 4, "eval_limit": 4,
                "eval_examples": 4, "loss_chunk_tokens": 16, "allocator_cap_mib": 6656}
        with self.fixture(review_changes={"limits": over}):
            with self.assertRaisesRegex(ValueError, "invalid private pilot review limits"):
                self.read_validated()

    def test_sidecar_inside_prepared_and_symlinked_files_denied(self):
        with self.fixture():
            inside = self.prepared / self.record.name
            inside.write_bytes(self.record.read_bytes())
            with self.assertRaisesRegex(ValueError, "separate"):
                self.read_validated(review=inside)
            alias = self.root / "alias"
            alias.mkdir()
            (alias / self.record.name).symlink_to(self.record)
            with self.assertRaisesRegex(ValueError, "separate"):
                self.read_validated(review=alias / self.record.name)
            training = self.prepared / "train.jsonl"
            moved = self.root / training.name
            training.rename(moved)
            training.symlink_to(moved)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                self.read_validated()

    def test_quarantine_rejected_even_through_alias(self):
        with self.fixture():
            blocked = self.root / "quarantine-data"
            self.prepared.rename(blocked)
            self.prepared.symlink_to(blocked, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "quarantined"):
                self.read_validated()

    def test_legacy_allowlist_does_not_enable_v2_and_synthetic_preflight_survives(self):
        self.fixture()
        digest = trainer.sha256(self.prepared / "manifest.json")
        with patch.object(trainer, "APPROVED_MANIFEST_SHA256", {digest}):
            for kwargs in ({}, {"review_record": self.record, "limits": self.limits}):
                with self.assertRaisesRegex(ValueError, "requires reviewed"):
                    trainer.reviewed_training_inputs(self.prepared, **kwargs)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            trainer.main(["--synthetic-smoke", "--preflight"])
        self.assertEqual(json.loads(out.getvalue())["dataset"], "builtin-synthetic-smoke-v1")


if __name__ == "__main__":
    unittest.main()
