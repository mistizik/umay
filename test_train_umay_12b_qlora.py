import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from train_umay_12b_qlora import attention_mask, encode_conversation, encode_pair, encode_rows, main


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        tokens = []
        for message in messages:
            tokens.extend(([10] if message["role"] == "user" else [20]))
            tokens.extend(ord(char) for char in message["content"])
            tokens.append(2)
        if add_generation_prompt:
            tokens.append(20)
        return tokens


class Umay12BQloraPreparationTests(unittest.TestCase):
    def test_training_split_rejects_partial_assistant_turn_and_accepts_boundary(self):
        row = {"messages": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "BC"}]}
        with self.assertRaisesRegex(ValueError, "train: 1 conversations exceed 6 tokens"):
            encode_rows([row], FakeTokenizer(), 6, "train")
        ids, labels = encode_rows([row], FakeTokenizer(), 7, "train")[0]
        self.assertEqual(len(ids), 7)
        self.assertEqual(labels[-3:], [ord("B"), ord("C"), 2])

    def test_mistral_folds_system_into_last_user_without_supervising_it(self):
        class NemoTokenizer(FakeTokenizer):
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                if messages[0]["role"] == "system":
                    system, *messages = messages
                    if add_generation_prompt:
                        messages[-1] = {**messages[-1], "content": system["content"] + "\n\n" + messages[-1]["content"]}
                return super().apply_chat_template(messages, tokenize, add_generation_prompt)

        original = [{"role": role, "content": text} for role, text in (
            ("system", "S"), ("user", "A"), ("assistant", "B"), ("user", "C"), ("assistant", "D"))]
        tokens, labels = encode_conversation(original, NemoTokenizer(), 128)
        self.assertEqual(tokens.count(ord("S")), 1)
        self.assertGreater(tokens.index(ord("S")), tokens.index(ord("B")))
        self.assertEqual(labels[tokens.index(ord("S"))], -100)
        self.assertEqual([x for x in labels if x in (ord("B"), ord("D"))], [ord("B"), ord("D")])
        self.assertEqual(original[3]["content"], "C")

    def test_masks_prompt_but_keeps_assistant_eos(self):
        ids, labels = encode_pair([1, 2], [1, 2, 9, 3], 8)
        self.assertEqual(ids, [1, 2, 9, 3])
        self.assertEqual(labels, [-100, -100, 9, 3])

    def test_rejects_template_that_does_not_preserve_prompt_prefix(self):
        with self.assertRaisesRegex(ValueError, "chat template changed"):
            encode_pair([1, 2], [1, 7, 2, 3], 8)

    def test_attention_mask_uses_lengths_so_eos_is_not_treated_as_padding(self):
        self.assertEqual(attention_mask([2, 3], 3), [[1, 1, 0], [1, 1, 1]])

    def test_multiturn_masks_user_text_and_keeps_each_assistant_turn(self):
        messages = [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
            {"role": "user", "content": "C"},
            {"role": "assistant", "content": "D"},
        ]
        ids, labels = encode_conversation(messages, FakeTokenizer(), 64)
        self.assertEqual(len(ids), len(labels))
        self.assertNotIn(65, [value for value in labels if value != -100])
        self.assertNotIn(67, [value for value in labels if value != -100])
        self.assertIn(66, labels)
        self.assertIn(68, labels)
        self.assertEqual(labels.count(2), 2)

    def test_multiturn_truncation_without_assistant_target_is_skipped(self):
        messages = [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
        ]
        self.assertIsNone(encode_conversation(messages, FakeTokenizer(), 2))

    def test_cpu_preflight_checks_pinned_split_hashes_without_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            manifest = {"dataset": "Uunan/turkish-knowledge-sft", "revision": "test",
                        "publisher_license": "fixture", "selected": {}}
            for split in ("train", "eval"):
                content = (json.dumps({"messages": []}) + "\n").encode()
                (data / (split + ".jsonl")).write_bytes(content)
                manifest["selected"][split + "_rows"] = 1
                manifest["selected"][split + "_sha256"] = hashlib.sha256(content).hexdigest()
            (data / "audit.json").write_text(json.dumps(manifest), encoding="utf-8")
            output = data / "output"
            args = ["--preflight", "--prepared-dir", str(data), "--work-dir", str(output)]
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                main(args)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "candidate_input_hashes_verified")
            self.assertFalse(output.exists())
            (data / "eval.jsonl").write_bytes(b"tampered")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                main(args)
            self.assertEqual(error.exception.code, 2)
            self.assertIn("hash mismatch", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
