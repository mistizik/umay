import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import chat
from train_umay_4b_sft_qlora import reviewed_training_inputs


class RuntimePreflightTests(unittest.TestCase):
    def test_synthetic_preflight_runs_without_cuda(self):
        path = Path(__file__).with_name("train_umay_4b_sft_qlora.py")
        result = subprocess.run(
            [sys.executable, "-B", str(path), "--synthetic-smoke", "--preflight"],
            check=True, capture_output=True, text=True,
        )
        data = json.loads(result.stdout)
        self.assertEqual(data["status"], "data_preflight_passed")
        self.assertEqual(data["dataset"], "builtin-synthetic-smoke-v1")
        self.assertNotEqual(data["sha256"]["train"], data["sha256"]["eval"])

    def test_relabeling_manifest_is_not_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text(json.dumps({
                "status": "approved_daily_dialogues_sft"}))
            with self.assertRaisesRegex(ValueError, "explicitly approved"):
                reviewed_training_inputs(root)

    def test_quarantine_alias_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "quarantine-source").mkdir()
            alias = root / "neutral"
            alias.symlink_to(root / "quarantine-source", target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "quarantined"):
                reviewed_training_inputs(alias)


class ChatLoaderTests(unittest.TestCase):
    def run_loader(self, model):
        torch, peft, tr = MagicMock(), MagicMock(), MagicMock()
        with (patch.dict(sys.modules, {"torch": torch, "peft": peft, "transformers": tr}),
              patch.object(sys, "argv", ["chat.py", "--adapter-dir", "."]),
              patch.object(Path, "is_file", return_value=True),
              patch.object(Path, "read_text", return_value=json.dumps({"base_model_name_or_path": model})),
              patch("builtins.input", return_value="/exit"), patch("builtins.print")):
            chat.main()
        return torch, tr

    def test_qwen_uses_training_nf4_config(self):
        model = "Qwen/Qwen3.5-4B-Base"
        torch, tr = self.run_loader(model)
        tr.BitsAndBytesConfig.assert_called_once_with(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        loader = tr.Qwen3_5ForCausalLM.from_pretrained
        self.assertEqual(loader.call_args.args, (model,))
        self.assertEqual(loader.call_args.kwargs["revision"], chat.BASE_REVISIONS[model])
        self.assertIs(loader.call_args.kwargs["quantization_config"], tr.BitsAndBytesConfig.return_value)
        self.assertIs(loader.call_args.kwargs["use_kernels"], False)
        tr.AutoModelForCausalLM.from_pretrained.assert_not_called()

    def test_prequantized_mistral_keeps_existing_loader(self):
        model = "unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit"
        _, tr = self.run_loader(model)
        loader = tr.AutoModelForCausalLM.from_pretrained
        self.assertEqual(loader.call_args.args, (model,))
        self.assertEqual(loader.call_args.kwargs["revision"], chat.BASE_REVISIONS[model])
        self.assertNotIn("quantization_config", loader.call_args.kwargs)
        self.assertNotIn("use_kernels", loader.call_args.kwargs)
        tr.BitsAndBytesConfig.assert_not_called()
