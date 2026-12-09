import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from umay_9b_nf4 import MODEL, QUANTIZATION, RECEIPT, REVISION, SCHEMA, inventory, validate_checkpoint


class SavedCheckpointTests(unittest.TestCase):
    def test_inspect_rejects_tampering_and_unindexed_weights(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            def save(name, data):
                (path / name).write_text(json.dumps(data), encoding="utf-8")

            def write_receipt():
                save(RECEIPT, {"schema": SCHEMA, "model": MODEL, "revision": REVISION, "files": inventory(path)})

            save("config.json", {"quantization_config": {"quant_method": "bitsandbytes", **QUANTIZATION}})
            save("tokenizer.json", {})
            (path / "model-1.safetensors").write_bytes(b"fixture")
            save("model.safetensors.index.json", {"weight_map": {"weight": "model-1.safetensors"}})
            write_receipt()
            self.assertEqual(validate_checkpoint(path)["weight_files"], 1)
            (path / "model-1.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "recorded inventory"):
                validate_checkpoint(path)
            save("model.safetensors.index.json", {"weight_map": {"weight": "missing.safetensors"}})
            write_receipt()
            with self.assertRaisesRegex(ValueError, "shard files"):
                validate_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
