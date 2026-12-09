#!/usr/bin/env python3
"""Prepare the pinned 9B Base in NF4 on a larger GPU, then probe cold loading."""

import argparse
import hashlib
import json
import math
from pathlib import Path


MODEL = "Qwen/Qwen3.5-9B-Base"
REVISION = "68c46c4b3498877f3ef123c856ecfde50c39f404"
SCHEMA = "mistizik/qwen35-9b-nf4-v1"
RECEIPT = "nf4-receipt.json"
GIB = 2**30
QUANTIZATION = {
    "load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "bfloat16",
}


def inventory(directory):
    files = {}
    for path in sorted(directory.iterdir()):
        if path.name == RECEIPT:
            continue
        if path.is_symlink() or not path.is_file() or path.suffix not in {".json", ".safetensors", ".jinja", ".txt"}:
            raise ValueError("checkpoint contains a link, directory or unsupported file")
        with path.open("rb") as stream:
            files[path.name] = {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    return files


def validate_checkpoint(root):
    if root.is_symlink() or not root.is_dir() or (root / RECEIPT).is_symlink():
        raise ValueError("checkpoint and receipt must be local, regular paths")
    receipt = json.loads((root / RECEIPT).read_text(encoding="utf-8"))
    if (receipt.get("schema"), receipt.get("model"), receipt.get("revision")) != (SCHEMA, MODEL, REVISION):
        raise ValueError("checkpoint receipt does not match the pinned 9B Base")
    files = inventory(root)
    if files != receipt.get("files"):
        raise ValueError("checkpoint bytes differ from the recorded inventory")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    quant = config.get("quantization_config", {})
    if any(quant.get(name) != value for name, value in QUANTIZATION.items()) or quant.get("quant_method") != "bitsandbytes":
        raise ValueError("expected serialized bitsandbytes NF4 weights with double quantization")
    weights = {name for name in files if name.endswith(".safetensors")}
    if "model.safetensors.index.json" in files:
        index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
        if set(index["weight_map"].values()) != weights:
            raise ValueError("checkpoint weight index and shard files do not match")
    elif weights != {"model.safetensors"}:
        raise ValueError("checkpoint requires a SafeTensors model or a complete shard index")
    if "tokenizer.json" not in files or not all(files[name]["bytes"] for name in weights):
        raise ValueError("checkpoint is missing its tokenizer or nonempty weight files")
    return {"checkpoint_bytes": sum(item["bytes"] for item in files.values()), "weight_files": len(weights)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "inspect", "probe"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--allocator-cap-gib", type=float, help="probe cap, default 7.75 GiB")
    args = parser.parse_args(argv)
    action, root = args.action, args.checkpoint
    cap = args.allocator_cap_gib
    if cap is not None and (action != "probe" or not math.isfinite(cap) or cap <= 0):
        parser.error("a positive, finite allocator cap applies only to probe")
    report = {"model": MODEL, "revision": REVISION, "action": action}
    try:
        if action == "prepare":
            if root.exists() or root.is_symlink() or any((path / ".git").exists() for path in root.resolve().parents):
                raise ValueError("choose a new checkpoint directory outside Git checkouts")
        else:
            report.update(validate_checkpoint(root))
        if action == "inspect":
            print(json.dumps({**report, "status": "local_checkpoint_inventory_verified"}))
            return
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as exc:
        parser.error(str(exc))

    import bitsandbytes
    import torch
    import transformers
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForCausalLM

    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    free, total = torch.cuda.mem_get_info(0)
    report.update(gpu=torch.cuda.get_device_name(0), free_bytes=free, total_bytes=total,
                  torch=torch.__version__, transformers=transformers.__version__, bitsandbytes=bitsandbytes.__version__)
    if action == "probe":
        cap = 7.75 if cap is None else cap
        if cap * GIB > total:
            parser.error("allocator cap exceeds physical VRAM")
        torch.cuda.set_per_process_memory_fraction(cap * GIB / total, 0)
        report["allocator_cap_gib"] = cap

    common = dict(device_map={"": "cuda:0"}, dtype=torch.bfloat16, attn_implementation="sdpa",
                  use_kernels=False, use_safetensors=True, trust_remote_code=False)
    torch.cuda.reset_peak_memory_stats(0)
    try:
        if action == "prepare":
            root.mkdir(mode=0o700, parents=True)
            model = Qwen3_5ForCausalLM.from_pretrained(
                MODEL, revision=REVISION, quantization_config=BitsAndBytesConfig(**QUANTIZATION), **common)
            model.save_pretrained(root, safe_serialization=True, max_shard_size="2GB")
            AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False).save_pretrained(root)
            receipt = {"schema": SCHEMA, "model": MODEL, "revision": REVISION, "files": inventory(root)}
            (root / RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            report.update(validate_checkpoint(root))
        else:
            model = Qwen3_5ForCausalLM.from_pretrained(root, local_files_only=True, **common)
        torch.cuda.synchronize(0)
    except torch.cuda.OutOfMemoryError:
        print(json.dumps({**report, "status": "cuda_oom",
                          "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                          "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}), flush=True)
        raise
    print(json.dumps({**report, "status": "checkpoint_saved" if action == "prepare" else "gpu_load_completed",
                      "allocated_bytes": torch.cuda.memory_allocated(0),
                      "reserved_bytes": torch.cuda.memory_reserved(0),
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}), flush=True)


if __name__ == "__main__":
    main()
