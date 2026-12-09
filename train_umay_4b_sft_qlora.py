#!/usr/bin/env python3
"""Run a bounded, assistant-only Qwen3.5-4B SFT pilot under an 8-GiB cap."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path


MODEL = "Qwen/Qwen3.5-4B-Base"
REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
DATASET = "3nesdeniz/turkish-daily-dialogues-5k"
# Add a digest only after documented human quality and rights review.
APPROVED_MANIFEST_SHA256 = frozenset()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def ids(value):
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif hasattr(value, "ids"):
        value = value.ids
    elif isinstance(value, dict):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value[0] if value and isinstance(value[0], list) else value


def encode_conversation(messages, tokenizer, max_length):
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    assistant_start, message_end = "<|im_start|>assistant\n", "<|im_end|>"
    spans, cursor = [], 0
    while (start := rendered.find(assistant_start, cursor)) >= 0:
        body_start = start + len(assistant_start)
        end = rendered.find(message_end, body_start)
        next_message = rendered.find("<|im_start|>", body_start)
        if end < 0 or (next_message >= 0 and next_message < end):
            raise ValueError("could not identify assistant message boundaries in chat template")
        spans.append((body_start, end + len(message_end)))
        cursor = end + len(message_end)
    if len(spans) != sum(message["role"] == "assistant" for message in messages):
        raise ValueError("assistant message boundaries do not match the input conversation")

    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    full = ids(encoded["input_ids"])
    template_ids = ids(tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, enable_thinking=False
    ))
    if full != template_ids:
        raise ValueError("rendered chat and template tokenization produced different input IDs")
    if len(encoded["offset_mapping"]) != len(full):
        raise ValueError("tokenizer returned a different number of offsets and input IDs")
    labels = [
        token if any(start < finish and end > begin for begin, finish in spans) else -100
        for token, (start, end) in zip(full, encoded["offset_mapping"])
    ]
    full, labels = full[:max_length], labels[:max_length]
    return {"input_ids": full, "labels": labels} if any(x != -100 for x in labels) else None


def prepared_splits(prepared, manifest):
    if manifest.get("dataset") == DATASET:
        selected = manifest["selected"]
        paths = {"train": "train.jsonl", "eval": "eval.jsonl"}
        hashes = {"train": selected["train_sha256"], "eval": selected["eval_sha256"]}
        identity = {"dataset": DATASET, "revision": manifest["revision"]}
    elif manifest.get("status") == "quarantined_chat_sft_candidate_not_human_or_rights_approved":
        outputs = manifest["outputs"]
        paths = {"train": "train.jsonl", "eval": "validation.jsonl"}
        hashes = {"train": outputs[paths["train"]]["sha256"],
                  "eval": outputs[paths["eval"]]["sha256"]}
        identity = {"dataset": "mistizik/umay10-chat-sft-candidate",
                    "source_revisions": manifest["source_revisions"]}
    else:
        raise ValueError("prepared data is not a supported pinned Umay SFT candidate")
    for split, filename in paths.items():
        if sha256(prepared / filename) != hashes[split]:
            raise ValueError(f"prepared {filename} hash does not match its manifest")
    return paths, hashes, identity


def select_synthetic_smoke():
    def example(question, answer):
        return {"messages": [{"role": "user", "content": question},
                             {"role": "assistant", "content": answer}]}
    train = [example("Bir haftada kaç gün var?", "Bir haftada yedi gün var.")]
    evaluation = [example("How many minutes are in an hour?", "There are sixty minutes in an hour.")]
    hashes = {split: hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
              for split, rows in (("train", train), ("eval", evaluation))}
    return train, evaluation, hashes, {"dataset": "builtin-synthetic-smoke-v1"}


def reviewed_training_inputs(prepared):
    prepared = prepared.resolve(strict=True)

    def checked(path):
        path = path.resolve(strict=True)
        if not path.is_relative_to(prepared) or any("quarantine" in x.casefold() for x in path.parts):
            raise ValueError("quarantined or out-of-directory data cannot be used for training")
        return path

    checked(prepared)
    manifest_bytes = checked(prepared / "manifest.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() not in APPROVED_MANIFEST_SHA256:
        raise ValueError("training requires reviewed, explicitly approved prepared data; use --synthetic-smoke to test hardware")
    manifest = json.loads(manifest_bytes)
    if (not isinstance(manifest, dict) or manifest.get("status") != "approved_daily_dialogues_sft"
            or manifest.get("dataset") != DATASET
            or manifest.get("revision") != "ed5f958a1e0d115c74f74e5cdde692ec80e594c0"):
        raise ValueError("training requires reviewed, explicitly approved prepared data; use --synthetic-smoke to test hardware")
    for name in ("train.jsonl", "eval.jsonl"):
        checked(prepared / name)
    paths, hashes, identity = prepared_splits(prepared, manifest)
    return prepared, paths, hashes, identity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prepared-dir", type=Path)
    source.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--allocator-cap-gib", type=float, default=7.75)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--train-limit", type=int, default=32)
    parser.add_argument("--eval-limit", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--eval-examples", type=int, default=16)
    parser.add_argument("--loss-chunk-tokens", type=int, default=16)
    args = parser.parse_args(argv)
    if min(args.allocator_cap_gib, args.max_length, args.train_limit, args.eval_limit,
           args.max_steps, args.eval_examples, args.loss_chunk_tokens) < 1:
        parser.error("all limits must be positive")

    if not args.preflight and args.output_dir is None:
        parser.error("--output-dir is required unless --preflight is set")
    try:
        if args.synthetic_smoke:
            train_rows, eval_rows, hashes, identity = select_synthetic_smoke()
        else:
            prepared, paths, hashes, identity = reviewed_training_inputs(args.prepared_dir)
            if not args.preflight:
                train_rows = read_rows(prepared / paths["train"])
                eval_rows = read_rows(prepared / paths["eval"])
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    if args.preflight:
        print(json.dumps({"status": "data_preflight_passed", **identity, "sha256": hashes}))
        return

    import torch
    import torch.nn.functional as F
    import transformers
    import peft
    import bitsandbytes
    from torch import nn
    from torch.utils.checkpoint import checkpoint
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForCausalLM

    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")

    random.seed(42)
    torch.manual_seed(42)
    free, total = torch.cuda.mem_get_info(0)
    fraction = args.allocator_cap_gib / (total / 2**30)
    if fraction > 1:
        parser.error("allocator cap exceeds physical GPU memory")
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if not tokenizer.chat_template:
        parser.error("pinned base tokenizer has no chat template")

    random.Random(42).shuffle(train_rows)
    train_rows, eval_rows = train_rows[:args.train_limit], eval_rows[:args.eval_limit]
    train = [x for row in train_rows if (x := encode_conversation(row["messages"], tokenizer, args.max_length))]
    evaluation = [x for row in eval_rows if (x := encode_conversation(row["messages"], tokenizer, args.max_length))]
    if not train or not evaluation:
        parser.error("tokenization left no train or evaluation examples")
    if not all(any(token != -100 for token in item["labels"]) for item in train + evaluation):
        raise AssertionError("assistant-only supervision is empty")

    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    started = time.time()
    model = Qwen3_5ForCausalLM.from_pretrained(
        MODEL, revision=REVISION, quantization_config=quant, torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, low_cpu_mem_usage=True, attn_implementation="sdpa",
        use_kernels=False,  # Keep optional Hub kernels out of the offline baseline.
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    module_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    targets = [name for name in ("q_proj", "v_proj", "in_proj_qkv", "out_proj") if name in module_names]
    if not targets:
        raise RuntimeError("no supported Qwen attention projection found for LoRA")
    model = get_peft_model(model, LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", target_modules=targets,
    ))
    core = model.get_base_model()
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)

    def loss_for(item, training):
        input_ids = torch.tensor([item["input_ids"]], device="cuda:0")
        labels = torch.tensor([item["labels"]], device="cuda:0")[:, 1:]
        hidden = core.model(input_ids=input_ids, use_cache=False).last_hidden_state[:, :-1, :]
        losses = []
        for start in range(0, labels.shape[1], args.loss_chunk_tokens):
            h = hidden[:, start:start + args.loss_chunk_tokens, :]
            target = labels[:, start:start + args.loss_chunk_tokens]

            def chunk_loss(states, expected):
                logits = core.lm_head(states).float()
                return F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), expected.reshape(-1),
                    ignore_index=-100, reduction="sum",
                )

            if training:
                losses.append(checkpoint(chunk_loss, h, target, use_reentrant=False))
            else:
                losses.append(chunk_loss(h, target))
        count = labels.ne(-100).sum()
        return torch.stack(losses).sum() / count

    def evaluate():
        model.eval()
        total_loss, total_tokens = 0.0, 0
        with torch.no_grad():
            for item in evaluation[:args.eval_examples]:
                count = sum(value != -100 for value in item["labels"][1:])
                total_loss += float(loss_for(item, False)) * count
                total_tokens += count
        model.train()
        return {"assistant_tokens": total_tokens, "masked_token_cross_entropy": total_loss / total_tokens}

    before = evaluate()
    order = list(range(len(train)))
    random.Random(42).shuffle(order)
    model.train()
    steps, recent = 0, []
    torch.cuda.reset_peak_memory_stats(0)
    for index in order:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(train[index], True)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite assistant-only training loss")
        loss.backward()
        if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in params):
            raise FloatingPointError("non-finite LoRA gradient")
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        steps += 1
        recent.append(float(loss.detach()))
        if steps >= args.max_steps:
            break
    torch.cuda.synchronize()
    after = evaluate()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    adapter = args.output_dir / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    tokenizer.save_pretrained(adapter)
    report = {
        "status": "synthetic_hardware_smoke_completed" if args.synthetic_smoke else "bounded_sft_pilot_completed",
        "model": MODEL, "model_revision": REVISION,
        **identity,
        "training_data_sha256": hashes["train"],
        "evaluation_data_sha256": hashes["eval"],
        "runtime": {"torch": torch.__version__, "transformers": transformers.__version__,
                    "peft": peft.__version__, "bitsandbytes": bitsandbytes.__version__},
        "gpu": torch.cuda.get_device_name(0), "physical_vram_gib": round(total / 2**30, 3),
        "free_before_gib": round(free / 2**30, 3), "allocator_cap_gib": round(total * fraction / 2**30, 3),
        "sequence_length_limit": args.max_length, "lora_targets": targets,
        "train_examples_tokenized": len(train), "eval_examples_tokenized": len(evaluation),
        "optimizer_steps": steps, "train_loss_mean": sum(recent) / len(recent),
        "eval_before": before, "eval_after": after,
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(0) / 2**30, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(0) / 2**30, 3),
        "elapsed_seconds": round(time.time() - started, 1),
        "limitations": [
            "QLoRA on a pretrained base is an adapter experiment, not a from-scratch Umay model.",
            "The allocator cap is not a substitute for physical VRAM measurement.",
            "Same-source masked loss does not establish human-rated chat quality or generalization.",
            "The bilingual candidate remains quarantined pending human language review and rights/attribution review.",
        ],
    }
    report_path = args.output_dir / "pilot-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
