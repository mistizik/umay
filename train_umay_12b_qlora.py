#!/usr/bin/env python3
"""Reproduce a bounded Mistral NeMo 12B QLoRA research pilot."""

import argparse
import hashlib
import json
import random
import shutil
import time
import zipfile
from pathlib import Path

MODEL = "unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit"
MODEL_REVISION = "a8e82a934394c6858f5ee545fa55e1e8cc67065f"


def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_jsonl(path, limit):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for _, line in zip(range(limit), file)]


def token_ids(value):
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, dict):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return list(value)


def encode_pair(prompt, full, max_length):
    prompt, full = token_ids(prompt), token_ids(full)
    if full[:len(prompt)] != prompt:
        raise ValueError("chat template changed between prompt and full conversation")
    if len(prompt) >= max_length:
        return None
    ids = full[:max_length]
    labels = [-100] * min(len(prompt), len(ids)) + ids[len(prompt):]
    if not any(value != -100 for value in labels):
        return None
    return ids, labels


def encode_conversation(messages, tokenizer, max_length):
    """Train only on assistant turns while preserving all prior dialogue context."""
    if messages and messages[0].get("role") == "system":
        # Pinned NeMo inserts the system text at the last user turn only during generation.
        original = messages
        messages = list(original[1:])
        last_user = next((i for i in range(len(messages) - 1, -1, -1)
                          if messages[i].get("role") == "user"), None)
        if last_user is None:
            raise ValueError("system message requires a user turn")
        messages[last_user] = {**messages[last_user],
                               "content": original[0]["content"] + "\n\n" + messages[last_user]["content"]}
        native = token_ids(tokenizer.apply_chat_template(
            original[:last_user + 2], tokenize=True, add_generation_prompt=True
        ))
        folded = token_ids(tokenizer.apply_chat_template(
            messages[:last_user + 1], tokenize=True, add_generation_prompt=True
        ))
        if native != folded:
            raise ValueError("folded system prompt differs from native generation prompt")
    full = token_ids(tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False
    ))
    labels = [-100] * len(full)
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        prompt = token_ids(tokenizer.apply_chat_template(
            messages[:index], tokenize=True, add_generation_prompt=True
        ))
        through_turn = token_ids(tokenizer.apply_chat_template(
            messages[:index + 1], tokenize=True, add_generation_prompt=False
        ))
        if through_turn[:len(prompt)] != prompt:
            raise ValueError("chat template changed between conversation turns")
        if full[:len(through_turn)] != through_turn:
            raise ValueError("chat template changed when appending later turns")
        labels[len(prompt):len(through_turn)] = full[len(prompt):len(through_turn)]
    ids, labels = full[:max_length], labels[:max_length]
    if not any(label != -100 for label in labels):
        return None
    return ids, labels


def encode_rows(rows, tokenizer, max_length, split):
    encoded, too_long, no_target, longest = [], 0, 0, 0
    for row in rows:
        example = encode_conversation(row["messages"], tokenizer, None)
        if example is None:
            no_target += 1
            continue
        length = len(example[0])
        longest = max(longest, length)
        if length > max_length:
            too_long += 1
        else:
            encoded.append(example)
    if too_long or no_target:
        raise ValueError(f"{split}: {too_long} conversations exceed {max_length} tokens (longest {longest}); "
                         f"{no_target} have no assistant targets")
    if not encoded:
        raise ValueError(f"{split}: no conversations to encode")
    return encoded


def attention_mask(lengths, width):
    return [[int(position < length) for position in range(width)] for length in lengths]


def collate(batch, pad_id):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    ids, labels = zip(*batch)
    input_ids = pad_sequence(ids, batch_first=True, padding_value=pad_id)
    targets = pad_sequence(labels, batch_first=True, padding_value=-100)
    attention = torch.tensor(attention_mask([len(row) for row in ids], input_ids.shape[1]))
    return {
        "input_ids": input_ids,
        "attention_mask": attention,
        "labels": targets,
    }


def evaluate(model, data, pad_id, limit):
    import torch

    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for item in data[:limit]:
            batch = {k: v.to("cuda") for k, v in collate([item], pad_id).items()}
            result = model(**batch)
            count = int(batch["labels"].ne(-100).sum())
            total_loss += float(result.loss) * count
            total_tokens += count
    model.train()
    return {"assistant_tokens": total_tokens, "masked_token_cross_entropy": total_loss / total_tokens}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, help="new private output directory")
    parser.add_argument("--preflight", action="store_true", help="verify the candidate manifest and split hashes without CUDA")
    parser.add_argument("--tokenizer-preflight", action="store_true", help="also check complete conversations with the pinned tokenizer without CUDA")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--eval-examples", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, help="optimizer-step budget for the run")
    args = parser.parse_args(argv)
    if args.max_length < 8 or args.max_steps is not None and args.max_steps < 1:
        parser.error("max length must be at least 8 and max steps, when set, must be positive")
    if any(value is not None and value < 1 for value in (args.train_limit, args.eval_limit, args.eval_examples)):
        parser.error("train/eval limits must be positive")
    if not (args.preflight or args.tokenizer_preflight) and (args.work_dir is None or args.max_steps is None):
        parser.error("training requires --work-dir and an explicit --max-steps budget")
    if args.work_dir and (args.work_dir.exists() or args.work_dir.is_symlink()):
        parser.error("work directory already exists; choose a new path")

    prepared = args.prepared_dir
    manifest_path = prepared / "audit.json"
    if not manifest_path.is_file():
        manifest_path = prepared / "manifest.json"
    train_path, eval_path = prepared / "train.jsonl", prepared / "eval.jsonl"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        parser.error(f"cannot read the candidate manifest: {exc}")
    if manifest.get("dataset") == "Ethosoft/TR-DocVQA-Synth":
        selected = {
            "train_rows": manifest["selection"]["train_rows"],
            "eval_rows": manifest["selection"]["validation_rows"],
            "train_sha256": manifest["outputs"]["train.jsonl"]["sha256"],
            "eval_sha256": manifest["outputs"]["eval.jsonl"]["sha256"],
        }
        dataset_license = manifest["dataset_license_claim"]
    elif manifest.get("dataset") == "Uunan/turkish-knowledge-sft":
        selected = manifest["selected"]
        dataset_license = manifest["publisher_license"]
    elif manifest.get("dataset") == "3nesdeniz/turkish-daily-dialogues-5k":
        selected = manifest["selected"]
        dataset_license = manifest["dataset_license_claim"]
    elif manifest.get("dataset") == "mistizik/umay-bilingual-nemo-short":
        if not (args.preflight or args.tokenizer_preflight):
            parser.error("the bilingual NeMo candidate is pending review; only preflight is available")
        selected = manifest["selected"]
        dataset_license = manifest["dataset_license_claim"]
    else:
        parser.error("prepared data is not a recognized, pinned Turkish SFT candidate")
    for path, key in ((train_path, "train_sha256"), (eval_path, "eval_sha256")):
        if not path.is_file() or sha256_file(path) != selected[key]:
            parser.error(f"prepared data missing or hash mismatch: {path.name}")
    train_limit = args.train_limit or selected["train_rows"]
    eval_limit = args.eval_limit or selected["eval_rows"]
    provenance = {"base_model": MODEL, "base_revision": MODEL_REVISION,
                  "dataset": manifest["dataset"], "dataset_revision": manifest["revision"],
                  "candidate_manifest_sha256": sha256_file(manifest_path),
                  "dataset_train_sha256": selected["train_sha256"],
                  "dataset_eval_sha256": selected["eval_sha256"]}
    if args.preflight and not args.tokenizer_preflight:
        print(json.dumps({"status": "candidate_input_hashes_verified", **provenance}))
        return

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        train = encode_rows(read_jsonl(train_path, train_limit), tokenizer, args.max_length, "train")
        evaluation = encode_rows(read_jsonl(eval_path, eval_limit), tokenizer, args.max_length, "eval")
    except ValueError as exc:
        parser.error(str(exc))
    if args.tokenizer_preflight:
        print(json.dumps({"status": "complete_conversations_verified", **provenance,
                          "train_rows": len(train), "eval_rows": len(evaluation),
                          "train_max_tokens": max(len(ids) for ids, _ in train),
                          "eval_max_tokens": max(len(ids) for ids, _ in evaluation)}))
        return

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")
    args.work_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
    random.seed(42)
    torch.manual_seed(42)
    train = [tuple(torch.tensor(part, dtype=torch.long) for part in example) for example in train]
    evaluation = [tuple(torch.tensor(part, dtype=torch.long) for part in example) for example in evaluation]

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=MODEL_REVISION,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    ))

    baseline = evaluate(model, evaluation, tokenizer.pad_token_id, args.eval_examples)
    loader = DataLoader(
        train, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(42),
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0.01)
    accumulation = 8
    optimizer.zero_grad(set_to_none=True)
    losses, steps, started = [], 0, time.time()
    for index, batch in enumerate(loader):
        batch = {k: v.to("cuda") for k, v in batch.items()}
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at row {index}")
        group_start = index // accumulation * accumulation
        group_size = min(accumulation, len(loader) - group_start)
        (loss / group_size).backward()
        losses.append(float(loss.detach()))
        end_of_data = index + 1 == len(loader)
        if (index + 1) % accumulation == 0 or end_of_data:
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
            if steps % 25 == 0:
                print(json.dumps({"step": steps, "rows": index + 1,
                                  "loss_recent": sum(losses[-25:]) / len(losses[-25:]),
                                  "elapsed_seconds": round(time.time() - started, 1)}), flush=True)
            if steps >= args.max_steps:
                break

    after = evaluate(model, evaluation, tokenizer.pad_token_id, args.eval_examples)
    adapter = args.work_dir / "adapter"
    adapter.mkdir(exist_ok=True)
    model.save_pretrained(adapter, safe_serialization=True)
    tokenizer.save_pretrained(adapter)
    shutil.copyfile(manifest_path, args.work_dir / "dataset-audit.json")
    notice = prepared / "DATASET-NOTICE.txt"
    if notice.is_file():
        shutil.copyfile(notice, args.work_dir / notice.name)

    report = {
        "status": "experimental_12b_qlora_adapter_not_release_ready",
        **provenance,
        "base_license": "Upstream model license and notices apply; an adapter cannot replace them.",
        "dataset_license_claim": dataset_license,
        "dataset_task_scope": manifest.get("task_scope"),
        "train_rows_tokenized": len(train),
        "eval_rows_tokenized": len(evaluation),
        "max_length": args.max_length,
        "gradient_accumulation": accumulation,
        "optimizer_steps": steps,
        "mean_training_loss": sum(losses) / len(losses),
        "baseline_eval": baseline,
        "after_eval": after,
        "elapsed_seconds": round(time.time() - started, 1),
        "gpu": torch.cuda.get_device_name(0),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(0) / 2**30, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(0) / 2**30, 3),
        "limitations": [
            "Synthetic source and publisher-declared license; no independent legal or human language review.",
            "Same-source masked validation loss is not general conversational quality.",
            "A single adapter run does not establish improvement, 8-GiB feasibility, or 128k behavior.",
            "This adapter is not a standalone model and does not supersede upstream model licensing.",
        ],
    }
    report_path = args.work_dir / "pilot-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    archive_path = args.work_dir / "umay-12b-qlora-adapter.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(adapter.rglob("*")):
            if path.is_file():
                archive.write(path, Path("adapter") / path.relative_to(adapter))
        archive.write(report_path, report_path.name)
        archive.write(args.work_dir / "dataset-audit.json", "dataset-audit.json")
        if (args.work_dir / "DATASET-NOTICE.txt").is_file():
            archive.write(args.work_dir / "DATASET-NOTICE.txt", "DATASET-NOTICE.txt")
    print(json.dumps({"archive": str(archive_path), "sha256": sha256_file(archive_path),
                      "bytes": archive_path.stat().st_size}, ensure_ascii=False), flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
