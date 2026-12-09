#!/usr/bin/env python3
"""Run a bounded, assistant-only Qwen3.5-4B SFT pilot under an 8-GiB cap."""

import argparse
import hashlib
import json
import math
import platform
import random
import re
import subprocess
import time
import unicodedata
from collections import Counter
from pathlib import Path

import natural72_gate


MODEL = "Qwen/Qwen3.5-4B-Base"
REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
DATASET = "3nesdeniz/turkish-daily-dialogues-5k"
# Add a digest only after documented human quality and rights review.
APPROVED_MANIFEST_SHA256 = frozenset()

WORKSHOP_SCHEMA = "mistizik/workshop-stock-candidate-v2"
WORKSHOP_STATUS = "unreviewed_synthetic_candidate_not_approved_for_training"
PRIVATE_REVIEW_SCHEMA = "mistizik/private-pilot-review-v1"
PRIVATE_PILOT_SCOPE = "private_stock_card_sft_pilot_only"
REVIEW_RECORD_NAME = "review_gate.json"
# Add a (manifest SHA-256, separate review SHA-256) pair only after documented human review.
APPROVED_PRIVATE_PILOT_PAIRS = frozenset({
    ("fc05122470eb056bd94443743b19f4c60009c927e93397afeb52771b727e40b9",
     "d54e859c917d08e4ce94117a7018c76bc15e9905de55b613064abcba204bed48"),
})
PRIVATE_REVIEW_LIMITS = {
    "max_steps": 4, "max_length": 128, "train_limit": 32, "eval_limit": 32,
    "eval_examples": 16, "loss_chunk_tokens": 16, "allocator_cap_mib": 6656,
}
WORKSHOP_FAMILIES = ("lookup", "remaining", "absent")
WORKSHOP_COUNTS = {
    split: {"rows": size, "language": {"tr": size * 2 // 3, "en": size // 3},
            "family": dict.fromkeys(WORKSHOP_FAMILIES, size // 3)}
    for split, size in (("train", 240), ("validation", 48))
}
TRAINING_NOT_APPROVED = (
    "training requires reviewed, explicitly approved prepared data; use --synthetic-smoke to test hardware"
)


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


def encode_splits(train_rows, eval_rows, tokenizer, max_length, *, require_complete=False):
    limit = None if require_complete else max_length
    splits = [
        [item for row in rows if (item := encode_conversation(row["messages"], tokenizer, limit))]
        for rows in (train_rows, eval_rows)
    ]
    if require_complete:
        if (len(splits[0]), len(splits[1])) != (len(train_rows), len(eval_rows)):
            raise ValueError("natural72 requires assistant supervision in every selected row")
        train_over, monitor_over = (
            sum(len(item["input_ids"]) > max_length for item in split) for split in splits
        )
        if train_over or monitor_over:
            raise ValueError(
                f"natural72 exceeds {max_length} tokens in {train_over} TRAIN and {monitor_over} MONITOR rows"
            )
    return splits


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


def digest_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def private_json(blob, label):
    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    try:
        return json.loads(blob.decode("utf-8"), object_pairs_hook=unique_keys)
    except (ValueError, RecursionError):
        raise ValueError(f"invalid {label} JSON") from None


def regular_file_bytes(path, max_bytes, label):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file, not a symlink")
    with path.open("rb") as stream:
        payload = stream.read(max_bytes + 1)
    if not payload or len(payload) > max_bytes:
        raise ValueError(f"{label} is empty or too large")
    return payload


def contains_quarantine(path):
    return any("quarantine" in part.casefold() for part in path.parts)


def validate_private_limits(limits, requested):
    if not isinstance(limits, dict) or set(limits) != set(PRIVATE_REVIEW_LIMITS):
        raise ValueError("invalid private pilot review limits")
    for key, ceiling in PRIVATE_REVIEW_LIMITS.items():
        if type(limits[key]) is not int or not 1 <= limits[key] <= ceiling:
            raise ValueError("invalid private pilot review limits")
    request_keys = (set(limits) - {"allocator_cap_mib"}) | {"allocator_cap_gib"}
    if not isinstance(requested, dict) or set(requested) != request_keys:
        raise ValueError("private pilot requires explicit training limits")
    for key, allowed in limits.items():
        if key == "allocator_cap_mib":
            gib = requested["allocator_cap_gib"]
            if type(gib) not in (float, int) or not 1 <= gib <= allowed / 1024:
                raise ValueError("allocator cap exceeds reviewed private pilot limits")
        elif type(requested[key]) is not int or not 1 <= requested[key] <= allowed:
            raise ValueError("requested training exceeds reviewed private pilot limits")


def checked_workshop_rows(files, reviewed_ids):
    row_keys = {"id", "scenario_id", "template_id", "language", "family", "messages"}
    rows_by_split, split_keys, indexed = {}, {}, {}
    for split, expected in WORKSHOP_COUNTS.items():
        rows = [private_json(line, f"workshop {split} row")
                for line in files[f"{split}.jsonl"].splitlines()]
        if len(rows) != expected["rows"]:
            raise ValueError("invalid workshop split row count")
        unique = {key: set() for key in ("id", "scenario_id", "template_id", "prompt")}
        for row in rows:
            if not isinstance(row, dict) or row.keys() != row_keys or any(
                not isinstance(row[key], str) or not row[key].strip() for key in row_keys - {"messages"}
            ):
                raise ValueError("invalid workshop row")
            messages = row["messages"]
            if not isinstance(messages, list) or len(messages) != 2 or any(
                not isinstance(turn, dict) or turn.keys() != {"role", "content"} or turn["role"] != role
                or not isinstance(turn["content"], str) or not turn["content"].strip()
                or any(marker in turn["content"] for marker in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"))
                for turn, role in zip(messages, ("user", "assistant"))
            ):
                raise ValueError("invalid workshop conversation")
            prompt = " ".join(unicodedata.normalize("NFKC", messages[0]["content"]).casefold().split())
            if row["id"] in unique["id"] or prompt in unique["prompt"]:
                raise ValueError("duplicate workshop row ID or prompt")
            for key in ("id", "scenario_id", "template_id"):
                unique[key].add(row[key])
            unique["prompt"].add(prompt)
            indexed[split, row["id"]] = row
        for key in ("language", "family"):
            if Counter(row[key] for row in rows) != expected[key]:
                raise ValueError("invalid workshop split distribution")
        rows_by_split[split], split_keys[split] = rows, unique
    if any(split_keys["train"][key] & split_keys["validation"][key] for key in split_keys["train"]):
        raise ValueError("workshop training and validation splits overlap")

    queue = [private_json(line, "workshop review queue row")
             for line in files["human_review.jsonl"].splitlines()]
    strata, ids_in_queue = set(), []
    for sample in queue:
        if (not isinstance(sample, dict) or sample.keys() != row_keys | {"split", "decision"}
                or sample["decision"] != "pending" or not isinstance(sample["split"], str)
                or not isinstance(sample["id"], str)
                or indexed.get((sample["split"], sample["id"])) != {key: sample[key] for key in row_keys}):
            raise ValueError("workshop review queue does not match the candidate rows")
        strata.add((sample["split"], sample["language"], sample["family"]))
        ids_in_queue.append(sample["id"])
    if (len(queue) != 12 or len(strata) != 12 or not isinstance(reviewed_ids, list)
            or len(reviewed_ids) != 12 or not all(isinstance(key, str) for key in reviewed_ids)
            or set(reviewed_ids) != set(ids_in_queue)):
        raise ValueError("private pilot review must cover all 12 workshop review samples")
    return rows_by_split["train"], rows_by_split["validation"]


def reviewed_workshop_inputs(prepared, manifest_bytes, manifest_sha, review_record, limits):
    if review_record is None:
        raise ValueError(TRAINING_NOT_APPROVED)
    record = Path(review_record)
    resolved_record = record.resolve(strict=True)
    if (record.name != REVIEW_RECORD_NAME or resolved_record.name != REVIEW_RECORD_NAME
            or record.absolute() != resolved_record or resolved_record.is_relative_to(prepared)
            or contains_quarantine(record) or contains_quarantine(resolved_record)):
        raise ValueError("private pilot requires a separate, non-quarantined review_gate.json")
    review_bytes = regular_file_bytes(resolved_record, 64 * 1024, "review record")
    review_sha = digest_bytes(review_bytes)
    if review_sha == manifest_sha or (manifest_sha, review_sha) not in APPROVED_PRIVATE_PILOT_PAIRS:
        raise ValueError(TRAINING_NOT_APPROVED)

    manifest = private_json(manifest_bytes, "workshop manifest")
    review = private_json(review_bytes, "review record")
    filenames = ("train.jsonl", "validation.jsonl", "human_review.jsonl")
    if (not isinstance(manifest, dict) or manifest.get("schema") != WORKSHOP_SCHEMA
            or manifest.get("status") != WORKSHOP_STATUS or manifest.get("external_sources") != []
            or manifest.get("privileged_or_private_inputs") is not False
            or manifest.get("human_quality_review") != "pending"
            or not re.fullmatch("[0-9a-f]{64}", str(manifest.get("generator_sha256")))
            or manifest.get("counts") != WORKSHOP_COUNTS
            or not isinstance(manifest.get("review_queue"), dict)
            or manifest["review_queue"].get("rows") != 12
            or not isinstance(manifest.get("outputs"), dict)
            or set(manifest["outputs"]) != set(filenames)):
        raise ValueError("invalid first-party workshop candidate manifest")
    queue_metadata = manifest["outputs"]["human_review.jsonl"]
    if (not isinstance(queue_metadata, dict) or not isinstance(review, dict)
            or review.get("schema") != PRIVATE_REVIEW_SCHEMA
            or review.get("scope") != PRIVATE_PILOT_SCOPE or review.get("manifest_sha256") != manifest_sha
            or review.get("generator_sha256") != manifest["generator_sha256"]
            or review.get("review_queue_sha256") != queue_metadata.get("sha256")
            or review.get("human_quality_review") != "passed"
            or review.get("rights_review") != "passed_for_private_pilot"
            or type(review.get("unresolved_issues")) is not int or review["unresolved_issues"] != 0):
        raise ValueError("private pilot review does not approve this exact workshop candidate")
    validate_private_limits(review.get("limits"), limits)

    files = {}
    for name in filenames:
        path = prepared / name
        payload = regular_file_bytes(path, 2 * 1024 * 1024, "workshop " + name)
        metadata = manifest["outputs"][name]
        if (not isinstance(metadata, dict) or metadata.keys() != {"bytes", "sha256"}
                or type(metadata["bytes"]) is not int or len(payload) != metadata["bytes"]
                or digest_bytes(payload) != metadata["sha256"]):
            raise ValueError(f"workshop {name} does not match its manifest")
        files[name] = payload
    rows = checked_workshop_rows(files, review.get("reviewed_sample_ids"))
    paths = {"train": "train.jsonl", "eval": "validation.jsonl"}
    hashes = {split: manifest["outputs"][name]["sha256"] for split, name in paths.items()}
    identity = {"dataset": WORKSHOP_SCHEMA, "scope": PRIVATE_PILOT_SCOPE,
                "manifest_sha256": manifest_sha, "review_sha256": review_sha}
    return (prepared, paths, hashes, identity), rows


def reviewed_training_inputs_with_rows(prepared, review_record=None, limits=None):
    supplied = Path(prepared)
    prepared = supplied.resolve(strict=True)
    if contains_quarantine(supplied) or contains_quarantine(prepared):
        raise ValueError("quarantined data cannot be used for training")

    def checked(path):
        path = path.resolve(strict=True)
        if not path.is_relative_to(prepared) or contains_quarantine(path):
            raise ValueError("quarantined or out-of-directory data cannot be used for training")
        return path

    manifest_file = prepared / "manifest.json"
    manifest_bytes = regular_file_bytes(checked(manifest_file), 1024 * 1024, "prepared data manifest")
    manifest_sha = digest_bytes(manifest_bytes)
    if any(manifest_sha == candidate_sha for candidate_sha, _ in APPROVED_PRIVATE_PILOT_PAIRS):
        if supplied.absolute() != prepared or manifest_file.is_symlink():
            raise ValueError("workshop paths must not use symlinks or indirect paths")
        return reviewed_workshop_inputs(prepared, manifest_bytes, manifest_sha, review_record, limits)
    if review_record is not None and Path(review_record).name == natural72_gate.REVIEW_NAME:
        (prepared, _, hashes, identity), rows = natural72_gate.reviewed_inputs(
            supplied, review_record, limits, model=MODEL, revision=REVISION,
        )
        return (prepared, {"train": "train.jsonl", "eval": "monitor.jsonl"}, hashes, identity), rows
    if review_record is not None or manifest_sha not in APPROVED_MANIFEST_SHA256:
        raise ValueError(TRAINING_NOT_APPROVED)
    manifest = private_json(manifest_bytes, "prepared data manifest")
    if (not isinstance(manifest, dict) or manifest.get("status") != "approved_daily_dialogues_sft"
            or manifest.get("dataset") != DATASET
            or manifest.get("revision") != "ed5f958a1e0d115c74f74e5cdde692ec80e594c0"):
        raise ValueError(TRAINING_NOT_APPROVED)
    for name in ("train.jsonl", "eval.jsonl"):
        checked(prepared / name)
    paths, hashes, identity = prepared_splits(prepared, manifest)
    return (prepared, paths, hashes, {**identity, "manifest_sha256": manifest_sha}), None


def reviewed_training_inputs(prepared, review_record=None, limits=None):
    metadata, _ = reviewed_training_inputs_with_rows(prepared, review_record, limits)
    return metadata


def check_motherpc():
    if "microsoft" not in platform.release().casefold():
        raise ValueError("execute only from MOTHERPC's WSL; no fallback machine or automatic restart")
    try:
        host = subprocess.run(
            ["/mnt/c/Windows/System32/hostname.exe"], check=True,
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("could not verify Windows host; stop without retrying") from exc
    if host.casefold() != "motherpc":
        raise ValueError("Windows host is not MOTHERPC; stop without retrying")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prepared-dir", type=Path)
    source.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--review-record", type=Path, help="separate private review_gate.json or natural72-review.json")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--allocator-cap-gib", type=float, default=7.75)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--train-limit", type=int, default=32)
    parser.add_argument("--eval-limit", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--eval-examples", type=int, default=16)
    parser.add_argument("--loss-chunk-tokens", type=int, default=16)
    args = parser.parse_args(argv)
    if not math.isfinite(args.allocator_cap_gib) or min(
           args.allocator_cap_gib, args.max_length, args.train_limit, args.eval_limit,
           args.max_steps, args.eval_examples, args.loss_chunk_tokens) < 1:
        parser.error("all limits must be finite and positive")

    if not args.preflight and args.output_dir is None:
        parser.error("--output-dir is required unless --preflight is set")
    try:
        if args.synthetic_smoke:
            if args.review_record is not None:
                parser.error("--review-record is only supported with --prepared-dir")
            train_rows, eval_rows, hashes, identity = select_synthetic_smoke()
        else:
            limits = {key: getattr(args, key) for key in
                      ("max_steps", "max_length", "train_limit", "eval_limit",
                       "eval_examples", "loss_chunk_tokens", "allocator_cap_gib")}
            (prepared, paths, hashes, identity), verified_rows = reviewed_training_inputs_with_rows(
                args.prepared_dir, args.review_record, limits
            )
            if verified_rows is not None:
                train_rows, eval_rows = verified_rows
            elif not args.preflight:
                train_rows = read_rows(prepared / paths["train"])
                eval_rows = read_rows(prepared / paths["eval"])
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    if args.preflight:
        print(json.dumps({"status": "data_preflight_passed", **identity, "sha256": hashes}))
        return

    natural72 = identity["dataset"] == natural72_gate.SCHEMA
    if natural72:
        try:
            check_motherpc()
        except ValueError as exc:
            parser.error(str(exc))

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
    if natural72 and transformers.__version__ != natural72_gate.TRANSFORMERS_VERSION:
        parser.error(f"natural72 requires Transformers {natural72_gate.TRANSFORMERS_VERSION}")

    random.seed(42)
    torch.manual_seed(42)
    free, total = torch.cuda.mem_get_info(0)
    fraction = args.allocator_cap_gib / (total / 2**30)
    if fraction > 1:
        parser.error("allocator cap exceeds physical GPU memory")
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=natural72)
    if not tokenizer.chat_template:
        parser.error("pinned base tokenizer has no chat template")

    random.Random(42).shuffle(train_rows)
    train_rows, eval_rows = train_rows[:args.train_limit], eval_rows[:args.eval_limit]
    try:
        train, evaluation = encode_splits(
            train_rows, eval_rows, tokenizer, args.max_length, require_complete=natural72,
        )
    except ValueError as exc:
        parser.error(str(exc))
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
        local_files_only=natural72,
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
            "The private natural72 pilot is limited to its approved development scope." if natural72 else
            "The bilingual candidate remains quarantined pending human language review and rights/attribution review.",
        ],
    }
    report_path = args.output_dir / "pilot-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
