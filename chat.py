#!/usr/bin/env python3
"""Interactive chat using a local Umay LoRA adapter and its pinned base model."""

import argparse
import json
from pathlib import Path


BASE_MODEL = "unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit"
BASE_REVISION = "a8e82a934394c6858f5ee545fa55e1e8cc67065f"
SYSTEM_PROMPT = (
    "You are Umay, a Turkish-English conversational assistant. Reply in the user's "
    "language. Be natural, clear, and concise unless detail is requested. Do not "
    "invent facts when you do not know or are unsure; state uncertainty honestly. "
    "Ask a brief clarifying question when the request is ambiguous."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True,
                        help="Extracted adapter directory (the ZIP's adapter/ folder)")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT)
    args = parser.parse_args()
    config_path = args.adapter_dir / "adapter_config.json"
    if not config_path.is_file():
        parser.error(f"adapter_config.json not found under {args.adapter_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("base_model_name_or_path") != BASE_MODEL:
        parser.error("adapter does not match this repository's pinned base model")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        parser.error("CUDA is required for this 12B quantized base model")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, args.adapter_dir, is_trainable=False)
    model.eval()
    history = []
    print("Umay deneysel sohbeti hazır. /reset temizler, /exit çıkar.")
    while True:
        try:
            prompt = input("Sen> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt == "/exit":
            break
        if prompt == "/reset":
            history.clear()
            print("Sohbet temizlendi.")
            continue
        if not prompt:
            continue
        messages = [{"role": "system", "content": args.system_prompt}, *history,
                    {"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True,
        )
        input_device = model.get_input_embeddings().weight.device
        inputs = {key: value.to(input_device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:],
                                  skip_special_tokens=True).strip()
        print(f"Umay> {answer}\n")
        history.extend(({"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer}))


if __name__ == "__main__":
    main()
