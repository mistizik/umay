#!/usr/bin/env python3
"""Interactive chat using a local Umay LoRA adapter and its pinned base model."""

import argparse
import json
from pathlib import Path


QWEN_BASE_MODEL = "Qwen/Qwen3.5-4B-Base"
NEMO_BASE_MODEL = "unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit"
BASE_REVISIONS = {
    NEMO_BASE_MODEL: "a8e82a934394c6858f5ee545fa55e1e8cc67065f",
    QWEN_BASE_MODEL: "1001bb4d826a52d1f399e183466143f4da7b741b",
}
SYSTEM_PROMPT = (
    "You are Umay, a Turkish-English conversational assistant. Reply in the user's "
    "language. Be natural, clear, and concise unless detail is requested. Do not "
    "invent facts when you do not know or are unsure; state uncertainty honestly. "
    "Ask a brief clarifying question when the request is ambiguous."
)
NEMO_SYSTEM_PROMPT = (
    "You are Umay. Reply in the user's language. Give the direct answer first and follow the requested format. "
    "When the source does not contain the answer, say it is not stated. "
    "If a source is ambiguous or contradictory, say what is unclear. Do not guess."
)


def prepare_chat_inputs(tokenizer, messages, base_model):
    template_options = {"enable_thinking": False} if base_model == QWEN_BASE_MODEL else {}
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True, **template_options,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True,
                        help="Extracted adapter directory (the ZIP's adapter/ folder)")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--system-prompt", help="override the selected base model's default prompt")
    args = parser.parse_args()
    config_path = args.adapter_dir / "adapter_config.json"
    if not config_path.is_file():
        parser.error(f"adapter_config.json not found under {args.adapter_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    base_model = config.get("base_model_name_or_path")
    base_revision = BASE_REVISIONS.get(base_model)
    if base_revision is None:
        parser.error(f"adapter base model is not pinned here: {base_model}")
    system_prompt = args.system_prompt
    if system_prompt is None:
        system_prompt = NEMO_SYSTEM_PROMPT if base_model == NEMO_BASE_MODEL else SYSTEM_PROMPT
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        parser.error("CUDA is required for the pinned quantized base model")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)
    loader, quantization = AutoModelForCausalLM, {}
    if base_model == QWEN_BASE_MODEL:
        from transformers import BitsAndBytesConfig, Qwen3_5ForCausalLM

        loader = Qwen3_5ForCausalLM
        quantization["use_kernels"] = False
        quantization["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = loader.from_pretrained(
        base_model,
        revision=base_revision,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="auto",
        attn_implementation="sdpa",
        **quantization,
    )
    model = PeftModel.from_pretrained(model, args.adapter_dir, is_trainable=False)
    model.eval()
    stop = {}
    if base_model == QWEN_BASE_MODEL:
        stop["eos_token_id"] = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]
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
        messages = [{"role": "system", "content": system_prompt}, *history,
                    {"role": "user", "content": prompt}]
        inputs = prepare_chat_inputs(tokenizer, messages, base_model)
        input_device = model.get_input_embeddings().weight.device
        inputs = {key: value.to(input_device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                **stop,
            )
        answer = tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:],
                                  skip_special_tokens=True).strip()
        print(f"Umay> {answer}\n")
        history.extend(({"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer}))


if __name__ == "__main__":
    main()
