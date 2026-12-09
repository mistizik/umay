import unittest
from unittest.mock import Mock

import chat


class ChatTemplateTests(unittest.TestCase):
    def assert_template(self, base_model, **extra):
        tokenizer = Mock()
        messages = [{"role": "user", "content": "Merhaba."}]
        actual = chat.prepare_chat_inputs(tokenizer, messages, base_model)
        self.assertIs(actual, tokenizer.apply_chat_template.return_value)
        tokenizer.apply_chat_template.assert_called_once_with(
            messages, tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True, **extra,
        )

    def test_qwen_disables_thinking_in_generation_prompt(self):
        self.assert_template("Qwen/Qwen3.5-4B-Base", enable_thinking=False)

    def test_mistral_keeps_native_template_arguments(self):
        self.assert_template("unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit")
