"""Supervised training on the assistant turns of MATH solutions."""

import re

from opd_math.utils.peft_utils import finish_training, make_peft_config
from opd_math.utils.trl_compat import build_training_kwargs, filter_supported_kwargs


def build_sft_config(config, config_class):
    kwargs = {
        **build_training_kwargs(config),
        "assistant_only_loss": True,
        "max_length": config.training.max_length,
        "chat_template_kwargs": {"enable_thinking": config.model.enable_thinking},
    }
    supported = filter_supported_kwargs(config_class, kwargs)
    if not {"assistant_only_loss", "max_length"} <= supported.keys():
        raise RuntimeError(
            "This TRL release lacks assistant-only SFT. Install TRL 0.27.1 or newer."
        )
    return config_class(**supported)


def _with_assistant_generation_mask(template):
    if template and re.search(r"{%[-+]?\s*generation\b", template):
        return template

    assistant = '{%- elif message.role == "assistant" %}'
    tool = '{%- elif message.role == "tool" %}'
    header = "'<|im_start|>' + message.role + '\\n"
    before, assistant_match, remainder = (template or "").partition(assistant)
    body, tool_match, after = remainder.partition(tool)
    if not assistant_match or not tool_match or header not in body:
        raise ValueError("Assistant-only SFT requires a Qwen3 template or Jinja generation markers")

    # Move the common assistant header outside the mask and include the end-of-turn token.
    body = body.replace(header + "' + ", "").replace(header + "<think>", "'<think>")
    assistant_header = "{{- " + header + "' }}"
    masked_body = "{%- generation %}" + body + "{%- endgeneration %}"
    return before + assistant + assistant_header + masked_body + tool + after


def train_sft(config, train_dataset, logger):
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    model = config.model.name_or_path
    with logger.stage("Preparing SFT trainer", model=model, samples=len(train_dataset)):
        args = build_sft_config(config, SFTConfig)
        tokenizer = AutoTokenizer.from_pretrained(model)
        original_template = tokenizer.chat_template
        tokenizer.chat_template = _with_assistant_generation_mask(tokenizer.get_chat_template())
        chat_template_kwargs = {"enable_thinking": config.model.enable_thinking}
        # TRL 0.27 and 1.x read these template arguments from each example.
        train_dataset = train_dataset.map(
            lambda _row: {"chat_template_kwargs": chat_template_kwargs}
        )
        try:
            trainer = SFTTrainer(
                model=model,
                args=args,
                train_dataset=train_dataset,
                processing_class=tokenizer,
                peft_config=make_peft_config(config.peft),
            )
        finally:
            # Text examples have already been tokenized. Export the original inference template.
            tokenizer.chat_template = original_template
    return finish_training(trainer, config, logger)
