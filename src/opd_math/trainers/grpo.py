"""GRPO over MATH prompts with accuracy and formatting rewards."""

from opd_math.rewards.grpo_rewards import format_reward, math_accuracy_reward
from opd_math.utils.peft_utils import finish_training, is_adapter_checkpoint, make_peft_config
from opd_math.utils.trl_compat import (
    build_generation_kwargs,
    build_model_init_kwargs,
    build_training_kwargs,
    build_vllm_kwargs,
    filter_supported_kwargs,
)


def build_grpo_config(config, config_class, preloaded_model=False):
    kwargs = {
        **build_training_kwargs(config),
        **build_generation_kwargs(config),
        **build_vllm_kwargs(config),
        "num_generations": config.generation.num_generations,
        "beta": 0.0,
        "loss_type": "grpo",
        "reward_weights": [1.0, 0.1],
        "remove_unused_columns": False,
        "log_completions": False,
    }
    if preloaded_model:
        kwargs.pop("model_init_kwargs")
    supported = filter_supported_kwargs(config_class, kwargs)
    if not {"chat_template_kwargs", "loss_type", "reward_weights"} <= supported.keys():
        raise RuntimeError(
            "This TRL release lacks the required GRPO options. Install TRL 0.27.1 or newer."
        )
    if config.vllm.use_vllm and not {"use_vllm", "vllm_mode"} <= supported.keys():
        raise RuntimeError("This TRL release lacks vLLM rollout support")
    return config_class(**supported)


def train_grpo(config, train_dataset, logger):
    from trl import GRPOConfig, GRPOTrainer

    model_name = config.model.name_or_path
    vllm = config.vllm
    with logger.stage(
        "Preparing GRPO trainer",
        model=model_name,
        samples=len(train_dataset),
        rollout=vllm.vllm_mode if vllm.use_vllm else "transformers",
    ):
        adapter = is_adapter_checkpoint(model_name)
        if adapter and (vllm.use_vllm or not config.peft.enabled):
            logger.info("Warning: GRPO input is an unmerged LoRA checkpoint", model=model_name)
            raise ValueError("Run opd-math merge-lora and set model.name_or_path to its output")

        args = build_grpo_config(config, GRPOConfig, preloaded_model=adapter)
        model = model_name
        peft_config = None
        if adapter:
            from peft import AutoPeftModelForCausalLM
            from transformers import AutoTokenizer

            model = AutoPeftModelForCausalLM.from_pretrained(
                model_name, is_trainable=True, **build_model_init_kwargs(config)
            )
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, padding_side="left", truncation_side="left"
            )
        else:
            tokenizer = None
            peft_config = make_peft_config(config.peft)

        trainer = GRPOTrainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            reward_funcs=[math_accuracy_reward, format_reward],
            peft_config=peft_config,
        )
    return finish_training(trainer, config, logger)
