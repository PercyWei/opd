"""Build independent on-policy distillation with an explicit frozen teacher."""

from ..utils.peft_utils import finish_training, make_peft_config
from ..utils.trl_compat import (
    build_generation_kwargs,
    build_model_init_kwargs,
    build_training_kwargs,
    build_vllm_kwargs,
    filter_supported_kwargs,
    resolve_trl_distillation_backend,
)


def build_opd_config(config, config_class, backend):
    kwargs = (
        build_training_kwargs(config) | build_generation_kwargs(config) | build_vllm_kwargs(config)
    )
    kwargs.update(disable_dropout=True, use_liger_kernel=False)
    if backend == "policy_gradient_rkl":
        kwargs.update(
            beta=0.0,
            num_generations=config.generation.num_generations,
            num_iterations=1,
            mask_truncated_completions=False,
            scale_rewards="none",
        )
    else:
        # Native Distillation versions without `lmbda` always generate on-policy.
        kwargs.update(beta=1.0, lmbda=1.0)
        if backend == "gold":
            kwargs.update(
                remove_unused_columns=False,
                seq_kd=False,
                use_uld_loss=False,
                max_length=config.training.max_length,
                dataset_kwargs={"skip_prepare_dataset": True},
            )
        else:
            kwargs["teacher_model_init_kwargs"] = build_model_init_kwargs(config)
    return config_class(**filter_supported_kwargs(config_class, kwargs))


def _resolve_backend(config):
    backend = config.opd.backend
    if backend == "policy_gradient_rkl" or config.opd.teacher_vllm_base_url:
        return None

    resolved = resolve_trl_distillation_backend()
    # TRL 0.x GOLD's vLLM path strips role delimiters by decoding with skip_special_tokens=True.
    legacy_gold = (
        resolved
        and resolved[2] == "gold"
        and hasattr(resolved[0], "_generate_on_policy_outputs_vllm")
    )
    if legacy_gold and config.vllm.use_vllm:
        if backend == "trl_distillation":
            raise RuntimeError(
                "Legacy TRL GOLD drops chat role delimiters in vLLM rollouts. Use TRL >= 1.0, "
                "policy_gradient_rkl, or vllm.use_vllm: false."
            )
        return None
    if resolved is None and backend == "trl_distillation":
        raise RuntimeError(
            "Install TRL with DistillationTrainer or experimental GOLDTrainer for trl_distillation"
        )
    return resolved


def _gold_dataset(train_dataset, tokenizer, config):
    # GOLD's collator needs pre-tokenized prompt text instead of the prompt-only chat rows.
    # A row contains only prompt tokens. GOLD constructs labels from fresh student completions.
    prompt_budget = config.training.max_length - config.generation.max_completion_length

    def encode(row):
        rendered = tokenizer.apply_chat_template(
            row["prompt"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=config.model.enable_thinking,
        )
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        if not 0 < len(ids) <= prompt_budget:
            raise ValueError("GOLD prompt exceeds its token budget. Increase training.max_length.")
        return {"prompt": rendered, "input_ids": ids}

    return train_dataset.map(encode, remove_columns=["prompt"])


def _load_local_teacher(config):
    from transformers import AutoModelForCausalLM

    teacher = AutoModelForCausalLM.from_pretrained(
        config.opd.teacher_name_or_path, **build_model_init_kwargs(config)
    )
    return teacher.eval().requires_grad_(False)


def _teacher_provider(config, trainer):
    from .opd_trainer import LocalTeacherLogprobProvider, RemoteVLLMTeacherLogprobProvider

    opd = config.opd
    if opd.teacher_vllm_base_url:
        return RemoteVLLMTeacherLogprobProvider(
            opd.teacher_name_or_path,
            opd.teacher_vllm_base_url,
            opd.teacher_chunk_size,
            opd.teacher_request_timeout,
        )

    from trl.models import prepare_deepspeed, prepare_fsdp

    teacher = _load_local_teacher(config)
    if trainer.is_deepspeed_enabled:
        teacher = prepare_deepspeed(teacher, trainer.accelerator)
    elif trainer.is_fsdp_enabled:
        teacher = prepare_fsdp(teacher, trainer.accelerator)
    else:
        teacher = trainer.accelerator.prepare_model(teacher, evaluation_mode=True)
    return LocalTeacherLogprobProvider(teacher, opd.teacher_chunk_size)


def train_opd(config, train_dataset, logger):
    from transformers import AutoTokenizer

    resolved = _resolve_backend(config)
    if resolved is None:
        from trl import GRPOConfig

        from .opd_trainer import create_reverse_kl_opd_trainer

        backend = "policy_gradient_rkl"
        trainer_class, config_class = create_reverse_kl_opd_trainer(), GRPOConfig
    else:
        trainer_class, config_class, backend = resolved

    student_id = config.model.name_or_path
    teacher_id = config.opd.teacher_name_or_path
    with logger.stage(
        "Loading OPD trainer", backend=backend, student=student_id, teacher=teacher_id
    ):
        tokenizer = AutoTokenizer.from_pretrained(student_id, padding_side="left")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_id)
        if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
            raise ValueError(
                "Reverse-KL OPD requires identical student and teacher token-to-ID vocabularies"
            )

        args = build_opd_config(config, config_class, backend)
        kwargs = {
            "model": student_id,
            "args": args,
            "train_dataset": train_dataset,
            "processing_class": tokenizer,
            "peft_config": make_peft_config(config.peft),
        }
        if backend == "gold":
            # GOLD releases use different keys for teacher dtype. Load the frozen teacher directly.
            kwargs["teacher_model"] = _load_local_teacher(config)
            kwargs["train_dataset"] = _gold_dataset(train_dataset, tokenizer, config)
        elif backend != "policy_gradient_rkl":
            kwargs["teacher_model"] = teacher_id
        trainer = trainer_class(**kwargs)
        if backend == "policy_gradient_rkl":
            trainer.teacher_logprob_provider = _teacher_provider(config, trainer)

    return finish_training(trainer, config, logger)
