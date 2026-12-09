"""Small API adapters for the supported TRL releases."""

from importlib import import_module
from inspect import Parameter, signature


def filter_supported_kwargs(factory, kwargs):
    parameters = signature(factory).parameters
    if any(param.kind == Parameter.VAR_KEYWORD for param in parameters.values()):
        return dict(kwargs)
    return {
        name: value
        for name, value in kwargs.items()
        if name in parameters
        and parameters[name].kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
    }


def build_model_init_kwargs(config):
    return {
        "dtype": "bfloat16" if config.training.bf16 else "float32",
        "device_map": None,
        "use_cache": False,
    }


def build_training_kwargs(config):
    training = config.training
    return {
        "output_dir": training.output_dir,
        "seed": training.seed,
        "num_train_epochs": training.num_train_epochs,
        "per_device_train_batch_size": training.per_device_train_batch_size,
        "gradient_accumulation_steps": training.gradient_accumulation_steps,
        "learning_rate": training.learning_rate,
        "bf16": training.bf16,
        "gradient_checkpointing": training.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False}
        if training.gradient_checkpointing
        else None,
        "logging_steps": training.logging_steps,
        "save_steps": training.save_steps,
        "report_to": "none",
        "disable_tqdm": True,
        "model_init_kwargs": build_model_init_kwargs(config),
    }


def build_generation_kwargs(config):
    generation = config.generation
    return {
        "temperature": generation.temperature,
        "top_p": generation.top_p,
        "top_k": generation.top_k,
        "max_completion_length": generation.max_completion_length,
        "chat_template_kwargs": {"enable_thinking": config.model.enable_thinking},
    }


def build_vllm_kwargs(config):
    vllm = config.vllm
    return {
        "use_vllm": vllm.use_vllm,
        "vllm_mode": vllm.vllm_mode,
        "vllm_server_base_url": vllm.vllm_server_base_url,
        "vllm_gpu_memory_utilization": vllm.vllm_gpu_memory_utilization,
        "vllm_tensor_parallel_size": vllm.vllm_tensor_parallel_size,
        "vllm_max_model_length": vllm.vllm_max_model_length,
    }


def resolve_trl_distillation_backend():
    try:
        trl = import_module("trl")
    except ModuleNotFoundError as exc:
        if exc.name != "trl":
            raise
        return None
    trainer = getattr(trl, "DistillationTrainer", None)
    config = getattr(trl, "DistillationConfig", None)
    if trainer is not None and config is not None:
        return trainer, config, "trl_distillation"

    try:
        gold = import_module("trl.experimental.gold")
    except ModuleNotFoundError as exc:
        if exc.name not in {"trl.experimental", "trl.experimental.gold"}:
            raise
        return None
    trainer = getattr(gold, "GOLDTrainer", None)
    config = getattr(gold, "GOLDConfig", None)
    if trainer is not None and config is not None:
        return trainer, config, "gold"
    return None
