"""Typed YAML configuration shared by the training and evaluation commands."""

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
from typing import get_args, get_origin, get_type_hints
from urllib.parse import urlsplit

import yaml

STUDENT_MODEL = "Qwen/Qwen3-4B"
TRAIN_DATASET = "DigitalLearningGmbH/MATH-lighteval"
HENDRYCKS_DATASET = "EleutherAI/hendrycks_math"
EVAL_DATASET = "HuggingFaceH4/MATH-500"
TRAIN_STAGES = ("sft", "grpo", "opd")
STAGES = (*TRAIN_STAGES, "eval")
OPD_BACKENDS = ("auto", "trl_distillation", "policy_gradient_rkl")


def is_local_dataset_path(source: str) -> bool:
    if not isinstance(source, str) or not source.strip():
        return False
    path = Path(source).expanduser()
    return (
        path.suffix.lower() in (".json", ".jsonl", ".parquet")
        or source.startswith(("/", "./", "../", "~/", "data/"))
        or path.is_dir()
    )


def validate_train_source(source: str, field: str = "data.train_source") -> None:
    if source not in (TRAIN_DATASET, HENDRYCKS_DATASET) and not is_local_dataset_path(source):
        raise ValueError(
            f"{field} must be a supported Hendrycks MATH source or local file/directory"
        )


def validate_eval_source(source: str, field: str = "data.eval_source") -> None:
    if source != EVAL_DATASET and not is_local_dataset_path(source):
        raise ValueError(f"{field} must be {EVAL_DATASET} or a local MATH-500 file/directory")


@dataclass(frozen=True)
class ModelConfig:
    name_or_path: str = STUDENT_MODEL
    enable_thinking: bool = True


@dataclass(frozen=True)
class DataConfig:
    train_source: str = TRAIN_DATASET
    eval_source: str = EVAL_DATASET


@dataclass(frozen=True)
class TrainingConfig:
    output_dir: str = "outputs"
    seed: int = 42
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-5
    bf16: bool = True
    gradient_checkpointing: bool = True
    logging_steps: int = 10
    save_steps: int = 100
    max_length: int = 4096


@dataclass(frozen=True)
class GenerationConfig:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_completion_length: int = 2048
    num_generations: int = 4


@dataclass(frozen=True)
class VLLMConfig:
    use_vllm: bool = True
    vllm_mode: str = "colocate"
    vllm_server_base_url: str = "http://127.0.0.1:8000"
    vllm_gpu_memory_utilization: float = 0.3
    vllm_tensor_parallel_size: int = 1
    vllm_max_model_length: int | None = None


@dataclass(frozen=True)
class PeftConfig:
    enabled: bool = True
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    merge_lora_after_train: bool = False


@dataclass(frozen=True)
class OPDConfig:
    backend: str = "auto"
    teacher_name_or_path: str = ""
    teacher_vllm_base_url: str | None = None
    teacher_chunk_size: int = 1
    teacher_request_timeout: float = 120.0


@dataclass(frozen=True)
class EvaluationConfig:
    output_dir: str = "outputs/eval"
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.85
    num_samples: int = 1
    max_model_length: int | None = None


@dataclass(frozen=True)
class Config:
    stage: str
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
    generation: GenerationConfig
    vllm: VLLMConfig
    peft: PeftConfig
    opd: OPDConfig
    evaluation: EvaluationConfig


def _matches(value, annotation):
    if annotation is float:
        return type(value) in (int, float) and isfinite(value)
    if annotation is int:
        return type(value) is int
    if get_origin(annotation) is tuple:
        return isinstance(value, (list, tuple)) and all(
            isinstance(item, str) and item.strip() for item in value
        )
    if isinstance(annotation, type):
        return isinstance(value, annotation)
    return any(_matches(value, member) for member in get_args(annotation))


def _section(raw, name, cls, defaults=None, overrides=None):
    values = raw.get(name, {})
    if not isinstance(values, dict):
        raise ValueError(f"{name} must be a mapping")
    types = get_type_hints(cls)
    unknown = values.keys() - types.keys()
    if unknown:
        raise ValueError(f"Unknown {name} fields: {', '.join(sorted(map(str, unknown)))}")
    values = {**(defaults or {}), **values, **(overrides or {})}
    for key, value in values.items():
        if not _matches(value, types[key]):
            raise ValueError(f"Invalid value for {name}.{key}: {value!r}")
        if get_origin(types[key]) is tuple:
            values[key] = tuple(value)
    return cls(**values)


def _validate(config):
    model, data, training = config.model, config.data, config.training
    generation, vllm, peft = config.generation, config.vllm, config.peft
    opd, evaluation = config.opd, config.evaluation
    for field, value in {
        "model.name_or_path": model.name_or_path,
        "training.output_dir": training.output_dir,
        "evaluation.output_dir": evaluation.output_dir,
    }.items():
        if not value.strip():
            raise ValueError(f"{field} must not be empty")
    validate_train_source(data.train_source)
    validate_eval_source(data.eval_source)
    for field, value in {
        "training.num_train_epochs": training.num_train_epochs,
        "training.per_device_train_batch_size": training.per_device_train_batch_size,
        "training.gradient_accumulation_steps": training.gradient_accumulation_steps,
        "training.learning_rate": training.learning_rate,
        "training.logging_steps": training.logging_steps,
        "training.save_steps": training.save_steps,
        "training.max_length": training.max_length,
        "generation.temperature": generation.temperature,
        "generation.max_completion_length": generation.max_completion_length,
        "generation.num_generations": generation.num_generations,
        "vllm.vllm_tensor_parallel_size": vllm.vllm_tensor_parallel_size,
        "vllm.vllm_max_model_length": vllm.vllm_max_model_length,
        "peft.r": peft.r,
        "peft.lora_alpha": peft.lora_alpha,
        "opd.teacher_chunk_size": opd.teacher_chunk_size,
        "opd.teacher_request_timeout": opd.teacher_request_timeout,
        "evaluation.tensor_parallel_size": evaluation.tensor_parallel_size,
        "evaluation.num_samples": evaluation.num_samples,
        "evaluation.max_model_length": evaluation.max_model_length,
    }.items():
        if value is not None and value <= 0:
            raise ValueError(f"{field} must be positive")
    for field, value in {
        "generation.top_p": generation.top_p,
        "vllm.vllm_gpu_memory_utilization": vllm.vllm_gpu_memory_utilization,
        "evaluation.gpu_memory_utilization": evaluation.gpu_memory_utilization,
    }.items():
        if not 0 < value <= 1:
            raise ValueError(f"{field} must be in (0, 1]")
    if generation.top_k < 0:
        raise ValueError("generation.top_k must be nonnegative")
    if not 0 <= peft.lora_dropout < 1:
        raise ValueError("peft.lora_dropout must be in [0, 1)")
    if peft.enabled and not peft.target_modules:
        raise ValueError("peft.target_modules must contain at least one module")
    if peft.merge_lora_after_train and not peft.enabled:
        raise ValueError("peft.merge_lora_after_train requires peft.enabled")
    if vllm.vllm_mode not in ("colocate", "server"):
        raise ValueError("vllm.vllm_mode must be colocate or server")
    if opd.backend not in OPD_BACKENDS:
        raise ValueError(f"opd.backend must be one of {', '.join(OPD_BACKENDS)}")
    for field, value in {
        "vllm.vllm_server_base_url": vllm.vllm_server_base_url,
        "opd.teacher_vllm_base_url": opd.teacher_vllm_base_url,
    }.items():
        if value is not None:
            url = urlsplit(value)
            if url.scheme not in ("http", "https") or not url.hostname:
                raise ValueError(f"{field} must be an HTTP(S) URL")
    if config.stage == "grpo" and generation.num_generations < 2:
        raise ValueError("GRPO requires generation.num_generations >= 2")
    if config.stage == "opd":
        teacher, student = opd.teacher_name_or_path, model.name_or_path
        if (
            not teacher.strip()
            or Path(teacher).expanduser().resolve() == Path(student).expanduser().resolve()
        ):
            raise ValueError("OPD requires teacher_name_or_path distinct from the student")
        if opd.teacher_vllm_base_url and opd.backend == "trl_distillation":
            raise ValueError("A remote teacher requires auto or policy_gradient_rkl")


def load_config(path, stage=None, model_name_or_path=None, output_dir=None):
    """Read one stage's YAML and validate it before loading data or models."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a YAML mapping")
    unknown = raw.keys() - {field.name for field in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown config fields: {', '.join(sorted(map(str, unknown)))}")
    declared_stage = raw.get("stage", stage)
    if declared_stage not in STAGES:
        raise ValueError(f"stage must be one of {', '.join(STAGES)}")
    if stage is not None and declared_stage != stage:
        raise ValueError(f"Config stage {declared_stage!r} does not match command {stage!r}")

    model = _section(
        raw,
        "model",
        ModelConfig,
        overrides={"name_or_path": model_name_or_path} if model_name_or_path is not None else None,
    )
    training = _section(
        raw,
        "training",
        TrainingConfig,
        {"output_dir": f"outputs/{declared_stage}"},
        {"output_dir": output_dir} if output_dir is not None and declared_stage != "eval" else None,
    )
    evaluation = _section(
        raw,
        "evaluation",
        EvaluationConfig,
        overrides={"output_dir": output_dir}
        if output_dir is not None and declared_stage == "eval"
        else None,
    )
    generation = _section(
        raw,
        "generation",
        GenerationConfig,
        {"temperature": 0.6, "top_p": 0.95}
        if model.enable_thinking
        else {"temperature": 0.7, "top_p": 0.8},
    )
    peft = _section(raw, "peft", PeftConfig)
    opd = _section(
        raw,
        "opd",
        OPDConfig,
        {"teacher_name_or_path": "Qwen/Qwen3-8B" if peft.enabled else "Qwen/Qwen3-14B"},
    )
    config = Config(
        declared_stage,
        model,
        _section(raw, "data", DataConfig),
        training,
        generation,
        _section(raw, "vllm", VLLMConfig),
        peft,
        opd,
        evaluation,
    )
    _validate(config)
    return config
