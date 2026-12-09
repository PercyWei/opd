"""实验配置与持久化边界。"""

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass, fields
from pathlib import Path

from opd_math.config import EVAL_DATASET, TRAIN_DATASET, validate_eval_source, validate_train_source

from .conditions import CONDITIONS, DEFAULT_CONDITIONS, TEACHER_WRAPPER_VARIANTS


@dataclass(frozen=True)
class VerlConfig:
    n_gpus_per_node: int = 1
    nnodes: int = 1
    rollout_name: str = "vllm"
    tensor_model_parallel_size: int = 1
    gpu_memory_utilization: float = 0.6
    log_prob_micro_batch_size_per_gpu: int = 1
    use_dynamic_bsz: bool = True
    log_prob_max_token_len_per_gpu: int = 32768
    param_offload: bool = False
    worker_impl: str = "auto"
    scoring_backend: str = "verl_ref"
    colocate_rollout_and_ref: bool = False

    def __post_init__(self):
        for name in (
            "n_gpus_per_node",
            "nnodes",
            "tensor_model_parallel_size",
            "log_prob_micro_batch_size_per_gpu",
            "log_prob_max_token_len_per_gpu",
        ):
            _integer(getattr(self, name), f"verl.{name}", 1)
        if self.n_gpus_per_node % self.tensor_model_parallel_size:
            raise ValueError("verl.tensor_model_parallel_size must divide n_gpus_per_node")
        _choice(self.rollout_name, "verl.rollout_name", ("vllm",))
        _number(self.gpu_memory_utilization, "verl.gpu_memory_utilization", 0, 1, open_min=True)
        for name in ("use_dynamic_bsz", "param_offload", "colocate_rollout_and_ref"):
            _boolean(getattr(self, name), f"verl.{name}")
        _choice(self.worker_impl, "verl.worker_impl", ("auto", "engine", "fsdp"))
        _choice(self.scoring_backend, "verl.scoring_backend", ("verl_ref", "vllm_echo"))


@dataclass(frozen=True)
class SampleConfig:
    seed: int = 42
    n_problems: int = 160
    rollouts_per_problem: int = 2
    max_new_tokens: int = 4096
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = -1
    batch_size: int = 16
    train_source: str = TRAIN_DATASET
    eval_source: str = EVAL_DATASET

    def __post_init__(self):
        _nonempty(self.train_source, "sample.train_source")
        _nonempty(self.eval_source, "sample.eval_source")
        validate_train_source(self.train_source, "sample.train_source")
        validate_eval_source(self.eval_source, "sample.eval_source")
        _integer(self.seed, "sample.seed", 0)
        for name in ("n_problems", "rollouts_per_problem", "max_new_tokens", "batch_size"):
            _integer(getattr(self, name), f"sample.{name}", 1)
        _number(self.temperature, "sample.temperature", 0, open_min=True)
        _number(self.top_p, "sample.top_p", 0, 1, open_min=True)
        _integer(self.top_k, "sample.top_k", -1)
        if self.top_k == 0:
            raise ValueError("sample.top_k must be -1 (disabled) or positive")


@dataclass(frozen=True)
class ScoreConfig:
    conditions: tuple[str, ...] = DEFAULT_CONDITIONS
    wrapper: str = "neutral"
    pi_max_tokens: int = 2048
    wrong_pi_k: int = 4
    batch_size: int = 16
    noise_repeats: int = 0
    noise_atol: float = 0.02
    vllm_base_url: str = "http://127.0.0.1:8000"
    vllm_timeout: float = 120.0

    def __post_init__(self):
        if not isinstance(self.conditions, tuple) or not self.conditions:
            raise ValueError("score.conditions must be a nonempty sequence")
        for condition in self.conditions:
            _choice(condition, "score.conditions entry", tuple(CONDITIONS))
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("score.conditions contains duplicates")
        _choice(self.wrapper, "score.wrapper", tuple(TEACHER_WRAPPER_VARIANTS))
        for name in ("pi_max_tokens", "wrong_pi_k", "batch_size"):
            _integer(getattr(self, name), f"score.{name}", 1)
        _integer(self.noise_repeats, "score.noise_repeats", 0)
        _number(self.noise_atol, "score.noise_atol", 0)
        _number(self.vllm_timeout, "score.vllm_timeout", 0, open_min=True)
        _nonempty(self.vllm_base_url, "score.vllm_base_url")
        if not self.vllm_base_url.startswith(("https://", "http://")):
            raise ValueError("score.vllm_base_url must be an HTTP(S) URL")


@dataclass(frozen=True)
class AnalysisConfig:
    bootstrap_replicates: int = 500
    bootstrap_seed: int = 42
    epsilon: float = 0.001
    task_anchors_path: Path | None = None

    def __post_init__(self):
        _integer(self.bootstrap_replicates, "analysis.bootstrap_replicates", 1)
        _integer(self.bootstrap_seed, "analysis.bootstrap_seed", 0)
        _number(self.epsilon, "analysis.epsilon", 0, open_min=True)
        if self.task_anchors_path is not None and not isinstance(self.task_anchors_path, Path):
            raise ValueError("analysis.task_anchors_path must be a path or null")


@dataclass(frozen=True)
class DiagnosticConfig:
    student_name_or_path: str
    teacher_name_or_path: str
    output_dir: Path
    max_model_len: int
    enable_thinking: bool
    sample: SampleConfig
    score: ScoreConfig
    analysis: AnalysisConfig
    verl: VerlConfig

    def __post_init__(self):
        _nonempty(self.student_name_or_path, "student_name_or_path")
        _nonempty(self.teacher_name_or_path, "teacher_name_or_path")
        if not isinstance(self.output_dir, Path):
            raise ValueError("output_dir must be a path")
        _integer(self.max_model_len, "max_model_len", 2)
        _boolean(self.enable_thinking, "enable_thinking")
        if self.sample.max_new_tokens >= self.max_model_len:
            raise ValueError("sample.max_new_tokens must be smaller than max_model_len")
        if (
            self.verl.scoring_backend == "verl_ref"
            and self.verl.use_dynamic_bsz
            and self.verl.log_prob_max_token_len_per_gpu < self.max_model_len
        ):
            raise ValueError("verl.log_prob_max_token_len_per_gpu must cover max_model_len")


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(value, name, minimum, maximum=None, *, open_min=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < minimum
        or (open_min and value == minimum)
        or (maximum is not None and value > maximum)
    ):
        bound = ("(" if open_min else "[") + str(minimum)
        bound += f", {maximum}]" if maximum is not None else ", infinity)"
        raise ValueError(f"{name} must be a finite number in {bound}")


def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")


def _nonempty(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _choice(value, name, choices):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}")


def _path(value, name):
    _nonempty(value, name)
    return Path(value).expanduser()


def _fields(raw, cls, section):
    if not isinstance(raw, dict):
        raise ValueError(f"{section} must be a mapping")
    extra = raw.keys() - {field.name for field in fields(cls)}
    if extra:
        raise ValueError(f"unknown {section} keys: {', '.join(sorted(map(str, extra)))}")
    return raw.copy()


def load_config(path):
    import yaml

    class UniqueKeyLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            pairs = self.construct_pairs(node, deep=deep)
            mapping = {}
            for key, value in pairs:
                if not isinstance(key, str):
                    raise ValueError(f"config mapping keys must be strings: {key!r}")
                if key in mapping:
                    raise ValueError(f"duplicate config key: {key}")
                mapping[key] = value
            return mapping

    with Path(path).open(encoding="utf-8") as handle:
        raw = _fields(yaml.load(handle, Loader=UniqueKeyLoader), DiagnosticConfig, "config")
    required = ("student_name_or_path", "teacher_name_or_path", "output_dir")
    missing = [name for name in required if name not in raw]
    if missing:
        raise ValueError(f"missing config keys: {', '.join(missing)}")
    raw.setdefault("max_model_len", 16384)
    raw.setdefault("enable_thinking", True)
    raw["output_dir"] = _path(raw["output_dir"], "output_dir")
    for name, cls in (
        ("sample", SampleConfig),
        ("score", ScoreConfig),
        ("analysis", AnalysisConfig),
        ("verl", VerlConfig),
    ):
        values = _fields(raw.get(name, {}), cls, name)
        if name == "score" and "conditions" in values:
            if not isinstance(values["conditions"], list):
                raise ValueError("score.conditions must be a YAML sequence")
            values["conditions"] = tuple(values["conditions"])
        if name == "analysis" and values.get("task_anchors_path") is not None:
            values["task_anchors_path"] = _path(values["task_anchors_path"], "task_anchors_path")
        raw[name] = cls(**values)
    return DiagnosticConfig(**raw)


def _json(value, **kwargs):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, **kwargs)


def fingerprint(value):
    return hashlib.sha256(_json(value, separators=(",", ":")).encode()).hexdigest()


def file_fingerprint(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _atomic_write(path, lines):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.writelines(lines)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_text(path, text):
    _atomic_write(path, (text,))


def atomic_json(path, value):
    atomic_text(path, _json(value, indent=2) + "\n")


def atomic_jsonl(path, rows):
    digest = hashlib.sha256()

    def lines():
        for row in rows:
            line = _json(row, separators=(",", ":")) + "\n"
            digest.update(line.encode())
            yield line

    _atomic_write(path, lines())
    return digest.hexdigest()


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{index}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{index}: expected a JSON object")
            rows.append(row)
    return rows
