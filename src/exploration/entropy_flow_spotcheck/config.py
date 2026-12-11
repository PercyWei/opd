"""五阶段配置。路径相对于命令的工作目录。"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from exploration.effort_pi_diagnostic.conditions import TEACHER_WRAPPER_VARIANTS
from exploration.effort_pi_diagnostic.config import (
    _boolean,
    _choice,
    _fields,
    _integer,
    _nonempty,
    _number,
    _path,
    fingerprint,
)


@dataclass(frozen=True)
class ScoreConfig:
    chunk_size: int = 64
    top_k: int = 10
    pi_max_tokens: int = 2048
    wrapper: str = "neutral"
    min_prefix_tokens: int = 0
    include_irrelevant_pi: bool = False

    def __post_init__(self) -> None:
        for key in ("chunk_size", "top_k", "pi_max_tokens"):
            _integer(getattr(self, key), f"score.{key}", 1)
        _integer(self.min_prefix_tokens, "score.min_prefix_tokens", 0)
        _choice(self.wrapper, "score.wrapper", TEACHER_WRAPPER_VARIANTS)
        _boolean(self.include_irrelevant_pi, "score.include_irrelevant_pi")


@dataclass(frozen=True)
class SelectConfig:
    per_stratum: int = 75
    controls: int = 50
    max_per_rollout: int = 2
    max_per_problem: int = 3
    min_token_gap: int = 16

    def __post_init__(self) -> None:
        for key in ("per_stratum", "max_per_rollout", "max_per_problem"):
            _integer(getattr(self, key), f"select.{key}", 1)
        _integer(self.controls, "select.controls", 0)
        _integer(self.min_token_gap, "select.min_token_gap", 0)
        if self.controls > 2 * self.per_stratum:
            raise ValueError("select.controls exceeds the number of main anchors")


@dataclass(frozen=True)
class ExpandConfig:
    max_continuation_tokens: int = 48
    enable_pi_control_expand: bool = False

    def __post_init__(self) -> None:
        _integer(self.max_continuation_tokens, "expand.max_continuation_tokens", 1)
        _boolean(self.enable_pi_control_expand, "expand.enable_pi_control_expand")


@dataclass(frozen=True)
class JudgeConfig:
    model: str = "gpt-4o"
    base_url_env: str = "OPENAI_BASE_URL"
    api_key_env: str = "OPENAI_API_KEY"
    concurrency: int = 4
    requests_per_minute: float = 60
    timeout_seconds: float = 90
    max_retries: int = 3
    swap_order_fraction: float = 0.0

    def __post_init__(self) -> None:
        _nonempty(self.model, "judge.model")
        for name in ("base_url_env", "api_key_env"):
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", value):
                raise ValueError(f"judge.{name} must be an environment variable name")
        _integer(self.concurrency, "judge.concurrency", 1)
        _integer(self.max_retries, "judge.max_retries", 0)
        for key in ("requests_per_minute", "timeout_seconds"):
            _number(getattr(self, key), f"judge.{key}", 0, open_min=True)
        _number(self.swap_order_fraction, "judge.swap_order_fraction", 0, 1)


@dataclass(frozen=True)
class SpotcheckConfig:
    model_name_or_path: str
    sample_dir: Path
    output_dir: Path
    max_model_len: int = 16384
    enable_thinking: bool = True
    device: str = "cuda"
    seed: int = 42
    score: ScoreConfig = ScoreConfig()
    select: SelectConfig = SelectConfig()
    expand: ExpandConfig = ExpandConfig()
    judge: JudgeConfig = JudgeConfig()

    def __post_init__(self) -> None:
        _nonempty(self.model_name_or_path, "model_name_or_path")
        _choice(self.device, "device", ("cuda", "cpu", "mps"))
        _integer(self.seed, "seed", 0)
        _integer(self.max_model_len, "max_model_len", 2)
        _boolean(self.enable_thinking, "enable_thinking")
        if self.expand.max_continuation_tokens >= self.max_model_len:
            raise ValueError("max_model_len must leave room for the prompt and continuation")
        if self.sample_dir.resolve() == self.output_dir.resolve():
            raise ValueError("sample_dir and output_dir must be distinct")

    @property
    def prompt_fingerprint(self) -> str:
        return fingerprint(
            [
                self.model_name_or_path,
                self.enable_thinking,
                self.max_model_len,
                self.score.wrapper,
                self.score.pi_max_tokens,
            ]
        )


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        mapping = {}
        for key, value in self.construct_pairs(node, deep=deep):
            if not isinstance(key, str):
                raise ValueError(f"config mapping keys must be strings: {key!r}")
            if key in mapping:
                raise ValueError(f"duplicate config key: {key}")
            mapping[key] = value
        return mapping


def load_config(path: str | Path) -> SpotcheckConfig:
    with Path(path).open(encoding="utf-8") as handle:
        raw: dict[str, Any] = _fields(
            yaml.load(handle, Loader=UniqueKeyLoader), SpotcheckConfig, "config"
        )
    for key in ("model_name_or_path", "sample_dir", "output_dir"):
        if key not in raw:
            raise ValueError(f"missing config key: {key}")
    for key in ("sample_dir", "output_dir"):
        raw[key] = _path(raw[key], key)
    for key, cls in (
        ("score", ScoreConfig),
        ("select", SelectConfig),
        ("expand", ExpandConfig),
        ("judge", JudgeConfig),
    ):
        raw[key] = cls(**_fields(raw.get(key, {}), cls, key))
    return SpotcheckConfig(**raw)
