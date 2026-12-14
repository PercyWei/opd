"""实验参数和 Exp01 样本读取边界。"""

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

from exploration.effort_pi_diagnostic.config import (
    _boolean,
    _choice,
    _fields,
    _integer,
    _nonempty,
    _number,
    _path,
    file_fingerprint,
    read_jsonl,
)
from exploration.entropy_flow_spotcheck.config import UniqueKeyLoader
from opd_math.config import validate_eval_source, validate_train_source
from opd_math.data.math_datasets import EVAL_DATASET, TRAIN_DATASET


@dataclass(frozen=True)
class PathsConfig:
    sample_dir: Path = Path("outputs/effort_pi_qwen3_4b")
    output_dir: Path = Path("outputs/exp03_prefix_exemplar_routing")
    pool_cache_dir: Path | None = None

    def __post_init__(self):
        for name in ("sample_dir", "output_dir", "pool_cache_dir"):
            if name == "pool_cache_dir" and self.pool_cache_dir is None:
                continue
            if not isinstance(getattr(self, name), Path):
                raise ValueError(f"paths.{name} must be a path")
        if self.sample_dir.resolve() == self.output_dir.resolve():
            raise ValueError("sample_dir and output_dir must be distinct")


@dataclass(frozen=True)
class ModelConfig:
    model_name_or_path: str = "Qwen/Qwen3-4B"
    tokenizer_name_or_path: str | None = None
    max_model_len: int = 16384
    dtype: str = "bfloat16"
    enable_thinking: bool = True
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    trust_remote_code: bool = True

    def __post_init__(self):
        _nonempty(self.model_name_or_path, "model.model_name_or_path")
        if self.tokenizer_name_or_path is not None:
            _nonempty(self.tokenizer_name_or_path, "model.tokenizer_name_or_path")
        _integer(self.max_model_len, "model.max_model_len", 2)
        _choice(self.dtype, "model.dtype", ("bfloat16", "float16", "float32"))
        _boolean(self.enable_thinking, "model.enable_thinking")
        _integer(self.tensor_parallel_size, "model.tensor_parallel_size", 1)
        _number(self.gpu_memory_utilization, "model.gpu_memory_utilization", 0, 1, open_min=True)
        _boolean(self.trust_remote_code, "model.trust_remote_code")


@dataclass(frozen=True)
class RetrievalConfig:
    train_dataset: str = TRAIN_DATASET
    eval_dataset: str | None = EVAL_DATASET
    train_split: str = "train"
    eval_split: str = "test"
    embedding_backend: str = "tfidf"
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_batch_size: int = 64
    dedup_threshold: float = 0.95
    neighbor_selection: str = "top1"
    neighbor_topk: int = 3
    placebo_length_tol: float = 0.25
    max_sim_placebo: float = 0.20
    min_sim_neighbor: float = 0.35
    seed: int = 42
    match_level: bool = True

    def __post_init__(self):
        _nonempty(self.train_dataset, "retrieval.train_dataset")
        validate_train_source(self.train_dataset, "retrieval.train_dataset")
        if self.eval_dataset is not None:
            _nonempty(self.eval_dataset, "retrieval.eval_dataset")
            validate_eval_source(self.eval_dataset, "retrieval.eval_dataset")
        _boolean(self.match_level, "retrieval.match_level")
        _choice(self.train_split, "retrieval.train_split", ("train",))
        _choice(self.eval_split, "retrieval.eval_split", ("test",))
        _choice(self.embedding_backend, "retrieval.embedding_backend", ("tfidf", "hf_embed"))
        _nonempty(self.embedding_model, "retrieval.embedding_model")
        _integer(self.embedding_batch_size, "retrieval.embedding_batch_size", 1)
        _number(self.dedup_threshold, "retrieval.dedup_threshold", 0, 1, open_min=True)
        _choice(self.neighbor_selection, "retrieval.neighbor_selection", ("top1", "seeded_topk"))
        _integer(self.neighbor_topk, "retrieval.neighbor_topk", 1)
        for name in ("placebo_length_tol", "max_sim_placebo", "min_sim_neighbor"):
            _number(getattr(self, name), f"retrieval.{name}", 0, 1)
        if self.max_sim_placebo > self.min_sim_neighbor:
            raise ValueError("placebo and neighbor similarity intervals must not overlap")
        if self.min_sim_neighbor >= self.dedup_threshold:
            raise ValueError("min_sim_neighbor must be below dedup_threshold")
        _integer(self.seed, "retrieval.seed", 0)


@dataclass(frozen=True)
class WrapperConfig:
    style: str = "neutral"

    def __post_init__(self):
        _choice(self.style, "wrapper.style", ("neutral", "op2sd_native", "e2opsd_native"))


def _integers(values, name, minimum):
    if not isinstance(values, tuple) or not values:
        raise ValueError(f"{name} must be a nonempty sequence")
    for value in values:
        _integer(value, name, minimum)
    if len(set(values)) != len(values):
        raise ValueError(f"{name} contains duplicates")


@dataclass(frozen=True)
class ScoringConfig:
    intervention_positions: tuple[int, ...] = (256, 512)
    position_coord: str = "completion_idx"
    window_size: int = 64
    score_metric: str = "forward_kl_mean"
    chunk_size: int = 512
    temperature: float = 1.0

    def __post_init__(self):
        positions = self.intervention_positions
        _integers(positions, "scoring.intervention_positions", 1)
        if tuple(sorted(positions)) != positions:
            raise ValueError("scoring.intervention_positions must be sorted")
        _choice(
            self.position_coord,
            "scoring.position_coord",
            ("completion_idx", "think_offset", "first_reflection"),
        )
        _integer(self.window_size, "scoring.window_size", 1)
        _choice(self.score_metric, "scoring.score_metric", ("forward_kl_mean", "logprob_gain_mean"))
        _integer(self.chunk_size, "scoring.chunk_size", 1)
        _number(self.temperature, "scoring.temperature", 0, open_min=True)


@dataclass(frozen=True)
class InterveneConfig:
    backend: str = "vllm"
    takeover_tokens: int = 64
    total_budget: int = 8192
    seeds: tuple[int, ...] = (0, 1)
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    repetition_penalty: float = 1.0
    require_prompt_suffix_match: bool = True
    batch_size: int = 16

    def __post_init__(self):
        _choice(self.backend, "intervene.backend", ("vllm", "hf"))
        for name in ("takeover_tokens", "total_budget", "batch_size"):
            _integer(getattr(self, name), f"intervene.{name}", 1)
        _integers(self.seeds, "intervene.seeds", 0)
        _number(self.temperature, "intervene.temperature", 0)
        _number(self.top_p, "intervene.top_p", 0, 1, open_min=True)
        _integer(self.top_k, "intervene.top_k", -1)
        if self.top_k == 0:
            raise ValueError("intervene.top_k must be -1 (disabled) or positive")
        _number(self.repetition_penalty, "intervene.repetition_penalty", 0, open_min=True)
        _boolean(self.require_prompt_suffix_match, "intervene.require_prompt_suffix_match")


@dataclass(frozen=True)
class AnalyzeConfig:
    bootstrap_replicates: int = 1000
    permutation_replicates: int = 2000
    seed: int = 42

    def __post_init__(self):
        _integer(self.bootstrap_replicates, "analyze.bootstrap_replicates", 1)
        _integer(self.permutation_replicates, "analyze.permutation_replicates", 1)
        _integer(self.seed, "analyze.seed", 0)


@dataclass(frozen=True)
class RoutingConfig:
    paths: PathsConfig = PathsConfig()
    model: ModelConfig = ModelConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    wrapper: WrapperConfig = WrapperConfig()
    scoring: ScoringConfig = ScoringConfig()
    intervene: InterveneConfig = InterveneConfig()
    analyze: AnalyzeConfig = AnalyzeConfig()

    def __post_init__(self):
        if self.intervene.total_budget >= self.model.max_model_len:
            raise ValueError("total_budget must leave room for the student prompt")
        if self.scoring.intervention_positions[-1] >= self.intervene.total_budget:
            raise ValueError("intervention_positions must leave room for takeover")

    @classmethod
    def from_yaml(cls, path):
        with Path(path).open(encoding="utf-8") as handle:
            raw = _fields(yaml.load(handle, Loader=UniqueKeyLoader), cls, "config")
        for section in fields(cls):
            name = section.name
            values = _fields(raw.get(name, {}), section.type, name)
            for key, value in values.items():
                if name == "paths" and not (key == "pool_cache_dir" and value is None):
                    values[key] = _path(value, f"paths.{key}")
                if key in ("intervention_positions", "seeds"):
                    if not isinstance(value, list):
                        raise ValueError(f"{name}.{key} must be a YAML sequence")
                    values[key] = tuple(value)
            raw[name] = section.type(**values)
        return cls(**raw)

    def to_dict(self):
        data = asdict(self)
        data["paths"] = {k: str(v) if v is not None else None for k, v in data["paths"].items()}
        data["scoring"]["intervention_positions"] = list(self.scoring.intervention_positions)
        data["intervene"]["seeds"] = list(self.intervene.seeds)
        return data


def read_samples(config):
    """CPU 阶段按 Exp02 的样本契约校验，避免导入其依赖 torch 的 score 模块。"""
    root = config.paths.sample_dir
    manifest = json.loads((root / "sample_manifest.json").read_text(encoding="utf-8"))
    path = root / "rollouts.jsonl"
    digest = file_fingerprint(path)
    if digest != manifest["rollouts_sha256"]:
        raise ValueError("rollouts.jsonl differs from sample_manifest.json")
    rows = read_jsonl(path)
    if len(rows) != manifest["rollout_count"] or len({r["rollout_id"] for r in rows}) != len(rows):
        raise ValueError("incorrect rollout count or duplicate rollout IDs")
    return rows, digest
