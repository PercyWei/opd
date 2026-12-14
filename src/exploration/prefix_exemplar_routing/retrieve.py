"""按目标题锁定近邻和非近邻例题，两条轨迹共享一次检索。"""

import json
import math
import random
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from exploration.effort_pi_diagnostic.conditions import clean_pi
from exploration.effort_pi_diagnostic.config import (
    atomic_json,
    atomic_jsonl,
    file_fingerprint,
    fingerprint,
    read_jsonl,
)
from opd_math.data.math_datasets import (
    _load_training_rows,
    deduplicate_training_rows,
    load_math500,
    normalize_problem,
)
from opd_math.rewards.math_verifier import extract_boxed_answer
from opd_math.utils.logging import StageLogger

from .config import RoutingConfig, read_samples
from .prompts import FIXED_EXEMPLAR

_TERM = re.compile(r"\\[a-z]+|[^\W\d_]+|\d+(?:\.\d+)?|[+*/=<>^%-]")


def _prepare_pool(rows, held_out, match_level=True):
    cleaned = (dict(row, problem=clean_pi(row["problem"])) for row in rows)
    rows, counts = deduplicate_training_rows(cleaned, held_out)
    fixed_key = normalize_problem(FIXED_EXEMPLAR["problem"])
    pool = []
    counts.update(missing_answers=0, fixed_duplicates=0)
    for row in rows:
        problem = row["problem"]
        key = normalize_problem(problem)
        if key == fixed_key:
            counts["fixed_duplicates"] += 1
            continue
        solution = clean_pi(row["solution"])
        level = row.get("level") or ""
        if not solution:
            raise ValueError("exemplar pool requires nonempty solutions")
        if match_level and not level:
            raise ValueError("match_level requires a nonempty exemplar level")
        answer = clean_pi(row.get("answer") or "") or extract_boxed_answer(solution)
        if not answer:
            counts["missing_answers"] += 1
            continue
        pool.append(
            {
                "problem_id": row.get("problem_id") or fingerprint(key),
                "problem": problem,
                "solution": solution,
                "answer": answer,
                "level": level,
            }
        )
    counts["usable"] = len(pool)
    if not pool:
        raise ValueError("no usable exemplars after exclusion and deduplication")
    return sorted(pool, key=lambda row: row["problem_id"]), counts


def _tfidf(problems, queries):
    """只在训练题干上拟合平滑 IDF。用倒排索引避免构造稠密的题目 × 词表矩阵。"""
    docs = [Counter(_TERM.findall(normalize_problem(p))) for p in problems]
    df = Counter(term for counts in docs for term in counts)
    idf = {term: 1 + math.log((len(docs) + 1) / (n + 1)) for term, n in df.items()}

    def vector(counts):
        weights = {k: n * idf[k] for k, n in counts.items() if k in idf}
        norm = math.sqrt(sum(v * v for v in weights.values()))
        return {k: v / norm for k, v in weights.items()}

    postings = defaultdict(list)
    for index, counts in enumerate(docs):
        for term, value in vector(counts).items():
            postings[term].append((index, value))

    scores = np.zeros((len(queries), len(problems)))
    for result, query in zip(scores, queries, strict=True):
        for term, weight in vector(Counter(_TERM.findall(normalize_problem(query)))).items():
            for index, value in postings[term]:
                result[index] += weight * value
    return scores


def _hf_embed(config, problems, queries):
    """Qwen3-Embedding 使用左侧 padding 和末 token 池化。"""
    import torch
    from transformers import AutoModel, AutoTokenizer

    name = config.retrieval.embedding_model
    trust = config.model.trust_remote_code
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left", trust_remote_code=trust)
    model = (
        AutoModel.from_pretrained(
            name, torch_dtype=getattr(torch, config.model.dtype), trust_remote_code=trust
        )
        .to("cuda")
        .eval()
    )
    texts = problems + queries
    batch = config.retrieval.embedding_batch_size
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch):
            tokens = tokenizer(texts[start : start + batch], padding=True, return_tensors="pt")
            state = model(**tokens.to("cuda"), use_cache=False).last_hidden_state[:, -1]
            vectors.append(torch.nn.functional.normalize(state.float(), dim=-1).cpu())
    embeddings = torch.cat(vectors).numpy()
    return embeddings[len(problems) :] @ embeddings[: len(problems)].T


def _embedding_settings(config):
    settings = config.retrieval
    params = {"backend": settings.embedding_backend}
    if settings.embedding_backend == "hf_embed":
        params.update(
            model=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            dtype=config.model.dtype,
            trust_remote_code=config.model.trust_remote_code,
        )
    return params


def _similarities(config, problems, queries, logger):
    settings = config.retrieval
    cache = config.paths.pool_cache_dir
    if cache is not None:
        key = fingerprint(
            [file_fingerprint(__file__), _embedding_settings(config), problems, queries]
        )
        path = cache / f"similarities-{key}.npy"
        if path.is_file():
            logger.info("Similarity cache hit", path=path)
            return np.load(path, allow_pickle=False)

    if settings.embedding_backend == "tfidf":
        scores = _tfidf(problems, queries)
    else:
        scores = _hf_embed(config, problems, queries)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite embedding similarities")
    scores = scores.clip(-1, 1)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                np.save(handle, scores, allow_pickle=False)
                handle.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    return scores


def _select(target, pool, similarities, settings):
    pid = target["problem_id"]
    key = normalize_problem(target["problem"])
    if key == normalize_problem(FIXED_EXEMPLAR["problem"]):
        return None, "target_is_fixed_exemplar"
    neighbors, placebos = [], []
    for row, sim in zip(pool, similarities, strict=True):
        if (
            (settings.match_level and row["level"] != target["level"])
            or row["problem_id"] == pid
            or sim >= settings.dedup_threshold
            or normalize_problem(row["problem"]) == key
        ):
            continue
        if sim >= settings.min_sim_neighbor:
            neighbors.append(dict(row, similarity=float(sim)))
        if sim < settings.max_sim_placebo:
            placebos.append(dict(row, similarity=float(sim)))
    if not neighbors:
        return None, "no_neighbor"
    neighbors.sort(key=lambda row: -row["similarity"])
    rng = random.Random(fingerprint([settings.seed, pid]))
    neighbor = (
        rng.choice(neighbors[: settings.neighbor_topk])
        if settings.neighbor_selection == "seeded_topk"
        else neighbors[0]
    )

    length = len(neighbor["solution"])
    candidates = [
        (row, abs(len(row["solution"]) - length) / length)
        for row in placebos
        if row["problem_id"] != neighbor["problem_id"]
    ]
    if not candidates:
        return None, "no_placebo"

    # 唯一可放宽的约束是解答字符数差。每轮增加 25 个百分点，首个非空区间内均匀抽取。
    tolerance = settings.placebo_length_tol
    minimum = min(error for _, error in candidates)
    steps = max(0, math.ceil((minimum - tolerance) / 0.25))
    tolerance = max(minimum, tolerance + steps * 0.25)
    placebo, error = rng.choice([item for item in candidates if item[1] <= tolerance])
    return {
        "problem_id": pid,
        "F": FIXED_EXEMPLAR,
        "N": neighbor,
        "R": placebo,
        "placebo_length_rel_error": error,
        "placebo_length_tol_used": tolerance,
        "placebo_length_relaxed": steps > 0,
    }, None


def run_retrieve(config: RoutingConfig, logger=None, pool=None, held_out=None) -> dict:
    logger = logger or StageLogger()
    settings = config.retrieval
    out = config.paths.output_dir
    rollouts, digest = read_samples(config)
    targets = {}
    for row in rollouts:
        target = targets.setdefault(row["problem_id"], row)
        if (target["problem"], target["level"]) != (row["problem"], row["level"]):
            raise ValueError(f"inconsistent problem or level for {row['problem_id']}")
    injected = pool is not None
    with logger.stage(
        "Retrieve exemplars",
        backend=settings.embedding_backend,
        train=settings.train_dataset,
        held_out=settings.eval_dataset,
        problems=len(targets),
    ):
        if settings.eval_dataset is None:
            held_out = []
        if pool is None:
            pool = _load_training_rows(settings.train_dataset)
            if held_out is None:
                held_out = load_math500(settings.eval_dataset)
        pool, counts = _prepare_pool(pool, held_out or [], settings.match_level)
        logger.info("Prepared exemplar pool", **counts)
        scores = _similarities(
            config,
            [row["problem"] for row in pool],
            [row["problem"] for row in targets.values()],
            logger,
        )
        records, excluded = [], {}
        for target, sims in zip(targets.values(), scores, strict=True):
            record, reason = _select(target, pool, sims, settings)
            if record is None:
                excluded[target["problem_id"]] = reason
            else:
                records.append(record)

        path = out / "exemplars.jsonl"
        manifest = {
            "retrieval": config.to_dict()["retrieval"],
            "embedding": _embedding_settings(config),
            "fixed_sha256": fingerprint(FIXED_EXEMPLAR),
            "rollouts_sha256": digest,
            "pool_sha256": fingerprint(pool),
            "injected_pool": injected,
            "pool_counts": counts,
            "problem_count": len(targets),
            "exemplar_count": len(records),
            "excluded": excluded,
            "placebo_length_relaxed": sum(r["placebo_length_relaxed"] for r in records),
            "exemplars_sha256": atomic_jsonl(path, records),
        }
        atomic_json(out / "retrieval_manifest.json", manifest)
        logger.info("Saved exemplars", path=path, pairs=len(records), excluded=len(excluded))
    return manifest


def load_exemplars(config: RoutingConfig, rollouts_sha256: str) -> tuple[dict, str]:
    out = config.paths.output_dir
    path = out / "exemplars.jsonl"
    manifest = json.loads((out / "retrieval_manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["retrieval"] != config.to_dict()["retrieval"]
        or manifest["embedding"] != _embedding_settings(config)
        or manifest["fixed_sha256"] != fingerprint(FIXED_EXEMPLAR)
        or manifest["rollouts_sha256"] != rollouts_sha256
    ):
        raise ValueError("retrieval manifest does not match config or rollouts")
    digest = file_fingerprint(path)
    if manifest["exemplars_sha256"] != digest:
        raise ValueError("exemplars.jsonl differs from retrieval_manifest.json")
    rows = read_jsonl(path)
    result = {row["problem_id"]: row for row in rows}
    if len(rows) != len(result) or len(rows) != manifest["exemplar_count"]:
        raise ValueError("incorrect exemplar count or duplicate problem IDs")
    return result, digest
