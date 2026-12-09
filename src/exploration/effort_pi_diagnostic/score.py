"""Score immutable rollout token IDs with per-teacher, per-condition caches."""

import fcntl
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from opd_math.rewards.math_verifier import extract_boxed_answer, verify_answer
from opd_math.utils.logging import StageLogger

from .conditions import CONDITIONS, clean_pi, prepare_prompt
from .config import atomic_json, atomic_jsonl, file_fingerprint, fingerprint, read_jsonl

# Non-self negative pools and K-marginalization follow THU-BPM/RLCSD (MIT).
# https://github.com/THU-BPM/RLCSD/blob/main/src/self_distill_main.py
# Copyright (c) 2026 BPM Team of Tsinghua University. MIT notice in conditions.py.

_SCORE_STATUSES = ("scored", "context_overflow", "missing_hint", "empty_completion")


def _wrong_boxed_answer(row):
    answer_text = row["text"].rsplit("</think>", 1)[-1].split("<think>", 1)[0]
    return extract_boxed_answer(clean_pi(answer_text))


def wrong_pi_candidates(target, siblings, k, seed):
    candidates = []
    for row in sorted(siblings, key=lambda sibling: sibling["rollout_id"]):
        if (
            row["problem_id"] != target["problem_id"]
            or row["rollout_id"] == target["rollout_id"]
            or row["status"] != "verified_wrong"
        ):
            continue
        answer = _wrong_boxed_answer(row)
        if answer and not verify_answer(answer, target["answer"]):
            candidates.append(row)
    rng = random.Random(f"{seed}:{target['rollout_id']}")
    return rng.sample(candidates, min(k, len(candidates)))


def marginalize_logprobs(logprobs):
    """Return the sampled-token log of the arithmetic mean of K probabilities."""
    if not logprobs or not logprobs[0]:
        raise ValueError("marginalization requires nonempty log probability vectors")
    result = []
    for values in zip(*logprobs, strict=True):
        if not all(math.isfinite(value) for value in values):
            raise ValueError("cannot marginalize nonfinite log probabilities")
        pivot = max(values)
        scaled_mean = math.fsum(math.exp(v - pivot) for v in values) / len(values)
        result.append(pivot + math.log(scaled_mean))
    return result


def _inventory(rollouts, tokenizer):
    references = {}
    for row in rollouts:
        problem_id = row["problem_id"]
        if problem_id not in references:
            solution = clean_pi(row["solution"])
            answer = clean_pi(row["answer"])
            if solution and answer:
                width = len(tokenizer.encode(solution, add_special_tokens=False))
                references[problem_id] = (solution, answer, width)
    return references


def _plan(config, tokenizer, target, condition, siblings, inventory):
    result = {"rollout_id": target["rollout_id"]}
    if target["status"] == "context_overflow":
        return dict(result, status="context_overflow", reason="sampling_budget"), []
    if not target["completion_token_ids"]:
        return dict(result, status="empty_completion"), []

    def prepare(name, solution="", answer="", max_model_len=config.max_model_len):
        return prepare_prompt(
            tokenizer,
            target,
            name,
            max_model_len,
            config.score.pi_max_tokens,
            config.score.wrapper,
            config.enable_thinking,
            solution,
            answer,
        )

    source = CONDITIONS[condition].reference
    if source is None:
        prompts = [prepare(condition)]
    elif source == "wrong":
        pool = wrong_pi_candidates(target, siblings, config.score.wrong_pi_k, config.sample.seed)
        if not pool:
            return dict(result, status="missing_hint", reason="no_nonself_wrong_rollout"), []
        result["hint_rollout_ids"] = [row["rollout_id"] for row in pool]
        prompts = [prepare(condition, row["text"], _wrong_boxed_answer(row)) for row in pool]
    else:
        solution, answer = clean_pi(target["solution"]), clean_pi(target["answer"])
        if not answer or (condition != "answer_only" and not solution):
            return dict(result, status="missing_hint", reason="missing_reference"), []
        if source == "irrelevant":
            positive = prepare("base+PI", solution, answer)
            if positive is None:
                return dict(
                    result,
                    status="context_overflow",
                    reason="matched_reference_budget",
                ), []
            target_width = len(positive.token_ids)
            match_budget = target_width + len(target["completion_token_ids"])
            neighbors = sorted(
                (pid for pid in inventory if pid != target["problem_id"]),
                key=lambda pid: (abs(inventory[pid][2] - positive.reference_tokens), pid),
            )
            answer_words = answer.split()
            for pid in neighbors:
                unrelated, unrelated_answer, _ = inventory[pid]
                if unrelated_answer.split() == answer_words:
                    continue
                prompt = prepare(condition, unrelated, unrelated_answer, match_budget)
                if (
                    prompt is not None
                    and len(prompt.token_ids) == target_width
                    and prompt.token_ids != positive.token_ids
                    and not verify_answer(unrelated_answer, answer)
                ):
                    result["hint_problem_id"] = pid
                    prompts = [prompt]
                    break
            else:
                return dict(result, status="missing_hint", reason="no_exact_length_match"), []
        else:
            prompts = [prepare(condition, solution, answer)]

    overflows = sum(prompt is None for prompt in prompts)
    if overflows:
        return dict(result, status="context_overflow", overflow_contexts=overflows), []
    return dict(
        result,
        status="scored",
        prompt_token_counts=[len(prompt.token_ids) for prompt in prompts],
        reference_tokens=[prompt.reference_tokens for prompt in prompts],
        original_reference_tokens=[prompt.original_reference_tokens for prompt in prompts],
    ), [prompt.token_ids for prompt in prompts]


def _validate_scores(values, count, rollout_id):
    if (
        not isinstance(values, list)
        or len(values) != count
        or not all(type(value) in (float, int) and math.isfinite(value) for value in values)
    ):
        raise ValueError(f"{rollout_id}: expected {count} finite completion log probabilities")


def _score_batch(scorer, work, batch_size):
    flat = [
        (result["rollout_id"], prompt, completion)
        for result, prompts, completion in work
        for prompt in prompts
    ]
    groups = defaultdict(list)
    for offset in range(0, len(flat), batch_size):
        batch = flat[offset : offset + batch_size]
        values = scorer().score([item[1] for item in batch], [item[2] for item in batch])
        for (rollout_id, _, completion), scores in zip(batch, values, strict=True):
            _validate_scores(scores, len(completion), rollout_id)
            groups[rollout_id].append(scores)
    for result, prompts, _ in work:
        if prompts:
            vectors = groups[result["rollout_id"]]
            result["logprobs"] = marginalize_logprobs(vectors) if len(vectors) > 1 else vectors[0]


def _noise_floor(config, scorer, work):
    settings = config.score
    summary = {"repeats": settings.noise_repeats, "atol": settings.noise_atol}
    if not work:
        return dict(summary, status="unavailable", rollouts=0, tokens=0)
    _score_batch(scorer, work, settings.batch_size)
    initial = [result["logprobs"] for result, _, _ in work]
    peak = total = count = 0
    for _ in range(settings.noise_repeats):
        _score_batch(scorer, work, settings.batch_size)
        for (result, _, _), first in zip(work, initial, strict=True):
            deltas = [abs(a - b) for a, b in zip(result["logprobs"], first, strict=True)]
            peak = max(peak, max(deltas))
            total += math.fsum(deltas)
            count += len(deltas)
    return dict(
        summary,
        status="passed" if peak <= settings.noise_atol else "failed",
        rollouts=len(work),
        tokens=count // settings.noise_repeats,
        max_abs=peak,
        mean_abs=total / count,
    )


def _versions(packages):
    result = {}
    for package in packages:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def _model_identity(name):
    path = Path(name).expanduser()
    if not path.is_dir():
        return {"name_or_path": name}
    files = {}
    for entry in sorted(path.iterdir()):
        if not entry.is_file():
            continue
        if entry.suffix in {".json", ".jinja", ".model", ".txt"}:
            files[entry.name] = file_fingerprint(entry)
        elif entry.suffix in {".safetensors", ".bin"}:
            stat = entry.stat()
            files[entry.name] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return {"name_or_path": str(path.resolve()), "files": files}


def _condition_fingerprints(config, sample_identity):
    module = Path(__file__)
    teacher = _model_identity(config.teacher_name_or_path)
    backend = config.verl.scoring_backend
    packages = (
        ("transformers",)
        if backend == "vllm_echo"
        else (
            "transformers",
            "verl",
            "torch",
            "ray",
            "vllm",
            "tensordict",
            "omegaconf",
        )
    )
    base = {
        **sample_identity,
        "teacher": teacher,
        "student": _model_identity(config.student_name_or_path),
        "backend": backend,
        "max_model_len": config.max_model_len,
        "enable_thinking": config.enable_thinking,
        "batch_size": config.score.batch_size,
        "temperature": 1.0,
        "packages": _versions(packages),
        "sources": {
            name: file_fingerprint(module.with_name(name))
            for name in ("score.py", "conditions.py", "verl_backend.py")
        },
    }
    if backend == "verl_ref":
        base["verl"] = asdict(config.verl)
    else:
        base["vllm_base_url"] = config.score.vllm_base_url

    fingerprints = {}
    for name, spec in CONDITIONS.items():
        treatment = {"name": name}
        if spec.reference is not None:
            treatment.update(wrapper=config.score.wrapper, pi_max_tokens=config.score.pi_max_tokens)
        if spec.reference == "wrong":
            treatment.update(k=config.score.wrong_pi_k, seed=config.sample.seed)
        fingerprints[name] = fingerprint({**base, "condition": treatment})
    return teacher, fingerprints


def _sample_inputs(config):
    root = config.output_dir
    manifest = json.loads((root / "sample_manifest.json").read_text(encoding="utf-8"))
    snapshot = (root / "rollouts.jsonl").read_bytes()
    digest = hashlib.sha256(snapshot).hexdigest()
    if digest != manifest["rollouts_sha256"]:
        raise ValueError("rollouts.jsonl SHA-256 differs from sample_manifest.json")
    if manifest["response_width"] != config.sample.max_new_tokens:
        raise ValueError("sampling response_width differs from sample.max_new_tokens")
    rows = [json.loads(line) for line in snapshot.decode().split("\n") if line.strip()]
    by_id = {row["rollout_id"]: row for row in rows}
    if len(by_id) != len(rows) or len(rows) != manifest["rollout_count"] or not rows:
        raise ValueError("sample manifest has an invalid rollout count or duplicate rollout IDs")
    return (
        rows,
        by_id,
        {
            "sample_fingerprint": manifest["sample_fingerprint"],
            "rollouts_sha256": digest,
            "response_width": manifest["response_width"],
        },
    )


def _cached_results(path, rollouts):
    if not path.exists():
        return {}
    cached = {}
    for row in read_jsonl(path):
        rid = row["rollout_id"]
        if rid not in rollouts or rid in cached:
            raise ValueError(f"{path}: unexpected or duplicate rollout ID {rid}")
        if row["status"] == "scored":
            _validate_scores(row["logprobs"], len(rollouts[rid]["completion_token_ids"]), rid)
        elif row["status"] not in _SCORE_STATUSES:
            raise ValueError(f"{path}: unknown score status {row['status']}")
        cached[rid] = row
    return cached


def run_score(config, logger=None, tokenizer=None, scorer=None, session=None):
    """Resume each condition independently and publish a complete score manifest."""
    logger = logger or StageLogger()
    root = config.output_dir
    rollouts, by_id, sample_identity = _sample_inputs(config)
    teacher_identity, fingerprints = _condition_fingerprints(config, sample_identity)
    teacher = config.teacher_name_or_path
    cache_dir = Path("scores") / fingerprint(teacher)
    manifest_path = root / "score_manifest.json"
    backend = config.verl.scoring_backend
    siblings = defaultdict(list)
    for row in rollouts:
        siblings[row["problem_id"]].append(row)
    references = None

    def get_tokenizer():
        nonlocal tokenizer
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(config.student_name_or_path)
            if teacher != config.student_name_or_path:
                teacher_tokenizer = AutoTokenizer.from_pretrained(teacher)
                if teacher_tokenizer.get_vocab() != tokenizer.get_vocab():
                    raise ValueError(
                        "teacher and student must share the same token-to-ID vocabulary"
                    )
        return tokenizer

    with ExitStack() as cleanup, (root / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        def get_scorer():
            nonlocal scorer
            if scorer is None:
                from .verl_backend import VerlTeacherScorer, VLLMEchoTeacherScorer

                if backend == "verl_ref":
                    scorer = VerlTeacherScorer(config, get_tokenizer(), session=session)
                else:
                    scorer = VLLMEchoTeacherScorer(config, get_tokenizer())
                cleanup.callback(scorer.close)
            return scorer

        def plan(row, name):
            nonlocal references
            active = row["status"] != "context_overflow" and bool(row["completion_token_ids"])
            local_tokenizer = get_tokenizer() if active else None
            if active and name == "len_matched_irrelevant_PI" and references is None:
                references = _inventory(rollouts, local_tokenizer)
            record, prompts = _plan(
                config,
                local_tokenizer,
                row,
                name,
                siblings[row["problem_id"]],
                references,
            )
            return record, prompts, row["completion_token_ids"]

        previous = (
            json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        )
        manifest = {**sample_identity, "teachers": {}}
        if all(previous.get(key) == value for key, value in sample_identity.items()):
            manifest["teachers"] = previous["teachers"]
        previous_conditions = manifest["teachers"].get(teacher, {}).get("conditions", {})
        conditions = {
            name: meta
            for name, meta in previous_conditions.items()
            if meta["fingerprint"] == fingerprints.get(name) and (root / meta["path"]).is_file()
        }
        manifest["teachers"][teacher] = {
            "model": teacher_identity,
            "backend": backend,
            "conditions": conditions,
        }
        for name in config.score.conditions:
            identity = fingerprints[name]
            relative = cache_dir / f"{name}-{identity}.jsonl"
            path = root / relative
            with logger.stage("Score condition", teacher=teacher, condition=name, path=path):
                published = conditions.get(name)
                if published and file_fingerprint(path) != published["sha256"]:
                    raise ValueError(f"{path}: SHA-256 differs from score_manifest.json")
                results = _cached_results(path, by_id)
                hits = len(results)
                pending = [row for row in rollouts if row["rollout_id"] not in results]
                batch_size = config.score.batch_size
                for offset in range(0, len(pending), batch_size):
                    work = [plan(row, name) for row in pending[offset : offset + batch_size]]
                    _score_batch(get_scorer, work, batch_size)
                    results.update((result["rollout_id"], result) for result, _, _ in work)
                    atomic_jsonl(path, (results[rid] for rid in by_id if rid in results))

                counts = dict(Counter(row["status"] for row in results.values()))
                noise = conditions.get(name, {}).get("noise_floor")
                if config.score.noise_repeats:
                    if noise is None or (noise["repeats"], noise["atol"]) != (
                        config.score.noise_repeats,
                        config.score.noise_atol,
                    ):
                        eligible = [
                            by_id[rid] for rid in by_id if results[rid]["status"] == "scored"
                        ]
                        noise_work = [plan(row, name) for row in eligible[: min(batch_size, 8)]]
                        noise = _noise_floor(config, get_scorer, noise_work)
                    logger.info("Score noise floor", condition=name, **noise)
                conditions[name] = {
                    "path": relative.as_posix(),
                    "fingerprint": identity,
                    "counts": counts,
                    "sha256": file_fingerprint(path),
                    "noise_floor": noise,
                }
                logger.info(
                    "Score counts",
                    condition=name,
                    cache_hits=hits,
                    **{status: counts.get(status, 0) for status in _SCORE_STATUSES},
                )
        atomic_json(manifest_path, manifest)
    return manifest
