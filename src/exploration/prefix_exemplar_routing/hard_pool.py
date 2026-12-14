"""竞赛题候选集、跨题例题池与按整层选择的双轨迹筛选。"""

import json
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pyarrow.parquet as pq

from exploration.effort_pi_diagnostic.conditions import encode_prompt
from exploration.effort_pi_diagnostic.config import (
    _integer,
    _number,
    atomic_json,
    atomic_jsonl,
    file_fingerprint,
    fingerprint,
    read_jsonl,
)
from exploration.effort_pi_diagnostic.sample import _unavailable, annotate_rollout
from opd_math.data.math_datasets import normalize_problem
from opd_math.data.prompts import build_prompt
from opd_math.rewards.math_verifier import verify_answer
from opd_math.utils.logging import StageLogger

from .config import InterveneConfig, ModelConfig, RoutingConfig, ScoringConfig
from .intervene import GenerationRequest, _generate, _hf_generator, _vllm_generator
from .prompts import FIXED_EXEMPLAR, load_tokenizer
from .score import eligible_positions, rollout_pairs

_NON_ANSWER = re.compile(
    r"\b(?:yes|no|true|false|prove|proof|for\s+all|none|impossible)\b", re.IGNORECASE
)


def _problem(problem, solution, answer, source, subject, difficulty=None):
    problem = (problem or "").strip()
    return {
        "problem_id": fingerprint(normalize_problem(problem)),
        "problem": problem,
        "solution": (solution or "").strip(),
        "answer": "" if answer is None else str(answer).strip(),
        "type": subject,
        "level": "competition",
        "source": source,
        "difficulty": difficulty,
    }


def _aime(raw):
    path = raw / "aime-2024/aime_2024_problems.parquet"
    if not path.is_file():
        path = raw / "aime-2024/data/train-00000-of-00001.parquet"
    for row in pq.read_table(path, columns=["ID", "Problem", "Solution", "Answer"]).to_pylist():
        yield _problem(row["Problem"], row["Solution"], row["Answer"], "aime-2024", "AIME")
    for part in ("I", "II"):
        for row in read_jsonl(raw / f"aime-2025/aime2025-{part}.jsonl"):
            yield _problem(row["question"], "", row["answer"], "aime-2025", "AIME")


def _omni(raw):
    for row in read_jsonl(raw / "omni-math/test.jsonl"):
        domain = row["domain"]
        if isinstance(domain, list):
            domain = ", ".join(domain)
        yield _problem(
            row["problem"],
            row["solution"],
            row["answer"],
            "omni-math",
            domain,
            float(row["difficulty"]),
        )


def _exemplars(raw, omni, min_difficulty):
    for row in omni:
        if row["difficulty"] >= min_difficulty:
            yield row
    with (raw / "deepscaler-preview/deepscaler.json").open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise ValueError("deepscaler.json must contain a JSON array")
    for row in rows:
        yield _problem(
            row["problem"], row["solution"], row["answer"], "deepscaler-preview", "competition"
        )


def prepare_hard_datasets(
    raw_dir,
    output_dir,
    *,
    seed=42,
    omni_strata=((5.0, 6.0, 120), (6.0, 7.0, 60), (7.0, 8.0, 60)),
    min_pool_difficulty=4.0,
    include_aime=True,
    math500_path=None,
    logger=None,
):
    logger = logger or StageLogger()
    raw, out = Path(raw_dir), Path(output_dir)
    math500 = Path(math500_path) if math500_path is not None else raw / "math-500/test.jsonl"
    _integer(seed, "seed", 0)
    rng = random.Random(seed)
    candidates = {}
    if include_aime:
        for row in _aime(raw):
            if not row["problem"] or not row["answer"]:
                raise ValueError("AIME requires a nonempty problem and answer")
            row["stratum"] = row["source"].replace("-", "_")
            candidates[row["problem_id"]] = row

    omni = list(_omni(raw))
    for low, high, quota in omni_strata:
        _integer(quota, "stratum quota", 0)
        if not low < high:
            raise ValueError("Omni-MATH difficulty intervals must have positive width")
        name = f"omni_{low:g}_{high:g}"
        eligible = {}
        for row in omni:
            pid, ans = row["problem_id"], row["answer"]
            if (
                low <= row["difficulty"] < high
                and pid not in candidates
                and row["problem"]
                and 0 < len(ans) <= 30
                and not _NON_ANSWER.search(ans)
                and verify_answer(ans, ans) is True
            ):
                eligible[pid] = row
        for pid in rng.sample(sorted(eligible), min(quota, len(eligible))):
            candidates[pid] = dict(eligible[pid], stratum=name)
        logger.info("Omni-MATH", stratum=name, eligible=len(eligible), quota=quota)

    seen = {normalize_problem(r["problem"]) for r in candidates.values()}
    seen.add(normalize_problem(FIXED_EXEMPLAR["problem"]))
    if math500.is_file():
        seen.update(normalize_problem(r["problem"]) for r in read_jsonl(math500))
    sources = Counter()

    def pool():
        for row in _exemplars(raw, omni, min_pool_difficulty):
            if not row["problem"] or not row["solution"] or not row["answer"]:
                continue
            key = normalize_problem(row["problem"])
            if key in seen:
                continue
            seen.add(key)
            sources[row["source"]] += 1
            yield row

    pool_digest = atomic_jsonl(out / "exemplar_pool.jsonl", pool())
    manifest = {
        "seed": seed,
        "omni_strata": [list(s) for s in omni_strata],
        "min_pool_difficulty": min_pool_difficulty,
        "include_aime": include_aime,
        "math500_path": str(math500) if math500.is_file() else None,
        "candidate_count": len(candidates),
        "strata": dict(Counter(r["stratum"] for r in candidates.values())),
        "pool_count": sources.total(),
        "pool_sources": dict(sources),
        "candidates_sha256": atomic_jsonl(out / "candidates.jsonl", candidates.values()),
        "exemplar_pool_sha256": pool_digest,
    }
    atomic_json(out / "preparation.json", manifest)
    logger.info(
        "Prepared",
        candidates=len(candidates),
        exemplars=sources.total(),
        math500=manifest["math500_path"],
        output=out,
    )
    return manifest


def _baseline(candidates, config, seed, generator, tokenizer, logger):
    settings, limit = config.intervene, config.model.max_model_len
    budget = settings.total_budget
    if tokenizer is None:
        tokenizer = load_tokenizer(config)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("screening requires a tokenizer EOS token ID")
    pending, records = [], {}
    for row in candidates:
        ids, suffix = encode_prompt(tokenizer, build_prompt(row["problem"]), enable_thinking=True)
        for replicate in range(2):
            rid = f"{row['problem_id']}:{replicate}"
            entry = {
                **row,
                "subject": row["type"],
                "rollout_id": rid,
                "prompt_token_ids": ids,
                "assistant_suffix_token_ids": suffix,
            }
            if len(ids) + budget > limit:
                records[rid] = _unavailable(entry, "context_overflow")
            else:
                pending.append(entry)
    logger.info("Baseline", requested=len(pending), context_overflow=len(records))
    if pending and generator is None:
        factory = _vllm_generator if settings.backend == "vllm" else _hf_generator
        generator = factory(config, eos)
    for start in range(0, len(pending), settings.batch_size):
        batch = pending[start : start + settings.batch_size]
        requests = [
            GenerationRequest(
                row["prompt_token_ids"],
                budget,
                int(fingerprint([seed, row["rollout_id"], "screen"])[:8], 16) % (2**31),
            )
            for row in batch
        ]
        outputs = _generate(generator, requests, eos, limit)
        for row, ids in zip(batch, outputs, strict=True):
            # 沿用 Exp01 的逐 token 解码、completion_boundaries 和数学判分。
            records[row["rollout_id"]] = annotate_rollout(
                row, ids, tokenizer, budget, finish_reason="stop" if ids[-1] == eos else "length"
            )
        logger.info("Screened", completed=start + len(batch), total=len(pending))
    return [records[f"{r['problem_id']}:{k}"] for r in candidates for k in range(2)]


def _metrics(pairs):
    counts = Counter(row["status"] for pair in pairs for row in pair)
    n = counts.total()
    failures = n - counts["verified_correct"]
    return {
        "problem_count": len(pairs),
        "rollout_count": n,
        "all_b_accuracy": counts["verified_correct"] / n if n else None,
        "verified_correct": counts["verified_correct"],
        "verified_wrong": counts["verified_wrong"],
        "truncated": counts["truncated"],
        "extract_failed": counts["extract_failed"],
        "context_overflow": counts["context_overflow"],
        "truncation_share_among_failures": counts["truncated"] / failures if failures else 0.0,
    }


def _select_strata(rollouts, config, acc_range, max_truncation_share, target, seed):
    strata, eligible = defaultdict(list), defaultdict(list)
    for _, pair in rollout_pairs(rollouts):
        name = pair[0]["stratum"]
        strata[name].append(pair)
        if eligible_positions(pair, config):
            eligible[name].append(pair)
    summary = {
        "strata": {
            name: {
                **_metrics(pairs),
                "eligible_t64_diff_pairs": len(eligible.get(name, [])),
                "eligible": _metrics(eligible.get(name, [])),
            }
            for name, pairs in sorted(strata.items())
        }
    }

    # 在非饱和组合中先满足截断上限，再接近目标区间并覆盖目标题数。
    low, high = acc_range
    best, chosen, names = None, [], ()
    for size in range(1, len(eligible) + 1):
        for subset in combinations(sorted(eligible), size):
            pairs = [pair for name in subset for pair in eligible[name]]
            stats = _metrics(pairs)
            acc = stats["all_b_accuracy"]
            share = stats["truncation_share_among_failures"]
            score = (
                acc in (0, 1),
                share > max_truncation_share,
                max(0, low - acc, acc - high),
                -min(target, len(pairs)),
                abs(acc - (low + high) / 2),
                share,
            )
            if best is None or score < best:
                best, chosen, names = score, pairs, subset

    reasons = []
    if best is None:
        reasons.append("no_eligible_pairs")
    else:
        if best[0]:
            reasons.append("saturated_accuracy")
        if best[1]:
            reasons.append("truncation_share_above_limit")
        if best[2]:
            reasons.append("accuracy_outside_range")
    summary.update(
        selected_strata=list(names), fallback_reasons=reasons, before_cap=_metrics(chosen)
    )
    # 截取只依据预先给定的 seed 和题目 ID，不使用任一道题的对错或生成长度。
    chosen.sort(key=lambda pair: fingerprint([seed, pair[0]["problem_id"]]))
    selected = chosen[:target]
    summary["selected"] = _metrics(selected)
    return [row for pair in selected for row in pair], summary


def screen_hard_rollouts(
    candidates_path,
    output_dir,
    *,
    model_name_or_path,
    max_model_len=16384,
    max_new_tokens=8192,
    rollouts_per_problem=2,
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    seed=42,
    batch_size=256,
    target_problems=150,
    acc_range=(0.35, 0.60),
    min_think_offset=64,
    max_truncation_share=0.75,
    backend="vllm",
    generator=None,
    tokenizer=None,
    logger=None,
):
    logger = logger or StageLogger()
    out = Path(output_dir)
    if rollouts_per_problem != 2:
        raise ValueError("Exp03 requires exactly two rollouts per problem")
    _integer(seed, "seed", 0)
    _integer(target_problems, "target_problems", 1)
    _number(max_truncation_share, "max_truncation_share", 0, 1)
    if not 0 <= acc_range[0] <= acc_range[1] <= 1:
        raise ValueError("acc_range must be an ordered interval in [0, 1]")
    config = RoutingConfig(
        model=ModelConfig(model_name_or_path=model_name_or_path, max_model_len=max_model_len),
        scoring=ScoringConfig(
            position_coord="think_offset",
            intervention_positions=(min_think_offset,),
            window_size=min_think_offset,
        ),
        intervene=InterveneConfig(
            backend=backend,
            total_budget=max_new_tokens,
            takeover_tokens=256,
            batch_size=batch_size,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        ),
    )
    candidates = read_jsonl(candidates_path)
    if not candidates or len({r["problem_id"] for r in candidates}) != len(candidates):
        raise ValueError("expected nonempty candidates with unique problem IDs")
    rollouts = _baseline(candidates, config, seed, generator, tokenizer, logger)
    digest = atomic_jsonl(out / "all_rollouts.jsonl", rollouts)
    selected, summary = _select_strata(
        rollouts, config, acc_range, max_truncation_share, target_problems, seed
    )
    manifest = {
        "problem_count": len(selected) // 2,
        "rollout_count": len(selected),
        "rollouts_sha256": atomic_jsonl(out / "rollouts.jsonl", selected),
        "max_model_len": max_model_len,
        "response_width": max_new_tokens,
        "model_name_or_path": model_name_or_path,
        "enable_thinking": True,
        "seed": seed,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "backend": backend,
    }
    atomic_json(out / "sample_manifest.json", manifest)
    summary.update(
        **manifest,
        candidates_sha256=file_fingerprint(candidates_path),
        all_rollouts_sha256=digest,
        target_problems=target_problems,
        acc_range=list(acc_range),
        min_think_offset=min_think_offset,
        max_truncation_share=max_truncation_share,
    )
    atomic_json(out / "screening_summary.json", summary)
    accuracy = summary["selected"]["all_b_accuracy"]
    logger.info(
        "Saved screen",
        strata=",".join(summary["selected_strata"]) or "-",
        problems=manifest["problem_count"],
        accuracy=f"{accuracy:.2%}" if accuracy is not None else "-",
        fallback=",".join(summary["fallback_reasons"]) or "-",
        output=out,
    )
    return summary
