"""Stage 1。对题目分层抽样并保存实际送入和生成的 token ID。"""

import fcntl
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import accumulate
from pathlib import Path

from opd_math.config import EVAL_DATASET
from opd_math.data.math_datasets import (
    EVAL_SPLIT,
    TRAIN_SPLIT,
    _load_training_rows,
    deduplicate_training_rows,
    load_math500,
    normalize_problem,
)
from opd_math.rewards.math_verifier import (
    extract_boxed_answer,
    extract_final_answer,
    verify_answer,
)
from opd_math.utils.logging import StageLogger

from .conditions import build_base_messages, encode_prompt
from .config import atomic_json, atomic_jsonl, file_fingerprint, fingerprint

_THINK = re.compile(r"</?think>")


def stratified_sample(rows, n_problems, seed):
    strata = defaultdict(list)
    missing_answers = 0
    for row in rows:
        problem, solution, subject, level = (
            row[key]
            for key in (
                "problem",
                "solution",
                "type",
                "level",
            )
        )
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (
                problem,
                solution,
                subject,
                level,
            )
        ):
            raise ValueError("MATH-lighteval requires nonempty problem, solution, type and level")
        answer = row.get("answer")
        if answer is not None and not isinstance(answer, str):
            raise ValueError("MATH-lighteval answer must be a string when present")
        answer = (answer or "").strip() or extract_boxed_answer(solution)
        if not answer:
            missing_answers += 1
            continue
        strata[subject, level].append(
            {
                "problem_id": fingerprint(normalize_problem(problem)),
                "problem": problem,
                "solution": solution,
                "answer": answer,
                "subject": subject,
                "level": level,
            }
        )
    if sum(map(len, strata.values())) < n_problems:
        raise ValueError(f"fewer than {n_problems} eligible problems after MATH-500 deduplication")
    rng = random.Random(seed)
    keys = sorted(strata)
    for key in keys:
        strata[key].sort(key=lambda row: row["problem_id"])
        rng.shuffle(strata[key])
    rng.shuffle(keys)
    selected = []
    while len(selected) < n_problems:
        for key in keys:
            if strata[key]:
                selected.append(strata[key].pop())
                if len(selected) == n_problems:
                    break
    return selected, missing_answers


def _decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _prefix_pieces(tokenizer, ids, text):
    pieces, offset = [], 0
    for stop in range(1, len(ids)):
        prefix = _decode(tokenizer, ids[:stop])
        limit = min(len(prefix), len(text))
        if prefix[:limit] == text[:limit]:
            end = limit
        else:
            end = next(index for index in range(limit) if prefix[index] != text[index])
        end = max(offset, end)
        pieces.append(text[offset:end])
        offset = end
    if ids:
        pieces.append(text[offset:])
    return pieces


def decode_completion(tokenizer, ids):
    """Return exact text and token contributions, including split UTF-8 code points."""
    text = _decode(tokenizer, ids)
    decoded = {token_id: _decode(tokenizer, [token_id]) for token_id in set(ids)}
    pieces = [decoded[token_id] for token_id in ids]
    start = 0
    while start < len(ids):
        if "\ufffd" not in pieces[start]:
            start += 1
            continue
        stop = start + 1
        while stop < len(ids) and "\ufffd" in pieces[stop]:
            stop += 1
        if stop - start > 1:
            chunk = ids[start:stop]
            pieces[start:stop] = _prefix_pieces(tokenizer, chunk, _decode(tokenizer, chunk))
        start = stop
    if "".join(pieces) != text:
        pieces = _prefix_pieces(tokenizer, ids, text)
    return text, pieces


def completion_boundaries(text, pieces, *, prompt_opens_think, eos_index):
    """Map character boundaries to conservative half-open completion token spans."""
    if "".join(pieces) != text:
        raise ValueError("token pieces do not reconstruct completion text")
    offsets = list(accumulate(map(len, pieces), initial=0))
    limit = len(pieces) if eos_index is None else eos_index
    end = offsets[limit]
    markers = list(_THINK.finditer(text, 0, end))
    tag_tokens = set()
    overlaps_content = False
    for marker in markers:
        for index in range(limit):
            start, stop = offsets[index : index + 2]
            if start < marker.end() and stop > marker.start():
                tag_tokens.add(index)
                outside = text[start : marker.start()] if start < marker.start() else ""
                if stop > marker.end():
                    outside += text[marker.end() : stop]
                overlaps_content |= bool(outside.strip())

    def span(start, stop):
        indices = [
            index
            for index in range(limit)
            if (
                start <= offsets[index] < stop
                and offsets[index + 1] <= stop
                and index not in tag_tokens
            )
        ]
        if indices:
            return [indices[0], indices[-1] + 1]
        empty_at = next((index for index in range(limit) if offsets[index] >= start), limit)
        return [empty_at, empty_at]

    think = answer = None
    if not prompt_opens_think and not markers:
        answer, status = span(0, end), "no_think"
    else:
        opening = 0
        if not prompt_opens_think and markers and markers[0][0] == "<think>":
            opening = markers.pop(0).end()
        elif not prompt_opens_think:
            return think, answer, "malformed_think", sorted(tag_tokens)
        if not markers:
            think, status = span(opening, end), "unclosed_think"
        elif len(markers) == 1 and markers[0][0] == "</think>":
            closing = markers[0]
            think, answer = span(opening, closing.start()), span(closing.end(), end)
            status = "token_overlap" if overlaps_content else "ok"
        else:
            status = "malformed_think"
    return think, answer, status, sorted(tag_tokens)


def _unavailable(row, status, finish_reason=None):
    return {
        **row,
        "status": status,
        "completion_token_ids": [],
        "token_pieces": [],
        "text": "",
        "predicted_answer": None,
        "think_span": None,
        "answer_span": None,
        "boundary_status": "unavailable",
        "eos_index": None,
        "control_indices": [],
        "finish_reason": finish_reason,
    }


def annotate_rollout(
    row,
    completion_ids,
    tokenizer,
    max_new_tokens,
    eos_index=None,
    finish_reason=None,
):
    if len(completion_ids) > max_new_tokens:
        raise ValueError("rollout exceeded max_new_tokens")
    if not completion_ids:
        if eos_index is not None:
            raise ValueError("an empty completion cannot contain EOS")
        status = "truncated" if finish_reason == "length" else "extract_failed"
        return _unavailable(row, status, finish_reason)
    terminal_eos = getattr(tokenizer, "eos_token_id", None)
    if eos_index is None and completion_ids[-1] == terminal_eos:
        eos_index = len(completion_ids) - 1
    if eos_index is not None and eos_index != len(completion_ids) - 1:
        raise ValueError("effective EOS must be the last retained completion token")
    if terminal_eos in completion_ids[:-1]:
        raise ValueError("completion contains tokens after EOS")
    text, pieces = decode_completion(tokenizer, completion_ids)
    suffix = _decode(tokenizer, row["assistant_suffix_token_ids"])
    think, answer, boundary, controls = completion_boundaries(
        text,
        pieces,
        prompt_opens_think=suffix.rfind("<think>") > suffix.rfind("</think>"),
        eos_index=eos_index,
    )
    special_ids = set(getattr(tokenizer, "all_special_ids", ()))
    controls = sorted(
        set(controls)
        | {
            index
            for index, token_id in enumerate(completion_ids)
            if token_id in special_ids and index != eos_index
        }
    )
    content = "".join(pieces if eos_index is None else pieces[:eos_index])
    prediction = extract_final_answer(content)
    if eos_index is None and (
        finish_reason == "length"
        or len(completion_ids) == max_new_tokens
        or boundary == "unclosed_think"
    ):
        status = "truncated"
    elif boundary == "unclosed_think" or prediction is None:
        status = "extract_failed"
    elif verify_answer(prediction, row["answer"]):
        status = "verified_correct"
    else:
        status = "verified_wrong"
    return {
        **row,
        "completion_token_ids": completion_ids,
        "token_pieces": pieces,
        "text": text,
        "predicted_answer": prediction,
        "status": status,
        "think_span": think,
        "answer_span": answer,
        "boundary_status": boundary,
        "eos_index": eos_index,
        "control_indices": controls,
        "finish_reason": finish_reason,
    }


def run_sample(
    config,
    logger=None,
    *,
    tokenizer=None,
    sampler=None,
    rows=None,
    held_out=None,
    session=None,
):
    logger = logger or StageLogger()
    out = config.output_dir
    train_source = config.sample.train_source
    eval_source = config.sample.eval_source
    manifest_path, rollout_path = out / "sample_manifest.json", out / "rollouts.jsonl"
    if (rows is None) != (held_out is None):
        raise ValueError("supply both training and held-out rows for an injected dataset")
    injected = any(value is not None for value in (tokenizer, sampler, rows))
    identity = {
        "student": config.student_name_or_path,
        "source": [train_source, TRAIN_SPLIT],
        "held_out": [eval_source, EVAL_SPLIT],
        "enable_thinking": config.enable_thinking,
        "max_model_len": config.max_model_len,
        "sample": asdict(config.sample),
        "verl": {
            key: getattr(config.verl, key)
            for key in (
                "n_gpus_per_node",
                "nnodes",
                "rollout_name",
                "tensor_model_parallel_size",
                "gpu_memory_utilization",
                "worker_impl",
                "colocate_rollout_and_ref",
            )
        },
        "implementation": {
            name: file_fingerprint(Path(__file__).with_name(name))
            for name in (
                "sample.py",
                "conditions.py",
                "verl_backend.py",
            )
        },
        "injected": injected,
    }
    request_id = fingerprint(identity)
    if not injected and manifest_path.is_file() and rollout_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["sample_fingerprint"] == request_id and manifest[
            "rollouts_sha256"
        ] == file_fingerprint(rollout_path):
            logger.info("Sample cache hit", path=rollout_path, rollouts=manifest["rollout_count"])
            return manifest

    with logger.stage("Load and stratify problems", dataset=train_source, held_out=eval_source):
        if rows is None:
            rows = _load_training_rows(train_source)
            held_out = load_math500() if eval_source == EVAL_DATASET else load_math500(eval_source)
        deduplicated, counts = deduplicate_training_rows(rows, held_out)
        problems, missing_answers = stratified_sample(
            deduplicated,
            config.sample.n_problems,
            config.sample.seed,
        )
        logger.info(
            "Sampled problems", selected=len(problems), missing_answers=missing_answers, **counts
        )

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.student_name_or_path)
    records, pending = {}, []
    response_width = config.sample.max_new_tokens
    for problem in problems:
        prompt_ids, suffix_ids = encode_prompt(
            tokenizer,
            build_base_messages(problem["problem"]),
            config.enable_thinking,
        )
        for replicate in range(config.sample.rollouts_per_problem):
            entry = {
                **problem,
                "rollout_id": f"{problem['problem_id']}:{replicate}",
                "prompt_token_ids": prompt_ids,
                "assistant_suffix_token_ids": suffix_ids,
            }
            if len(prompt_ids) + response_width > config.max_model_len:
                records[entry["rollout_id"]] = _unavailable(entry, "context_overflow")
            else:
                pending.append(entry)

    owns_sampler = sampler is None
    try:
        with logger.stage(
            "Generate and verify rollouts", requested=len(pending), context_overflow=len(records)
        ):
            if pending and sampler is None:
                from .verl_backend import VerlRolloutSampler

                sampler = VerlRolloutSampler(config, tokenizer, session=session)
            for start in range(0, len(pending), config.sample.batch_size):
                batch = pending[start : start + config.sample.batch_size]
                outputs = sampler.sample([row["prompt_token_ids"] for row in batch])
                for row, output in zip(batch, outputs, strict=True):
                    if output["prompt_token_ids"] != row["prompt_token_ids"]:
                        raise ValueError("rollout worker returned different prompt token IDs")
                    completion_ids = output["completion_token_ids"]
                    if any(type(token) is not int or token < 0 for token in completion_ids):
                        raise ValueError("completion token IDs must be nonnegative integers")
                    if len(row["prompt_token_ids"]) + len(completion_ids) > config.max_model_len:
                        raise ValueError("rollout worker exceeded the admitted context budget")
                    records[row["rollout_id"]] = annotate_rollout(
                        row,
                        completion_ids,
                        tokenizer,
                        response_width,
                        output.get("eos_index"),
                        output.get("finish_reason"),
                    )
                logger.info(
                    "Generated rollout batch", completed=start + len(batch), total=len(pending)
                )
    finally:
        if owns_sampler and sampler is not None:
            sampler.close()

    rollouts = [
        records[f"{row['problem_id']}:{replicate}"]
        for row in problems
        for replicate in range(config.sample.rollouts_per_problem)
    ]
    statuses = Counter(row["status"] for row in rollouts)
    strata = Counter((row["subject"], row["level"]) for row in problems)
    manifest = {
        "sample_fingerprint": request_id,
        "request": identity,
        "response_width": response_width,
        "dataset_fingerprint": getattr(rows, "_fingerprint", None),
        "held_out_fingerprint": getattr(held_out, "_fingerprint", None),
        "dataset_counts": {**counts, "missing_answers": missing_answers},
        "problem_count": len(problems),
        "rollout_count": len(rollouts),
        "strata": [
            {"subject": subject, "level": level, "problems": count}
            for (subject, level), count in sorted(strata.items())
        ],
        "statuses": {
            status: statuses[status]
            for status in (
                "verified_correct",
                "verified_wrong",
                "extract_failed",
                "truncated",
                "context_overflow",
            )
        },
        "boundary_statuses": dict(Counter(row["boundary_status"] for row in rollouts)),
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".sample.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest["rollouts_sha256"] = atomic_jsonl(rollout_path, rollouts)
        atomic_json(manifest_path, manifest)
    logger.info(
        "Saved sample", rollouts=rollout_path, manifest=manifest_path, **manifest["statuses"]
    )
    return manifest
