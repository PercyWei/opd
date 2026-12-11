"""在学生的 base 上下文中展开候选，独立导出匿名任务和解盲表。"""

import csv
import io
import json
import random
from collections.abc import Callable
from functools import cache
from typing import Any

import torch

from exploration.effort_pi_diagnostic.conditions import clean_pi, prepare_prompt
from exploration.effort_pi_diagnostic.config import (
    atomic_jsonl,
    atomic_text,
    file_fingerprint,
    fingerprint,
    read_jsonl,
)
from opd_math.utils.logging import StageLogger

from .config import SpotcheckConfig
from .score import HFDistributionScorer, decode_forks, load_rollouts
from .select import STRATA, _balanced_sizes

Generator = Callable[[list[int], int], list[int]]


def suffix_loop(ids: list[int]) -> tuple[bool, int]:
    """Count consecutive copies of a 1–4 gram at the end of the continuation."""
    longest = 1
    for n in range(1, min(4, len(ids) // 2) + 1):
        end = len(ids) - n
        repeats = 1
        while end >= n and ids[end - n : end] == ids[-n:]:
            repeats += 1
            end -= n
        longest = max(longest, repeats)
    return longest >= 3, longest


def _human_csv(tasks: list[dict], private: list[dict], seed: int) -> str:
    by_id = {row["blind_item_id"]: row for row in private}
    grouped = {
        s: [t for t in tasks if by_id[t["blind_item_id"]]["sign_stratum"] == s] for s in STRATA
    }
    sizes = _balanced_sizes([len(grouped[s]) for s in STRATA], min(30, len(tasks)))
    rng = random.Random(f"{seed}/human")
    subset = []
    for sign, count in zip(STRATA, sizes, strict=True):
        if not count:
            continue
        pool = grouped[sign]
        main = [t for t in pool if by_id[t["blind_item_id"]]["group"] == "main_collapse"]
        controls = [t for t in pool if by_id[t["blind_item_id"]]["group"] == "matched_control"]
        main_count = round(count * len(main) / len(pool))
        subset.extend(rng.sample(main, main_count))
        subset.extend(rng.sample(controls, count - main_count))
    rng.shuffle(subset)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(
        out,
        fieldnames=[
            "blind_item_id",
            "problem",
            "prefix",
            "branches",
            "human_path_label",
            "human_branch_verdicts",
        ],
    )
    writer.writeheader()
    for task in subset:
        writer.writerow({**task, "branches": json.dumps(task["branches"], ensure_ascii=False)})
    return out.getvalue()


def run_expand(
    config: SpotcheckConfig,
    logger: StageLogger | None = None,
    generator: Generator | None = None,
    tokenizer: Any = None,
) -> dict:
    logger = logger or StageLogger()
    root = config.output_dir
    source = root / "selected/points.jsonl"
    stats = json.loads((source.parent / "distribution_stats.json").read_text(encoding="utf-8"))
    rollouts, digest = load_rollouts(config)
    if digest != stats["rollouts_sha256"] or file_fingerprint(source) != stats["points_sha256"]:
        raise ValueError("selected points or source rollouts changed since selection")
    if config.prompt_fingerprint != stats["prompt_fingerprint"]:
        raise ValueError("model or prompt configuration differs from scoring")
    rows = {r["rollout_id"]: r for r in rollouts}
    points = read_jsonl(source)
    hf = HFDistributionScorer(config, tokenizer=tokenizer)
    tok = hf.tokenizer

    @torch.inference_mode()
    def greedy(inputs: list[int], count: int) -> list[int]:
        from transformers import GenerationConfig

        ids = torch.tensor([inputs], device=hf.device)
        output = hf.model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            generation_config=GenerationConfig(),
            use_model_defaults=False,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            eos_token_id=None,
            forced_eos_token_id=None,
            max_new_tokens=count,
            pad_token_id=tok.pad_token_id,
        )
        return output[0, len(inputs) :].tolist()

    generate = generator if generator is not None else greedy
    length = config.expand.max_continuation_tokens

    @cache
    def prompt(rid: str, condition: str) -> list[int]:
        row = rows[rid]
        pi = condition == "base+PI"
        prepared = prepare_prompt(
            tok,
            row,
            condition,
            config.max_model_len,
            config.score.pi_max_tokens,
            config.score.wrapper,
            config.enable_thinking,
            clean_pi(row["solution"]) if pi else "",
            clean_pi(row["answer"]) if pi else "",
        )
        if prepared is None:
            raise ValueError(f"{rid}: scored {condition} prompt no longer fits")
        return prepared.token_ids

    def continuation(context: list[int], token_id: int) -> dict:
        rest = generate([*context, token_id], length - 1) if length > 1 else []
        if len(rest) != length - 1:
            raise ValueError(f"expected {length - 1} greedy successor tokens, received {len(rest)}")
        ids = [token_id, *rest]
        loop, repeats = suffix_loop(ids)
        return {"token_ids": ids, "loop_flag": loop, "repeat_count": repeats}

    tasks, private, expanded, debug = [], [], [], []
    for i, point in enumerate(points, 1):
        rid, t = point["rollout_id"], point["token_index"]
        row = rows[rid]
        completion = row["completion_token_ids"]
        if row["problem_id"] != point["problem_id"] or completion[t] != point["y_id"]:
            raise ValueError(f"{rid}:{t}: selected point is misaligned")
        prefix = completion[:t]
        base = prompt(rid, "base") + prefix
        if len(base) + length > config.max_model_len:
            raise ValueError(f"{rid}:{t}: base continuation exceeds max_model_len")
        pi = (prompt(rid, "base+PI") + prefix) if config.expand.enable_pi_control_expand else None
        item = fingerprint(["blind", config.seed, point["point_id"]])
        shuffled = list(point["candidates"])
        random.Random(fingerprint(["branches", config.seed, point["point_id"]])).shuffle(shuffled)
        local_branches, mapping = [], []
        for index, candidate in enumerate(shuffled, 1):
            bid = f"branch_{index}"
            ids = {"blind_item_id": item, "branch_id": bid}
            branch = continuation(base, candidate["token_id"])
            local_branches.append({**ids, **branch})
            mapping.append({"branch_id": bid, **candidate})
            if pi is not None:
                if len(pi) + length <= config.max_model_len:
                    control = continuation(pi, candidate["token_id"])
                    control["prefix"], texts = decode_forks(tok, prefix, [control["token_ids"]])
                    control["text"] = texts[0]
                else:
                    control = {"status": "context_overflow"}
                debug.append({**ids, **control})
        prefix_text, texts = decode_forks(tok, prefix, [b["token_ids"] for b in local_branches])
        public_branches = []
        for branch, text in zip(local_branches, texts, strict=True):
            branch["text"] = text
            expanded.append(branch)
            public_branches.append(
                {k: branch[k] for k in ("branch_id", "text", "loop_flag", "repeat_count")}
            )
        task = {
            "blind_item_id": item,
            "problem": row["problem"],
            "prefix": prefix_text,
            "branches": public_branches,
        }
        tasks.append(task)
        private.append(
            {
                **{k: v for k, v in point.items() if k != "candidates"},
                "blind_item_id": item,
                "task_sha256": fingerprint(task),
                "branches": mapping,
                "rollout_status": row["status"],
                "gold_solution": row["solution"],
                "answer": row["answer"],
                "predicted_answer": row["predicted_answer"],
            }
        )
        if i == 1 or i % 10 == 0:
            logger.info("Expanded points", points=i, total=len(points), branches=len(expanded))

    tasks.sort(key=lambda task: task["blind_item_id"])
    atomic_jsonl(root / "expanded/branches.jsonl", expanded)
    atomic_jsonl(root / "expanded/private_manifest.jsonl", private)
    if config.expand.enable_pi_control_expand:
        atomic_jsonl(root / "expanded/pi_control_branches.jsonl", debug)
    atomic_jsonl(root / "blind/tasks.jsonl", tasks)
    atomic_text(root / "blind/human_spotcheck_30.csv", _human_csv(tasks, private, config.seed))
    logger.info("Saved blind tasks", points=len(tasks), branches=len(expanded), path=root / "blind")
    return {"points": len(tasks), "branches": len(expanded)}
