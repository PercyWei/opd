"""t = 0 时让同一条件完成整段生成，按题比较四种提示的准确率。"""

import json
from dataclasses import asdict
from datetime import datetime

import numpy as np

from exploration.effort_pi_diagnostic.config import (
    atomic_json,
    atomic_jsonl,
    atomic_text,
    file_fingerprint,
    fingerprint,
    read_jsonl,
)
from opd_math.utils.logging import StageLogger

from .analyze import _diagnostics, _paired_inference
from .config import RoutingConfig, read_samples
from .intervene import (
    GenerationRequest,
    Generator,
    _generate,
    _grade,
    _hf_generator,
    _vllm_generator,
)
from .prompts import CONDITIONS, encode_prompts, load_tokenizer
from .retrieve import load_exemplars


def _generate_results(config, problems, exemplars, manifest, generator, tokenizer, logger):
    root = config.paths.output_dir / "ceiling"
    meta = root / "ceiling_manifest.json"
    parts = root / ".parts"
    settings, limit = config.intervene, config.model.max_model_len
    if tokenizer is None:
        tokenizer = load_tokenizer(config)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("ceiling requires a tokenizer EOS token ID")

    # 任一条件容纳不下整个预算就整题排除，四组始终使用相同题集。
    prompts, excluded = {}, []
    for pid, row in problems.items():
        encoded = encode_prompts(tokenizer, row, exemplars[pid], config)
        if max(map(len, encoded.values())) + settings.total_budget > limit:
            excluded.append(pid)
        else:
            prompts[pid] = encoded
    if not prompts:
        raise ValueError("no problems fit the full ceiling budget under all four conditions")
    digest = fingerprint(prompts)
    if manifest.setdefault("encoded_prompts_sha256", digest) != digest:
        raise ValueError("ceiling prompt token IDs changed since checkpoint")
    manifest.update(problem_count=len(prompts), excluded_context=excluded)
    tasks = [
        (pid, seed, condition)
        for pid in prompts
        for seed in settings.seeds
        for condition in CONDITIONS
    ]
    checkpoints = []
    for i, digest in enumerate(manifest["batches"]):
        part = parts / f"{i}.jsonl"
        if file_fingerprint(part) != digest:
            raise ValueError(f"ceiling checkpoint digest mismatch: {part}")
        checkpoints.append(part)
    done = manifest["result_count"]
    logger.info(
        "Ceiling plan",
        problems=len(prompts),
        excluded_context=len(excluded),
        total=len(tasks),
        resumed=done,
        output=root,
    )
    if done < len(tasks) and generator is None:
        factory = _vllm_generator if settings.backend == "vllm" else _hf_generator
        generator = factory(config, eos)
    for start in range(done, len(tasks), settings.batch_size):
        batch = tasks[start : start + settings.batch_size]
        requests = [
            GenerationRequest(
                prompts[pid][condition],
                settings.total_budget,
                int(fingerprint([pid, seed, "ceiling"])[:8], 16) % (2**31),
            )
            for pid, seed, condition in batch
        ]
        outputs = _generate(generator, requests, eos, limit)
        # 复用接管判分协议。原轨迹只提供题目和提示，前缀与交还阶段均为空。
        results = (
            _grade(
                (pid, problems[pid]["rollout_id"], 0, seed, condition),
                [],
                ids,
                [],
                problems[pid],
                exemplars[pid],
                tokenizer,
            )
            for (pid, seed, condition), ids in zip(batch, outputs, strict=True)
        )
        part = parts / f"{len(checkpoints)}.jsonl"
        manifest["batches"].append(atomic_jsonl(part, results))
        checkpoints.append(part)
        manifest["result_count"] += len(batch)
        atomic_json(meta, manifest)
        if start == done or len(checkpoints) % 10 == 0:
            logger.info("Ceiling generated", completed=manifest["result_count"], total=len(tasks))

    manifest["results_sha256"] = atomic_jsonl(
        root / "results.jsonl", (row for part in checkpoints for row in read_jsonl(part))
    )
    manifest["complete"] = True
    del manifest["batches"]
    atomic_json(meta, manifest)
    for part in checkpoints:
        part.unlink()
    parts.rmdir()


def _state(row):
    if row["truncated"]:
        return "truncated"
    return "verified_correct" if row["correct"] else "finished_wrong"


def _analyze(results, config, manifest):
    seeds, settings = config.intervene.seeds, config.analyze
    n = manifest["problem_count"]
    # 生成和断点合并都按题、种子、条件排列；每个条件内的顺序一一对应。
    records = {c: [r for r in results if r["condition"] == c] for c in CONDITIONS}
    policies = {
        f"All {c}": np.array([r["correct"] for r in rows]).reshape(n, len(seeds)).mean(axis=1)
        for c, rows in records.items()
    }
    contrasts = {
        f"All {a} - All {b}": policies[f"All {a}"] - policies[f"All {b}"]
        for a, b in ("NB", "NF", "NR", "FB", "RB", "FR")
    }
    rng = np.random.default_rng([settings.seed, 0])
    draws = rng.multinomial(n, np.full(n, 1 / n), size=settings.bootstrap_replicates)
    signs = rng.choice([-1, 1], size=(settings.permutation_replicates, n))
    diagnostics = _diagnostics(records)
    states = ("verified_correct", "finished_wrong", "truncated")
    for c, rows in records.items():
        transitions = {a: dict.fromkeys(states, 0) for a in states}
        for baseline, row in zip(records["B"], rows, strict=True):
            transitions[_state(baseline)][_state(row)] += 1
        diagnostics[c].update(
            finished_wrong_rate=sum(t["finished_wrong"] for t in transitions.values()) / len(rows),
            transitions_vs_B=transitions,
        )
    return {
        "n_problems": n,
        "excluded_context": manifest["excluded_context"],
        "seeds": list(seeds),
        "total_budget": config.intervene.total_budget,
        "analysis": asdict(settings),
        "policies": {name: float(values.mean()) for name, values in policies.items()},
        "contrasts": _paired_inference(contrasts, draws, signs),
        "diagnostics": diagnostics,
    }


def _report(metrics, created_at):
    revised = datetime.now().astimezone().strftime("%Y%m%d %H:%M:%S %z")
    lines = [
        f"# {created_at[:8]}_全程例题提示的准确率上限探测",
        "",
        f"创建时间 {created_at}  ",
        f"最后修订时间 {revised}",
        "",
        f"t = 0，L = full，每条最多生成 {metrics['total_budget']} 个 token。"
        f"共 {metrics['n_problems']} 题，另有 {len(metrics['excluded_context'])} 题因上下文不足排除。"
        f"先对每题的种子 {metrics['seeds']} 取平均，再对题等权平均。无 EOS 的截断计错。",
        "",
        "| 策略 | 准确率 | 截断率 | 完成且错误占比 | 完成时准确率 | 平均生成长度 "
        "| B 错转对 | B 对转错 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c, d in metrics["diagnostics"].items():
        acc = d["finished_accuracy"]
        finished = "—" if acc is None else f"{acc:.2%}"
        name = f"All {c}"
        lines.append(
            f"| {name} | {metrics['policies'][name]:.2%} | {d['truncation_rate']:.2%} "
            f"| {d['finished_wrong_rate']:.2%} | {finished} | {d['mean_generated_length']:.1f} "
            f"| {d['B_wrong_to_right']:.2%} | {d['B_right_to_wrong']:.2%} |"
        )
    lines += [
        "",
        "完成时准确率仅统计已完成的生成。其余比例以全部同题同种子配对为分母。"
        "正确、完成且错误、截断之间的逐项转移计数见 metrics.json 的 transitions_vs_B。",
        "",
        f"按题配对 bootstrap {metrics['analysis']['bootstrap_replicates']} 次，"
        f"按题随机翻转差值符号 {metrics['analysis']['permutation_replicates']} 次。",
        "",
        "| 对比 | 准确率差 | 95% 区间 | 双侧 p |",
        "|---|---:|---:|---:|",
    ]
    for name, contrast in metrics["contrasts"].items():
        low, high = contrast["ci95"]
        lines.append(
            f"| {name} | {contrast['estimate']:.2%} | [{low:.2%}, {high:.2%}] "
            f"| {contrast['p_value']:.4g} |"
        )
    lines += [
        "",
        "| 条件 | 对照例题 | 独有数字命中率 | 答案复用率 | 平均最长重合长度 |",
        "|---|---|---:|---:|---:|",
    ]
    for c, d in metrics["diagnostics"].items():
        for ref, copy in d["copying"].items():
            lines.append(
                f"| {c} | {ref} | {copy['number_hit_rate']:.2%} "
                f"| {copy['copied_answer_rate']:.2%} | {copy['mean_overlap']:.2f} |"
            )
    return "\n".join(lines) + "\n"


def run_ceiling(
    config: RoutingConfig,
    logger: StageLogger | None = None,
    generator: Generator | None = None,
    tokenizer=None,
) -> dict:
    logger = logger or StageLogger()
    root = config.paths.output_dir / "ceiling"
    path, meta = root / "results.jsonl", root / "ceiling_manifest.json"
    rows, digest = read_samples(config)
    exemplars, exemplar_digest = load_exemplars(config, digest)
    problems = {}
    for row in rows:
        pid = row["problem_id"]
        if pid in exemplars:
            first = problems.setdefault(pid, row)
            fields = ("problem", "answer", "prompt_token_ids", "assistant_suffix_token_ids")
            if any(row[key] != first[key] for key in fields):
                raise ValueError(f"inconsistent ceiling target or prompt for {pid}")
    del rows
    if not problems:
        raise ValueError("no matched exemplars, inspect retrieval_manifest.json")

    settings = config.to_dict()
    del settings["intervene"]["takeover_tokens"]
    inputs = {
        "rollouts_sha256": digest,
        "exemplars_sha256": exemplar_digest,
        "model": settings["model"],
        "wrapper": settings["wrapper"],
        "intervene": settings["intervene"],
    }
    if meta.exists():
        manifest = json.loads(meta.read_text(encoding="utf-8"))
        if manifest["inputs"] != inputs:
            raise ValueError("ceiling config or inputs changed, use a separate output_dir")
    else:
        if path.exists():
            raise ValueError("cannot resume results without ceiling_manifest.json")
        manifest = {
            "inputs": inputs,
            "created_at": datetime.now().astimezone().strftime("%Y%m%d %H:%M:%S %z"),
            "complete": False,
            "result_count": 0,
            "batches": [],
        }
    if not manifest["complete"]:
        _generate_results(config, problems, exemplars, manifest, generator, tokenizer, logger)
    elif file_fingerprint(path) != manifest["results_sha256"]:
        raise ValueError("ceiling results.jsonl digest mismatch")

    metrics = _analyze(read_jsonl(path), config, manifest)
    atomic_json(root / "metrics.json", metrics)
    atomic_text(root / "report.md", _report(metrics, manifest["created_at"]))
    logger.info("Saved ceiling analysis", problems=metrics["n_problems"], report=root / "report.md")
    return metrics
