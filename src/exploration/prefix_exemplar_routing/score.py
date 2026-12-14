"""按同题双前缀检查接管资格，在已经生成的思考窗口上打分。"""

import json
import math
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

from exploration.effort_pi_diagnostic.config import (
    atomic_json,
    atomic_jsonl,
    file_fingerprint,
    fingerprint,
    read_jsonl,
)
from opd_math.utils.logging import StageLogger

from .config import RoutingConfig, read_samples
from .prompts import encode_prompts, load_tokenizer
from .retrieve import load_exemplars

_CUES = ("wait", "alternatively", "hold on", "hmm", "let me reconsider", "let me check", "actually")
_REFLECTION = re.compile(r"\b(?:" + "|".join(_CUES) + r")\b", re.IGNORECASE)
_MAX_CUE_LEN = max(map(len, _CUES))


def rollout_pairs(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["problem_id"]].append(row)
    for pid, pair in grouped.items():
        if len(pair) != 2:
            raise ValueError(f"expected two rollouts for {pid}, got {len(pair)}")
        if any(pair[0][k] != pair[1][k] for k in ("problem", "level", "answer")):
            raise ValueError(f"inconsistent target for {pid}")
        yield pid, sorted(pair, key=lambda row: row["rollout_id"])


def _first_reflection(pieces, min_idx, end):
    # 只需保留可能跨 token 的最长短语及其左侧词边界。右侧词边界按当前前缀判定。
    tail = "".join(pieces[: min_idx - 1])[-_MAX_CUE_LEN:]
    for idx in range(min_idx, end + 1):
        text = tail + pieces[idx - 1]
        if any(match.end() > len(tail) for match in _REFLECTION.finditer(text)):
            return idx
        tail = text[-_MAX_CUE_LEN:]
    return None


def _index(row, t, scoring):
    span = row.get("think_span")
    if not isinstance(span, list) or len(span) != 2 or any(type(v) is not int for v in span):
        return None
    start, end = span
    if not 0 <= start < end <= len(row["completion_token_ids"]):
        return None
    idx = t if scoring.position_coord == "completion_idx" else start + t
    eos = row["eos_index"]
    if eos is not None:
        end = min(end, eos)
    if idx - scoring.window_size < start or idx > end:
        return None
    if scoring.position_coord == "first_reflection":
        return _first_reflection(row["token_pieces"], idx, end)
    return idx


def eligible_positions(pair, config, prompts=None):
    """返回 t 到两个绝对下标的映射。预检时只知道采样的 B 长度。"""
    settings, limit = config.intervene, config.model.max_model_len
    plan = {}
    for t in config.scoring.intervention_positions:
        indices = []
        for i, row in enumerate(pair):
            idx = _index(row, t, config.scoring)
            if idx is None or idx >= settings.total_budget:
                break
            ids = prompts[i] if prompts is not None else {"B": row["prompt_token_ids"]}
            takeover = min(settings.takeover_tokens, settings.total_budget - idx)
            if len(ids["B"]) + settings.total_budget > limit:
                break
            if any(len(prompt) + idx + takeover > limit for prompt in ids.values()):
                break
            indices.append(idx)
        if len(indices) == 2 and (
            pair[0]["completion_token_ids"][: indices[0]]
            != pair[1]["completion_token_ids"][: indices[1]]
        ):
            plan[t] = indices
    return plan


class HFScorer:
    """每种条件一次 KV 缓存重放。只保留所需位置的全词表 FP32 对数概率。"""

    def __init__(self, config, model=None):
        if model is None:
            import torch
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(
                config.model.model_name_or_path,
                torch_dtype=getattr(torch, config.model.dtype),
                trust_remote_code=config.model.trust_remote_code,
            ).to("cuda")
        self.model = model.eval()
        self.settings = config.scoring

    def _log_probs(self, prompt, prefix, positions):
        import torch

        first = len(prompt) - 1  # first + j 预测 y[j]，最后一个目标无需作为输入。
        ids = torch.tensor([prompt + prefix[:-1]], device=self.model.device)
        past, chunks = None, []
        size = self.settings.chunk_size
        for lo in range(0, ids.size(1), size):
            hi = min(lo + size, ids.size(1))
            output = self.model(input_ids=ids[:, lo:hi], past_key_values=past, use_cache=True)
            past = output.past_key_values
            left = bisect_left(positions, lo - first)
            right = bisect_left(positions, hi - first)
            if left < right:
                local = [first + j - lo for j in positions[left:right]]
                logits = output.logits[0, local].float()
                chunks.append((logits / self.settings.temperature).log_softmax(-1))
            del output
        return torch.cat(chunks)

    def __call__(self, prompts, prefix, positions):
        import torch

        with torch.inference_mode():
            targets = torch.tensor([prefix[j] for j in positions], device=self.model.device)
            base = self._log_probs(prompts["B"], prefix, positions)
            sampled = base.gather(1, targets[:, None])
            traces = {"student_entropy": (-(base.exp() * base).sum(-1)).tolist()}
            for condition in ("F", "N", "R"):
                logp = self._log_probs(prompts[condition], prefix, positions)
                p = logp.exp()
                c = condition.lower()
                traces[f"teacher_entropy_{c}"] = (-(p * logp).sum(-1)).tolist()
                traces[f"fkl_{c}"] = (p * (logp - base)).sum(-1).tolist()
                gain = logp.gather(1, targets[:, None]) - sampled
                traces[f"logprob_gain_{c}"] = gain.flatten().tolist()
                del p, logp
            return traces


def score_prefixes(rollout, prompts, indices, config, scorer):
    """scorer 只接收四组 prompt、截至最晚干预点的前缀和有序目标下标。"""
    width = config.scoring.window_size
    positions = sorted({j for idx in indices.values() for j in range(idx - width, idx)})
    prefix = rollout["completion_token_ids"][: max(indices.values())]
    traces = scorer(prompts, prefix, positions)
    metric = "fkl" if config.scoring.score_metric == "forward_kl_mean" else "logprob_gain"
    prompt_digest = fingerprint(prompts)
    start = rollout["think_span"][0]
    results = {}
    for t, idx in indices.items():
        lo = bisect_left(positions, idx - width)
        means = {
            f"{name}_mean": math.fsum(values[lo : lo + width]) / width
            for name, values in traces.items()
        }
        row = {
            "problem_id": rollout["problem_id"],
            "rollout_id": rollout["rollout_id"],
            "prompt_fingerprint": prompt_digest,
            "t": t,
            "t_idx": idx,
            "student_entropy_last": traces["student_entropy"][lo + width - 1],
            # 用预设预算归一化，不能用实际终止位置或完整思考段长度。
            "rel_pos": (idx - start) / (config.intervene.total_budget - start),
            **means,
        }
        for c in ("n", "r"):
            row[f"s_{c}f"] = means[f"{metric}_{c}_mean"] - means[f"{metric}_f_mean"]
            row[f"teacher_entropy_diff_{c}f"] = (
                means[f"teacher_entropy_{c}_mean"] - means["teacher_entropy_f_mean"]
            )
        results[t] = row
    return results


def _rank(rows):
    for contrast in ("nf", "rf"):
        high, low = sorted(rows, key=lambda r: (-r[f"s_{contrast}"], r["rollout_id"]))
        high[f"{contrast}_high"], high[f"{contrast}_low"] = True, False
        low[f"{contrast}_high"], low[f"{contrast}_low"] = False, True


def _score_inputs(config, samples_digest, exemplars_digest):
    settings = config.to_dict()
    return {
        "rollouts_sha256": samples_digest,
        "exemplars_sha256": exemplars_digest,
        "model": settings["model"],
        "wrapper": settings["wrapper"],
        "scoring": settings["scoring"],
        "total_budget": config.intervene.total_budget,
        "takeover_tokens": config.intervene.takeover_tokens,
        "require_prompt_suffix_match": config.intervene.require_prompt_suffix_match,
        "prompts_sha256": file_fingerprint(Path(__file__).with_name("prompts.py")),
    }


def run_score(config: RoutingConfig, logger=None, scorer=None, tokenizer=None):
    logger = logger or StageLogger()
    if scorer is None:
        # Exp02 的 score 模块在顶层依赖 torch，仅模型重放时导入。
        from exploration.entropy_flow_spotcheck.score import load_rollouts

        rows, digest = load_rollouts(config.paths)
    else:
        rows, digest = read_samples(config)
    exemplars, exemplar_digest = load_exemplars(config, digest)
    if not exemplars:
        raise ValueError("no matched exemplars, inspect retrieval_manifest.json")
    if tokenizer is None:
        tokenizer = load_tokenizer(config)
    results, counts = [], Counter()
    for i, (pid, pair) in enumerate(rollout_pairs(rows), 1):
        if pid not in exemplars:
            continue
        prompts = [encode_prompts(tokenizer, row, exemplars[pid], config) for row in pair]
        plan = eligible_positions(pair, config, prompts)
        if not plan:
            continue
        if scorer is None:
            scorer = HFScorer(config)
        if i % 10 == 0 or not results:
            logger.info("Scoring", problem=i, scored_prefixes=len(results))
        scored = [
            score_prefixes(row, prompts[k], {t: v[k] for t, v in plan.items()}, config, scorer)
            for k, row in enumerate(pair)
        ]
        for t in plan:
            ranked = [s[t] for s in scored]
            _rank(ranked)
            results.extend(ranked)
            counts[t] += 1
    if not results:
        raise ValueError("no eligible rollout pairs after window, prefix and budget checks")
    path = config.paths.output_dir / "routing_scores.jsonl"
    manifest = {
        "inputs": _score_inputs(config, digest, exemplar_digest),
        "score_count": len(results),
        "eligible_pairs": {str(t): counts[t] for t in config.scoring.intervention_positions},
        "routing_scores_sha256": atomic_jsonl(path, results),
    }
    atomic_json(config.paths.output_dir / "score_manifest.json", manifest)
    logger.info("Saved scores", path=path, pairs=manifest["eligible_pairs"])
    return manifest


def load_scored_inputs(config):
    rows, digest = read_samples(config)
    exemplars, exemplar_digest = load_exemplars(config, digest)
    root = config.paths.output_dir
    manifest = json.loads((root / "score_manifest.json").read_text(encoding="utf-8"))
    if manifest["inputs"] != _score_inputs(config, digest, exemplar_digest):
        raise ValueError("score manifest does not match config or upstream inputs")
    path = root / "routing_scores.jsonl"
    if file_fingerprint(path) != manifest["routing_scores_sha256"]:
        raise ValueError("routing_scores.jsonl differs from score_manifest.json")
    scores = read_jsonl(path)
    if len(scores) != manifest["score_count"]:
        raise ValueError("incorrect score count")
    inputs = {**manifest["inputs"], "routing_scores_sha256": manifest["routing_scores_sha256"]}
    return rows, exemplars, scores, inputs
