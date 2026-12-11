"""用相同的采样 token 在两种 prompt 下计算条件分布。"""

import json
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from functools import cached_property
from os.path import commonprefix
from typing import Any

import numpy as np
import torch

from exploration.effort_pi_diagnostic.conditions import CONDITIONS
from exploration.effort_pi_diagnostic.config import (
    atomic_json,
    atomic_jsonl,
    file_fingerprint,
    fingerprint,
    read_jsonl,
)
from exploration.effort_pi_diagnostic.score import _inventory, _plan
from opd_math.utils.logging import StageLogger

from .config import SpotcheckConfig


def decode_forks(
    tokenizer: Any, prefix: list[int], branches: list[list[int]]
) -> tuple[str, list[str]]:
    """Split jointly decoded continuations at the last stable character of the prefix."""
    decoded = [
        tokenizer.decode(
            prefix + ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        for ids in [[], *branches]
    ]
    shared = commonprefix(decoded)
    return shared, [text[len(shared) :] for text in decoded[1:]]


def _d_y(
    logp: torch.Tensor, p: torch.Tensor, entropy: torch.Tensor, y_logp: torch.Tensor
) -> torch.Tensor:
    centered = logp + entropy.unsqueeze(-1)
    return (p.square() * centered).sum(-1) - y_logp.exp() * (y_logp + entropy)


def verify_d_y_numerics(logits_1d: torch.Tensor, y_id: int) -> dict[str, float]:
    """Compare the production expression with FP64 and a fixed-direction central difference."""
    z = torch.as_tensor(logits_1d).detach().to(device="cpu", dtype=torch.float64)
    if z.ndim != 1 or not 0 <= y_id < z.numel() or not z.isfinite().all():
        raise ValueError("expected finite 1-D logits and an in-vocabulary y_id")

    def analytic(logits: torch.Tensor) -> float:
        logp = logits.log_softmax(-1)
        p = logp.exp()
        return _d_y(logp, p, -(p * logp).sum(), logp[y_id]).item()

    def entropy(logits: torch.Tensor) -> float:
        logp = logits.log_softmax(-1)
        return -(logp.exp() * logp).sum().item()

    direction = -z.softmax(-1)
    direction[y_id] += 1
    eps = 1e-4
    diff = (entropy(z + eps * direction) - entropy(z - eps * direction)) / (2 * eps)
    fp32, fp64 = analytic(z.float()), analytic(z)
    return {
        "fp32": fp32,
        "fp64": fp64,
        "finite_difference": diff,
        "max_abs_error": max(abs(fp32 - fp64), abs(fp64 - diff), abs(fp32 - diff)),
    }


class HFDistributionScorer:
    def __init__(self, config: SpotcheckConfig, model: Any = None, tokenizer: Any = None) -> None:
        self.config = config
        self._model = model
        self._tokenizer = tokenizer
        self._pieces: dict[int, str] = {}
        self.device = getattr(model, "device", "cpu") if model is not None else config.device

    @cached_property
    def tokenizer(self) -> Any:
        if self._tokenizer is not None:
            return self._tokenizer
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.config.model_name_or_path)

    @cached_property
    def model(self) -> Any:
        if self._model is not None:
            return self._model.eval()
        from transformers import AutoModelForCausalLM

        return (
            AutoModelForCausalLM.from_pretrained(self.config.model_name_or_path, torch_dtype="auto")
            .to(self.device)
            .eval()
        )

    def piece(self, token_id: int) -> str:
        if token_id not in self._pieces:
            self._pieces[token_id] = self.tokenizer.decode(
                [token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        return self._pieces[token_id]

    @torch.inference_mode()
    def distribution(
        self,
        prompt_ids: list[int],
        completion_ids: list[int],
        positions: Sequence[int],
        condition: str,
    ) -> list[dict]:
        """One cached causal pass. Even the prompt prefill is bounded by chunk_size × vocab."""
        if not positions:
            return []
        first = len(prompt_ids) - 1  # logit at first + t predicts completion_ids[t]
        inputs = torch.tensor(
            prompt_ids + completion_ids[: positions[-1]], device=self.device
        ).unsqueeze(0)
        settings = self.config.score
        past = None
        rows = []
        for lo in range(0, inputs.size(1), settings.chunk_size):
            hi = min(lo + settings.chunk_size, inputs.size(1))
            output = self.model(input_ids=inputs[:, lo:hi], past_key_values=past, use_cache=True)
            past = output.past_key_values
            left, right = bisect_left(positions, lo - first), bisect_left(positions, hi - first)
            indices = positions[left:right]
            if not indices:
                continue
            local = [first + t - lo for t in indices]
            logp = output.logits[0, local].float().log_softmax(-1)
            p = logp.exp()
            h = -(p * logp).sum(-1)
            if condition == "len_matched_irrelevant_PI":
                rows.extend({"h": value} for value in h.tolist())
                continue
            targets = torch.tensor([completion_ids[t] for t in indices], device=self.device)
            y_logp = logp.gather(1, targets[:, None]).squeeze(1)
            ranks = 1 + (logp > y_logp[:, None]).sum(-1)
            dy = _d_y(logp, p, h, y_logp).tolist() if condition == "base" else [None] * len(indices)
            # Match greedy argmax even when several tokens share the highest BF16 logit.
            ids = logp.argmax(-1, keepdim=True)
            values = logp.gather(1, ids)
            k = min(settings.top_k, logp.size(1))
            if k > 1:
                logp.scatter_(1, ids, -torch.inf)
                alternatives, alt_ids = logp.topk(k - 1, dim=-1)
                ids = torch.cat((ids, alt_ids), dim=-1)
                values = torch.cat((values, alternatives), dim=-1)
            for ent, lp, rank, probs, tokens, d in zip(
                h.tolist(),
                y_logp.tolist(),
                ranks.tolist(),
                values.exp().tolist(),
                ids.tolist(),
                dy,
                strict=True,
            ):
                rows.append(
                    {
                        "h": ent,
                        "y_logp": lp,
                        "y_rank": rank,
                        "d_y": d,
                        "topk": [
                            {"token_id": tid, "prob": prob, "piece": self.piece(tid)}
                            for tid, prob in zip(tokens, probs, strict=True)
                        ],
                    }
                )
        return rows


def load_rollouts(config: SpotcheckConfig) -> tuple[list[dict], str]:
    path = config.sample_dir / "rollouts.jsonl"
    manifest = json.loads((config.sample_dir / "sample_manifest.json").read_text(encoding="utf-8"))
    digest = file_fingerprint(path)
    if digest != manifest["rollouts_sha256"]:
        raise ValueError("rollouts.jsonl differs from sample_manifest.json")
    rows = read_jsonl(path)
    if len(rows) != manifest["rollout_count"] or len({r["rollout_id"] for r in rows}) != len(rows):
        raise ValueError("incorrect rollout count or duplicate rollout IDs")
    return rows, digest


def run_score(
    config: SpotcheckConfig,
    logger: StageLogger | None = None,
    model: Any = None,
    tokenizer: Any = None,
) -> dict:
    logger = logger or StageLogger()
    scorer = HFDistributionScorer(config, model, tokenizer)
    rollouts, digest = load_rollouts(config)
    names = ["base", "base+PI"]
    if config.score.include_irrelevant_pi:
        names.append("len_matched_irrelevant_PI")
    inventory = (
        _inventory(rollouts, scorer.tokenizer)
        if any(CONDITIONS[name].reference == "irrelevant" for name in names)
        else {}
    )
    counts: Counter = Counter()
    plans = []
    root = config.output_dir / "scores"

    def records() -> Iterator[dict]:
        for index, row in enumerate(rollouts, 1):
            rid = row["rollout_id"]
            completion, span = row["completion_token_ids"], row["think_span"]
            if index == 1 or index % 10 == 0:
                logger.info(
                    "Score rollouts", rollout=index, total=len(rollouts), tokens=counts["tokens"]
                )
            if span is None or span[0] == span[1]:
                counts["no_think_span"] += 1
                continue
            start, stop = span
            if not 0 <= start <= stop <= len(completion) or len(row["token_pieces"]) != len(
                completion
            ):
                raise ValueError(f"{rid}: invalid think_span or token alignment")
            tok = scorer.tokenizer
            eos_index = row["eos_index"]
            end = stop if eos_index is None else min(stop, eos_index)
            excluded = {tok.eos_token_id, tok.pad_token_id}
            positions = [
                t
                for t in range(max(start, config.score.min_prefix_tokens), end)
                if completion[t] not in excluded
            ]
            if not positions:
                counts["no_eligible_tokens"] += 1
                continue
            plan = {}
            prompts = {}
            for name in names:
                meta, ids = _plan(config, tok, row, name, (), inventory)
                plan[name] = meta
                if ids:
                    prompts[name] = ids[0]
            plans.append({"rollout_id": rid, "conditions": plan})
            if "base" not in prompts or "base+PI" not in prompts:
                counts["unscorable_prompt"] += 1
                continue
            distributions = {
                name: scorer.distribution(ids, completion, positions, name)
                for name, ids in prompts.items()
            }
            controls = set(row["control_indices"])
            counts["scored_rollouts"] += 1
            for j, t in enumerate(positions):
                base, pi = distributions["base"][j], distributions["base+PI"][j]
                y_piece = scorer.piece(completion[t])
                if t and not row["token_pieces"][t - 1]:
                    # A previous byte token may end midway through a Unicode math symbol.
                    top = base["topk"] + pi["topk"]
                    token_ids = [completion[t], *(v["token_id"] for v in top)]
                    _, pieces = decode_forks(tok, completion[:t], [[tid] for tid in token_ids])
                    y_piece = pieces[0]
                    for token, piece in zip(top, pieces[1:], strict=True):
                        token["piece"] = piece
                record = {
                    "problem_id": row["problem_id"],
                    "rollout_id": rid,
                    "token_index": t,
                    "y_id": completion[t],
                    "y_piece": y_piece,
                    "piece": row["token_pieces"][t],
                    "is_control": t in controls,
                    "rel_pos": (t - start) / max(1, stop - start - 1),
                    "base_context_len": len(prompts["base"]) + t,
                    "h_base": base["h"],
                    "h_pi": pi["h"],
                    "delta_h_pi": float(np.subtract(base["h"], pi["h"], dtype=np.float32)),
                    "a_t": float(np.subtract(pi["y_logp"], base["y_logp"], dtype=np.float32)),
                    "d_y": base["d_y"],
                    "y_logp_base": base["y_logp"],
                    "y_logp_pi": pi["y_logp"],
                    "y_rank_base": base["y_rank"],
                    "y_rank_pi": pi["y_rank"],
                    "base_topk": base["topk"],
                    "pi_topk": pi["topk"],
                }
                if config.score.include_irrelevant_pi:
                    ref = distributions.get("len_matched_irrelevant_PI")
                    record["delta_h_irrelevant_pi"] = (
                        float(np.subtract(base["h"], ref[j]["h"], dtype=np.float32))
                        if ref
                        else None
                    )
                counts["tokens"] += 1
                yield record

    scores_hash = atomic_jsonl(root / "base_vs_pi.jsonl", records())
    summary = {
        "rollouts": len(rollouts),
        "counts": dict(counts),
        "rollouts_sha256": digest,
        "scores_sha256": scores_hash,
        "prompt_fingerprint": config.prompt_fingerprint,
        "score_fingerprint": fingerprint([digest, config.prompt_fingerprint, asdict(config.score)]),
        "plans": plans,
    }
    atomic_json(root / "summary.json", summary)
    logger.info("Saved distributions", path=root, **counts)
    return summary
