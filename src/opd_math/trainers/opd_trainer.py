"""Token-level reverse-KL policy gradients with student-only rollouts."""

import json
import math
from urllib import request

import torch


def compute_reverse_kl_advantages(student_logps, teacher_logps, completion_mask):
    """Return the detached per-token reward log p_teacher - log p_rollout."""
    advantages = teacher_logps.detach().float() - student_logps.detach().float()
    return advantages.masked_fill(~completion_mask.bool(), 0.0)


def compute_policy_gradient_rkl_loss(
    student_logps, rollout_logps, advantages, completion_mask, normalizer=None
):
    """Minimize the masked importance-sampling surrogate over completion tokens."""
    mask = completion_mask.bool()
    log_ratio = (student_logps.float() - rollout_logps.detach().float()).masked_fill(~mask, 0.0)
    rewards = advantages.detach().float().masked_fill(~mask, 0.0)
    denominator = mask.sum().clamp_min(1) if normalizer is None else normalizer
    return -(log_ratio.exp() * rewards).sum() / denominator


def gather_completion_logps(
    logits, completion_ids, temperature=1.0, top_k=0, top_p=1.0, support_ids=None
):
    """Gather next-token log probabilities, with the first completion scored after the prompt."""
    n_tokens = completion_ids.size(1)
    logits = logits[:, -(n_tokens + 1) : -1, :]
    if n_tokens == 0:
        return logits[..., 0].float()

    target = completion_ids.unsqueeze(-1)
    if support_ids is None and (0 < top_k < logits.size(-1) or top_p < 1.0):
        # shortcut: Rebuilt support can differ at tied cutoffs, use sampler IDs when available.
        k = min(top_k, logits.size(-1)) if top_k > 0 else logits.size(-1)
        with torch.no_grad():
            scores, support_ids = logits.topk(k, dim=-1, sorted=True)
            if top_p < 1.0:
                masses = (scores.float() / temperature).softmax(dim=-1)
                removed = masses.cumsum(dim=-1) - masses >= top_p
                support_ids = support_ids.masked_fill(removed, -1)

    target_logits = logits.gather(-1, target).squeeze(-1).float() / temperature
    if support_ids is None:
        return target_logits - (logits.float() / temperature).logsumexp(dim=-1)

    # Padding can leave an empty support row. Give it one entry to keep backward finite.
    empty = (support_ids < 0).all(dim=-1, keepdim=True)
    support_ids = torch.where(empty, target.expand_as(support_ids), support_ids)
    support_logits = logits.gather(-1, support_ids.clamp_min(0)).float() / temperature
    support_logits = support_logits.masked_fill(support_ids < 0, -torch.inf)
    in_support = (support_ids == target).any(dim=-1)
    return (target_logits - support_logits.logsumexp(dim=-1)).masked_fill(~in_support, -torch.inf)


def _model_completion_logps(model, batch, temperature=1.0, top_k=0, top_p=1.0, support_ids=None):
    completion_ids = batch["completion_ids"]
    input_ids = torch.cat((batch["prompt_ids"], completion_ids), dim=1)
    attention_mask = torch.cat((batch["prompt_mask"], batch["completion_mask"]), dim=1)
    position_ids = attention_mask.long().cumsum(dim=1).sub(1).clamp_min(0)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        logits_to_keep=completion_ids.size(1) + 1,
        use_cache=False,
    )
    return gather_completion_logps(
        outputs.logits, completion_ids, temperature, top_k, top_p, support_ids
    )


class LocalTeacherLogprobProvider:
    """Run a frozen causal language model on chunks of the padded rollout batch."""

    def __init__(self, model, chunk_size):
        self.model = model.eval().requires_grad_(False)
        self.chunk_size = chunk_size

    @torch.no_grad()
    def __call__(self, batch):
        keys = ("prompt_ids", "prompt_mask", "completion_ids", "completion_mask")
        chunks = []
        for start in range(0, batch["prompt_ids"].size(0), self.chunk_size):
            slc = slice(start, start + self.chunk_size)
            chunks.append(
                _model_completion_logps(self.model, {key: batch[key][slc] for key in keys})
            )
        return torch.cat(chunks, dim=0).masked_fill(~batch["completion_mask"].bool(), 0.0)


class RemoteVLLMTeacherLogprobProvider:
    """Score exact token IDs through a vLLM OpenAI completions endpoint."""

    def __init__(self, model_name, base_url, chunk_size, timeout):
        self.model_name = model_name
        self.url = base_url.rstrip("/").removesuffix("/v1") + "/v1/completions"
        self.chunk_size = chunk_size
        self.timeout = timeout

    def _echo_logps(self, sequences):
        body = {
            "model": self.model_name,
            "prompt": sequences,
            "echo": True,
            "max_tokens": 0,
            "logprobs": 1,
            "return_token_ids": True,
            "add_special_tokens": False,
        }
        query = request.Request(
            self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with request.urlopen(query, timeout=self.timeout) as response:
            payload = json.load(response)

        try:
            choices = sorted(payload["choices"], key=lambda choice: choice["index"])
            if [choice["index"] for choice in choices] != list(range(len(sequences))):
                raise ValueError("choice indices do not match the request")
            echoed = []
            for tokens, choice in zip(sequences, choices, strict=True):
                if choice["prompt_token_ids"] != tokens:
                    raise ValueError("echoed token IDs differ from the request")
                logps = choice["logprobs"]["token_logprobs"]
                if len(logps) != len(tokens):
                    raise ValueError("echoed logprob count differs from the token count")
                echoed.append(logps)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid vLLM teacher response from {self.url}: {exc}") from exc
        return echoed

    def __call__(self, batch):
        prompt_mask = batch["prompt_mask"].bool().cpu()
        completion_mask = batch["completion_mask"].bool().cpu()
        prompts = [
            row[mask].tolist()
            for row, mask in zip(batch["prompt_ids"].cpu(), prompt_mask, strict=True)
        ]
        completions = [
            row[mask].tolist()
            for row, mask in zip(batch["completion_ids"].cpu(), completion_mask, strict=True)
        ]
        result = torch.zeros(completion_mask.shape, dtype=torch.float32)
        active = [index for index, tokens in enumerate(completions) if tokens]
        for start in range(0, len(active), self.chunk_size):
            indices = active[start : start + self.chunk_size]
            if any(not prompts[index] for index in indices):
                raise ValueError("A completion needs at least one prompt token for causal scoring")
            sequences = [prompts[index] + completions[index] for index in indices]
            for index, logps in zip(indices, self._echo_logps(sequences), strict=True):
                scores = logps[len(prompts[index]) :]
                if any(
                    type(score) not in (int, float) or not math.isfinite(score) for score in scores
                ):
                    raise ValueError(
                        "vLLM teacher returned a missing or non-finite completion logprob"
                    )
                result[index, completion_mask[index]] = torch.tensor(scores)
        return result.to(batch["completion_ids"].device)


def _rollout_placeholder(completions, **kwargs):
    # GRPO requires a reward function; its per-sequence advantages are replaced before training.
    return [0.0] * len(completions)


def create_reverse_kl_opd_trainer(base_trainer=None):
    if base_trainer is None:
        from trl import GRPOTrainer

        base_trainer = GRPOTrainer

    class ReverseKLOPDTrainer(base_trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, reward_funcs=_rollout_placeholder, **kwargs)

        def _student_logps(self, model, batch):
            return _model_completion_logps(
                model, batch, self.temperature, self.top_k, self.top_p, batch.get("sampling_mask")
            )

        @torch.no_grad()
        def _generate_and_score_completions(self, inputs):
            batch = super()._generate_and_score_completions(inputs)
            mask = batch["completion_mask"].bool()
            rollout_logps = batch.get("sampling_per_token_logps")
            if rollout_logps is None:
                if self.use_vllm:
                    raise RuntimeError(
                        "vLLM rollouts must return sampled-token logprobs for policy-gradient OPD"
                    )
                rollout_logps = self._student_logps(self.model, batch)
            teacher_logps = self.teacher_logprob_provider(batch)
            if not (
                torch.isfinite(rollout_logps[mask]).all()
                and torch.isfinite(teacher_logps[mask]).all()
            ):
                raise RuntimeError(
                    "OPD requires finite teacher and rollout logprobs on completion tokens"
                )
            advantages = compute_reverse_kl_advantages(rollout_logps, teacher_logps, mask)
            batch["rollout_logps"] = rollout_logps
            batch["advantages"] = advantages
            totals = self.accelerator.reduce(
                torch.stack([-advantages.sum(), mask.sum()]), reduction="sum"
            )
            mode = "train" if self.model.training else "eval"
            self._metrics[mode]["opd/reverse_kl"].append(
                (totals[0] / totals[1].clamp_min(1)).item()
            )
            return batch

        def _compute_loss(self, model, inputs):
            token_count = torch.as_tensor(
                inputs["num_items_in_batch"], device=inputs["completion_ids"].device
            )
            normalizer = token_count.clamp_min(1) / self.accelerator.num_processes
            if self.model.training:
                normalizer = (
                    normalizer
                    * self.current_gradient_accumulation_steps
                    / self.args.steps_per_generation
                )
            return compute_policy_gradient_rkl_loss(
                self._student_logps(model, inputs),
                inputs["rollout_logps"],
                inputs["advantages"],
                inputs["completion_mask"],
                normalizer=normalizer,
            )

    return ReverseKLOPDTrainer
