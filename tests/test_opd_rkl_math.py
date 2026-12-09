import io
import json
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from opd_math.trainers import opd, opd_trainer
from opd_math.trainers.opd_trainer import (
    LocalTeacherLogprobProvider,
    RemoteVLLMTeacherLogprobProvider,
    compute_policy_gradient_rkl_loss,
    compute_reverse_kl_advantages,
    create_reverse_kl_opd_trainer,
    gather_completion_logps,
)


def test_policy_gradient_matches_exact_reverse_kl_in_expectation():
    logits = torch.tensor([0.2, -0.4, 0.7], requires_grad=True)
    student = logits.log_softmax(dim=-1).unsqueeze(0)
    teacher = torch.tensor([[0.15, 0.75, 0.10]]).log().requires_grad_()
    mask = torch.ones_like(student, dtype=torch.bool)
    rollout = student.detach().requires_grad_()
    sampled_rewards = compute_reverse_kl_advantages(rollout, teacher, mask)
    assert not sampled_rewards.requires_grad
    assert torch.allclose(sampled_rewards, teacher.detach() - student.detach())

    # Enumerate all actions and weight by their rollout probability to get the expected update.
    surrogate = compute_policy_gradient_rkl_loss(
        student, rollout, sampled_rewards * rollout.detach().exp(), mask, normalizer=1
    )
    expected = (student.exp() * (student - teacher.detach())).sum()
    expected_grad = torch.autograd.grad(expected, logits, retain_graph=True)[0]
    surrogate.backward()
    assert torch.allclose(logits.grad, expected_grad)
    assert rollout.grad is None
    assert teacher.grad is None


def test_padding_values_cannot_affect_loss_or_gradients():
    student = torch.tensor([[-0.3, float("nan"), float("inf")]], requires_grad=True)
    rollout = torch.tensor([[-0.5, float("inf"), float("nan")]])
    teacher = torch.tensor([[-0.1, float("nan"), float("inf")]])
    mask = torch.tensor([[True, False, False]])
    advantages = compute_reverse_kl_advantages(rollout, teacher, mask)
    loss = compute_policy_gradient_rkl_loss(student, rollout, advantages, mask)
    loss.backward()
    expected = -0.4 * torch.exp(torch.tensor(0.2))
    assert loss.item() == pytest.approx(expected.item())
    assert torch.allclose(student.grad, torch.tensor([[expected.item(), 0.0, 0.0]]))

    student.grad = None
    empty_loss = compute_policy_gradient_rkl_loss(
        student, rollout, advantages, torch.zeros_like(mask)
    )
    empty_loss.backward()
    assert empty_loss.item() == 0.0
    assert torch.equal(student.grad, torch.zeros_like(student))


def test_causal_completion_logps_and_sampling_support():
    logits = torch.tensor([[[1.0, 0.0, -2.0], [0.0, 2.0, 1.0], [1.0, 3.0, 2.0], [3.0, 1.0, 0.0]]])
    ids = torch.tensor([[1, 2]])
    actual = gather_completion_logps(logits, ids)
    expected = logits[:, 1:3].log_softmax(dim=-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(actual, expected)

    kept = gather_completion_logps(logits, ids, temperature=0.5, top_k=2, top_p=0.99)
    expected = (torch.tensor([2.0, 1.0]) / 0.5).log_softmax(dim=-1)
    assert torch.allclose(kept, expected.unsqueeze(0))
    dropped = gather_completion_logps(logits, ids, temperature=0.5, top_k=2, top_p=0.8)
    assert dropped[0, 0] == 0 and dropped[0, 1] == -torch.inf
    support = torch.tensor([[[1, -1], [2, -1]]])
    assert torch.equal(gather_completion_logps(logits, ids, support_ids=support), torch.zeros(1, 2))


def _batch():
    return {
        "prompt_ids": torch.tensor([[0, 3], [4, 5], [0, 1]]),
        "prompt_mask": torch.tensor([[0, 1], [1, 1], [0, 1]]),
        "completion_ids": torch.tensor([[6, 0], [7, 8], [0, 0]]),
        "completion_mask": torch.tensor([[1, 0], [1, 1], [0, 0]]),
    }


def test_local_teacher_is_frozen_and_scores_in_chunks():
    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.arange(9, dtype=torch.float32))
            self.calls = []

        def forward(self, input_ids, attention_mask, position_ids, logits_to_keep, use_cache):
            assert not torch.is_grad_enabled() and not use_cache
            self.calls.append((len(input_ids), logits_to_keep))
            return SimpleNamespace(logits=self.logits.expand(len(input_ids), logits_to_keep, -1))

    teacher = Teacher()
    provider = LocalTeacherLogprobProvider(teacher, chunk_size=2)
    scores = provider(_batch())
    logps = teacher.logits.log_softmax(dim=0)
    assert torch.allclose(scores, torch.tensor([[logps[6], 0.0], [logps[7], logps[8]], [0.0, 0.0]]))
    assert teacher.calls == [(2, 3), (1, 3)]
    assert not teacher.training and not teacher.logits.requires_grad


def test_remote_teacher_posts_exact_token_ids_and_places_batched_scores(monkeypatch):
    choices = [
        {
            "index": 1,
            "prompt_token_ids": [4, 5, 7, 8],
            "logprobs": {"token_logprobs": [None, -4, -0.2, -0.3]},
        },
        {"index": 0, "prompt_token_ids": [3, 6], "logprobs": {"token_logprobs": [None, -0.1]}},
    ]

    def respond(query, timeout):
        assert query.full_url == "http://localhost:8001/v1/completions"
        assert query.get_method() == "POST" and timeout == 9
        assert json.loads(query.data) == {
            "model": "teacher",
            "prompt": [[3, 6], [4, 5, 7, 8]],
            "echo": True,
            "max_tokens": 0,
            "logprobs": 1,
            "return_token_ids": True,
            "add_special_tokens": False,
        }
        return io.BytesIO(json.dumps({"choices": choices}).encode())

    monkeypatch.setattr(opd_trainer.request, "urlopen", respond)
    provider = RemoteVLLMTeacherLogprobProvider("teacher", "http://localhost:8001/v1/", 2, 9)
    assert torch.allclose(provider(_batch()), torch.tensor([[-0.1, 0.0], [-0.2, -0.3], [0.0, 0.0]]))
    choices[1]["logprobs"]["token_logprobs"][1] = None
    with pytest.raises(ValueError, match="missing or non-finite"):
        provider(_batch())
    choices[1]["prompt_token_ids"] = [3, 7]
    with pytest.raises(ValueError, match="echoed token IDs"):
        provider(_batch())


def test_dynamic_trainer_replaces_sequence_advantages_with_token_scores():
    class Base:
        def __init__(self, reward_funcs):
            self.model = SimpleNamespace(training=True)
            self.use_vllm = True
            self.accelerator = SimpleNamespace(reduce=lambda value, **kw: value, num_processes=2)
            self._metrics = {"train": defaultdict(list)}
            self.current_gradient_accumulation_steps = 1
            self.args = SimpleNamespace(steps_per_generation=1)
            assert reward_funcs(["answer 1", "answer 2"]) == [0.0, 0.0]

        def _generate_and_score_completions(self, inputs):
            return _batch() | {
                "sampling_per_token_logps": torch.full((3, 2), -2.0),
                "advantages": torch.ones(3),
                "num_items_in_batch": 3,
            }

    trainer = create_reverse_kl_opd_trainer(Base)()
    trainer.teacher_logprob_provider = lambda batch: torch.full((3, 2), -0.5)
    trainer._student_logps = lambda model, batch: torch.full((3, 2), -2.0, requires_grad=True)
    scored = trainer._generate_and_score_completions([])
    assert scored["advantages"].tolist() == [[1.5, 0.0], [1.5, 1.5], [0.0, 0.0]]
    assert trainer._metrics["train"]["opd/reverse_kl"] == [-1.5]
    assert trainer._compute_loss(trainer.model, scored).item() == -3.0


def test_legacy_gold_rollouts_with_vllm_use_pg_or_report_error(monkeypatch):
    class LegacyGold:
        def _generate_on_policy_outputs_vllm(self):
            raise AssertionError("Should not roll out chat prompts through this method")

    resolved = (LegacyGold, object, "gold")
    monkeypatch.setattr(opd, "resolve_trl_distillation_backend", lambda: resolved)
    config = SimpleNamespace(
        opd=SimpleNamespace(backend="auto", teacher_vllm_base_url=None),
        vllm=SimpleNamespace(use_vllm=True),
    )
    assert opd._resolve_backend(config) is None
    config.opd.backend = "trl_distillation"
    with pytest.raises(RuntimeError, match="chat role delimiters"):
        opd._resolve_backend(config)
    config.vllm.use_vllm = False
    assert opd._resolve_backend(config) == resolved
