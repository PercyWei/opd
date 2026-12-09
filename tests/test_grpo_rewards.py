import pytest

from opd_math.rewards.grpo_rewards import format_reward, math_accuracy_reward


def test_accuracy_and_format_are_separate_rewards():
    completions = [
        [{"role": "assistant", "content": r"\boxed{0.5}"}],
        "Final answer: 2",
        r"\boxed{7}",
        r"<think>\boxed{3}</think>No answer",
    ]
    assert math_accuracy_reward(completions, [r"\frac{1}{2}", "2", "3", "3"]) == [
        1.0,
        1.0,
        0.0,
        0.0,
    ]
    assert format_reward(completions) == [1.0, 0.0, 1.0, 0.0]


def test_accuracy_reward_rejects_mismatched_batches():
    with pytest.raises(ValueError, match="zip"):
        math_accuracy_reward(["1", "2"], ["1"])
