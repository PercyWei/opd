import pytest

from opd_math.rewards.math_verifier import (
    extract_boxed_answer,
    extract_final_answer,
    has_answer_format,
    verify_answer,
)


def test_boxed_answer_balances_nested_and_escaped_braces():
    text = r"First \boxed{x}. Then \boxed{\left\{\frac{1}{2}, 3\right\}}."
    assert extract_boxed_answer(text) == r"\left\{\frac{1}{2}, 3\right\}"
    assert extract_boxed_answer(r"No answer: \boxed{\frac{1}{2}") is None
    assert extract_boxed_answer(r"Empty answer: \boxed{}") is None


def test_final_answer_excludes_thinking_and_requires_box_at_end_for_format():
    assert extract_final_answer(r"<think>\boxed{1}</think>Plain answer: \boxed{2}") == "2"
    assert extract_final_answer(r"<think>\boxed{1}") is None
    assert extract_final_answer("Reasoning\nFinal answer is 2.") == "2"
    assert extract_final_answer("\\boxed{1}\nFinal answer is 2.") == "2"
    assert extract_final_answer("Reasoning\nStill working out the answer") is None
    assert has_answer_format(r"Therefore $\boxed{2}$.")
    assert has_answer_format(r"Therefore \[\boxed{2}\]")
    assert not has_answer_format(r"Therefore $\boxed{2}$. Wait, actually 3.")
    assert not has_answer_format("Final answer: 2")


@pytest.mark.parametrize(
    ("prediction", "reference", "correct"),
    [
        ("0.5", r"\frac{1}{2}", True),
        ("2x+2", "2(x+1)", True),
        (r"\sqrt{8}", r"2\sqrt{2}", True),
        (r"\{3,2\}", r"\{2,3\}", True),
        ("(3,2)", "(2,3)", False),
        ("2y+2", "2(x+1)", False),
        ("3/5", "1/2", False),
        ("Evelyn", "Evelyn", True),
        (None, "2", False),
    ],
)
def test_verify_answer(prediction, reference, correct):
    assert verify_answer(prediction, reference) is correct
