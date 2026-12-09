"""Matched prompt conditions and reference budgets for the offline experiment."""

# Prompt scaffold adapted from THU-BPM/RLCSD src/opsd_format.py and src/prompts.py.
# https://github.com/THU-BPM/RLCSD/tree/a6f8afa7aa7fad82eca12984a3071840a6af4d50/src
# MIT License
# Copyright (c) 2026 BPM Team of Tsinghua University
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import re
from dataclasses import dataclass

from opd_math.data.prompts import build_prompt as build_base_messages

BOXED_ANSWER_INSTRUCTION = r"Please reason step by step, and put your final answer within \boxed{}."
_THINKING_BOXED_ANSWER_INSTRUCTION = (
    "Please first think step by step inside <think>...</think> tags, "
    r"and then put your final answer within \boxed{}."
)
_LEGACY_DAPO_INSTRUCTION = (
    "Solve the following math problem step by step. "
    "The last line of your response should be of the form Answer: $Answer "
    "(without quotes) where $Answer is the answer to the problem.\n\n"
    'Remember to put your answer on its own line after "Answer:".\n\n'
)
TEACHER_TRANSITION_PROMPT = (
    "\n\nAfter reading the reference solution above, make sure you understand "
    "the reasoning behind each step.\n"
)
TEACHER_WRAPPER_VARIANTS = {
    "neutral": {
        "framing": "Here is a reference solution to this problem:",
        "transition": TEACHER_TRANSITION_PROMPT,
    },
    "verbose": {
        "framing": (
            "Below is a fully worked-out solution by a senior mathematician "
            "known for exceptionally detailed, rigorous, and pedagogically "
            "thorough explanations that justify every algebraic step and "
            "discuss the underlying intuition:"
        ),
        "transition": (
            "\n\nNow, in the same elaborate, careful, fully-justified style "
            "-- explaining your intuition at each step, motivating every "
            "move, and double-checking each algebraic manipulation -- write "
            "your own solution.\n"
        ),
    },
    "terse": {
        "framing": (
            "A reference solution is shown below. Solutions in this "
            "collection are written in an extremely terse style: minimal "
            "prose, no restating the problem, no intuition, no verification "
            "-- just the essential computation in as few steps as possible:"
        ),
        "transition": (
            "\n\nWrite your own solution in the same terse, compact style. "
            "Be as brief as possible while still arriving at the correct "
            "result.\n"
        ),
    },
}
_TEACHER_TEMPLATE = (
    "Problem: {problem}\n\n"
    "{framing}\n"
    "=== Reference Solution Begin ===\n"
    "{privileged_text}\n"
    "=== Reference Solution End ==="
    "{transition}\n"
    "{instruction}"
    "{effort}"
)
_SOLUTION_ANSWER = "{solution}\n\nCorrect final answer: {answer}"
_ANSWER_ONLY = "Correct final answer: {answer}"


def _legacy_teacher_template(privileged_text):
    return _TEACHER_TEMPLATE.format(
        problem="{problem}",
        privileged_text=privileged_text,
        effort="",
        instruction=BOXED_ANSWER_INSTRUCTION.replace("{}", "{{}}"),
        **TEACHER_WRAPPER_VARIANTS["neutral"],
    )


TEACHER_PROMPT_TEMPLATE_SOLUTION_ANSWER = _legacy_teacher_template(_SOLUTION_ANSWER)
TEACHER_PROMPT_TEMPLATE_ANSWER_ONLY = _legacy_teacher_template(_ANSWER_ONLY)

_PI_CONTROL = re.compile(r"<\|im_start\|>|<\|im_end\|>|</?think>", re.IGNORECASE)


def clean_pi(text):
    return _PI_CONTROL.sub("", text).strip()


def _strip_rlcsd_prompt(problem):
    problem = str(problem or "").strip()
    if problem.startswith(_LEGACY_DAPO_INSTRUCTION):
        return problem.removeprefix(_LEGACY_DAPO_INSTRUCTION).strip()
    for instruction in (BOXED_ANSWER_INSTRUCTION, _THINKING_BOXED_ANSWER_INSTRUCTION):
        suffix = f"\n\n{instruction}"
        if problem.endswith(suffix):
            return problem.removesuffix(suffix).removeprefix("Problem: ").strip()
    return problem


def _teacher_message(problem, answer, solution, mode, framing, transition, effort):
    if not answer:
        raise ValueError("PI requires a nonempty final answer")
    format_reference = _SOLUTION_ANSWER if mode == "solution_answer" else _ANSWER_ONLY
    reference = format_reference.format(solution=solution, answer=answer)
    text = _TEACHER_TEMPLATE.format(
        problem=problem.strip(),
        framing=framing,
        privileged_text=reference,
        transition=transition,
        effort=f"\n\n{effort}" if effort else "",
        instruction=BOXED_ANSWER_INSTRUCTION,
    )
    return reference, [{"role": "user", "content": text}]


def build_teacher_messages(
    problem,
    answer,
    solution,
    mode="solution_answer",
    transition_prompt=None,
    framing_prompt=None,
    wrapper_variant="neutral",
    thinking=False,
):
    """Return the RLCSD privileged text, single user message and resolved mode."""
    del thinking  # RLCSD leaves thinking control to the chat template.
    mode = str(mode or "solution_answer").strip().lower().replace("-", "_")
    if mode in {"solution+answer", "solution_and_answer"}:
        mode = "solution_answer"
    if mode == "answer":
        mode = "answer_only"
    if mode not in {"solution_answer", "answer_only"}:
        raise ValueError(f"unknown PI mode: {mode}")
    wrapper_variant = str(wrapper_variant or "neutral").strip().lower()
    if wrapper_variant not in TEACHER_WRAPPER_VARIANTS:
        raise ValueError(f"unknown PI wrapper: {wrapper_variant}")
    wrapper = TEACHER_WRAPPER_VARIANTS[wrapper_variant]
    solution = clean_pi(solution or "")
    if mode == "solution_answer" and not solution:
        raise ValueError("solution_answer PI requires a nonempty reference solution")
    reference, messages = _teacher_message(
        _strip_rlcsd_prompt(problem),
        clean_pi(str(answer)),
        solution,
        mode,
        wrapper["framing"] if framing_prompt is None else framing_prompt,
        wrapper["transition"] if transition_prompt is None else transition_prompt,
        "",
    )
    return reference, messages, mode


LOW_EFFORT = (
    "Use a modest level of deliberation. Follow one plausible approach and make routine checks."
)
HIGH_EFFORT = (
    "Use a deeper level of deliberation. Consider alternative approaches and make thorough checks."
)
MEDIUM_EFFORT = (
    "Use an intermediate level of deliberation. Compare approaches as needed and check key steps."
)


@dataclass(frozen=True)
class Condition:
    effort: str = ""
    reference: str | None = None


CONDITIONS = {
    "base": Condition(),
    "base+PI": Condition(reference="correct"),
    "LT": Condition(effort=LOW_EFFORT),
    "HT": Condition(effort=HIGH_EFFORT),
    "LT+PI": Condition(LOW_EFFORT, "correct"),
    "HT+PI": Condition(HIGH_EFFORT, "correct"),
    "wrong_PI": Condition(reference="wrong"),
    "len_matched_irrelevant_PI": Condition(reference="irrelevant"),
    "alt_template": Condition(reference="correct"),
    "answer_only": Condition(reference="correct"),
    "MT": Condition(effort=MEDIUM_EFFORT),
}
DEFAULT_CONDITIONS = tuple(CONDITIONS)[:8]
_MATCHED_PI_CONDITIONS = ("base+PI", "LT+PI", "HT+PI")


def encode_prompt(tokenizer, messages, enable_thinking=None):
    """Tokenize a chat prompt and isolate its exact assistant start tokens."""
    kwargs = {"tokenize": True, "return_dict": False, "truncation": False}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    plain = list(tokenizer.apply_chat_template(messages, add_generation_prompt=False, **kwargs))
    generated = list(tokenizer.apply_chat_template(messages, add_generation_prompt=True, **kwargs))
    if not plain or generated[: len(plain)] != plain or len(generated) == len(plain):
        raise ValueError("chat template must append an identifiable assistant start token suffix")
    return generated, generated[len(plain) :]


def validate_assistant_suffix(prompt_ids, actual, expected):
    if not expected or actual != list(expected) or prompt_ids[-len(expected) :] != list(expected):
        raise ValueError("assistant start token suffix differs from the sampled suffix")


@dataclass(frozen=True)
class PreparedPrompt:
    token_ids: list[int]
    reference_tokens: int = 0
    original_reference_tokens: int = 0


def prepare_prompt(
    tokenizer,
    rollout,
    condition,
    max_model_len,
    pi_max_tokens,
    wrapper="neutral",
    enable_thinking=None,
    solution="",
    answer="",
):
    """Build a full prompt, cropping only a Unicode prefix of its PI solution."""
    spec = CONDITIONS[condition]
    problem = rollout["problem"]
    prompt_budget = max_model_len - len(rollout["completion_token_ids"])

    def encode(messages):
        ids, suffix = encode_prompt(tokenizer, messages, enable_thinking)
        validate_assistant_suffix(ids, suffix, rollout["assistant_suffix_token_ids"])
        return ids

    if spec.reference is None:
        messages = build_base_messages(problem)
        if spec.effort:
            messages[0]["content"] += f"\n\n{spec.effort}"
        ids = encode(messages)
        if condition == "base" and ids != rollout["prompt_token_ids"]:
            raise ValueError("base prompt token IDs differ from the sampled prompt")
        return PreparedPrompt(ids) if len(ids) <= prompt_budget else None

    if condition == "alt_template":
        wrapper = "terse" if wrapper == "verbose" else "verbose"
    variant = TEACHER_WRAPPER_VARIANTS[wrapper]
    mode = "answer_only" if condition == "answer_only" else "solution_answer"
    solution = clean_pi(solution) if mode == "solution_answer" else ""
    answer = clean_pi(answer)
    original_width = len(tokenizer.encode(solution, add_special_tokens=False)) if solution else 0

    def render(name, prefix, width):
        _, messages = _teacher_message(
            problem,
            answer,
            prefix,
            mode,
            variant["framing"],
            variant["transition"],
            CONDITIONS[name].effort,
        )
        ids = encode(messages)
        return PreparedPrompt(ids, width, original_width) if len(ids) <= prompt_budget else None

    def fit(prefix, eligible):
        width = len(tokenizer.encode(prefix, add_special_tokens=False)) if prefix else 0
        if width > pi_max_tokens:
            return None
        results = {name: render(name, prefix, width) for name in eligible}
        return (
            results[condition] if all(prompt is not None for prompt in results.values()) else None
        )

    # Keep the evidence identical across effort contrasts whenever their wrappers fit.
    names = _MATCHED_PI_CONDITIONS if condition in _MATCHED_PI_CONDITIONS else (condition,)
    eligible = {name: prompt for name in names if (prompt := render(name, "", 0)) is not None}
    best = eligible.get(condition)
    if best is None or not solution:
        return best
    full = fit(solution, eligible)
    if full is not None:
        return full
    low, high = 1, len(solution) - 1
    while low <= high:
        mid = (low + high) // 2
        candidate = fit(solution[:mid].rstrip(), eligible)
        if candidate is None:
            high = mid - 1
        else:
            low = mid + 1
            if len(eligible) > 1 or len(candidate.token_ids) >= len(best.token_ids):
                best = candidate
    return best
