"""冻结教师的单轮用户消息。学生前缀始终按原始 token ID 拼接。"""

from exploration.effort_pi_diagnostic.conditions import (
    BOXED_ANSWER_INSTRUCTION,
    clean_pi,
    encode_prompt,
    validate_assistant_suffix,
)
from opd_math.data.prompts import build_prompt

CONDITIONS = ("B", "F", "N", "R")

# OP²SD, arXiv:2608.09228, Shared Fixed Problem / Concise Correct Solution.
FIXED_EXEMPLAR = {
    "problem": (
        r"Let $a, b, c$ be positive integers such that $\frac{a}{77}+\frac{b}{91}"
        r"+\frac{c}{143}=1$. What is the smallest possible value of $a+b+c$?"
    ),
    "solution": (
        r"Multiplying the equation by $1001=7\cdot 11\cdot 13$ gives $13a+11b+7c=1001$. "
        r"Let $S=a+b+c$. Then $13(S-77)=2b+6c=2(b+3c)$. Because $13$ is coprime to $2$, "
        r"the positive integer $b+3c$ must be divisible by $13$, so $b+3c\ge 13$. "
        r"Hence $S-77=2(b+3c)/13\ge 2$, and therefore $S\ge 79$. Equality is attained by "
        r"$b=10$, $c=1$, and $a=68$: indeed, $13\cdot68+11\cdot10+7\cdot1=1001$. "
        r"Thus the smallest possible value is $\boxed{79}$."
    ),
    "answer": "79",
}

# 两种论文包装分别按 OP²SD 图 2 与 E²-OPSD 的 EGT teacher prompt 改写。
_TEMPLATES = {
    "neutral": (
        "Target problem: {target}\n\n"
        "Here is a worked example from another mathematics problem.\n"
        "<example>\nProblem: {problem}\nSolution: {solution}\n</example>\n\n"
        "Now solve the target problem."
    ),
    "op2sd_native": (
        "Target problem: {target}\n\n"
        "The worked example below concerns an unrelated mathematics problem. "
        "It provides neither a solution nor a hint for the target problem.\n\n"
        "Unrelated worked-example problem:\n{problem}\n"
        "Unrelated worked-example solution:\n{solution}\n\n"
        "Now solve the target problem independently."
    ),
    "e2opsd_native": (
        "Problem: {target}\n\n"
        "Study this DIFFERENT but related problem. Its final answer is NOT the answer "
        "to your problem. Look for strategies and techniques that transfer.\n"
        "=== Reference Solution Begin ===\n"
        "Related problem: {problem}\nSolution to the related problem:\n{solution}\n"
        "=== Reference Solution End ===\n\n"
        "Understand each step, then apply any useful reasoning to the original problem."
    ),
}


def build_messages(problem, condition, exemplars, style="neutral"):
    if condition == "B":
        return build_prompt(problem)
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    example = FIXED_EXEMPLAR if condition == "F" else exemplars[condition]
    content = _TEMPLATES[style].format(
        target=problem.strip(),
        problem=clean_pi(example["problem"]),
        solution=clean_pi(example["solution"]),
    )
    return [{"role": "user", "content": f"{content}\n\n{BOXED_ANSWER_INSTRUCTION}"}]


def encode_prompts(tokenizer, rollout, exemplars, config):
    prompts = {}
    for condition in CONDITIONS:
        messages = build_messages(rollout["problem"], condition, exemplars, config.wrapper.style)
        ids, suffix = encode_prompt(
            tokenizer, messages, enable_thinking=config.model.enable_thinking
        )
        if condition == "B":
            base_suffix = suffix
            if config.intervene.require_prompt_suffix_match:
                validate_assistant_suffix(ids, suffix, rollout["assistant_suffix_token_ids"])
            if ids != rollout["prompt_token_ids"]:
                raise ValueError("B prompt token IDs differ from the sampled prompt")
        else:
            validate_assistant_suffix(ids, suffix, base_suffix)
        prompts[condition] = ids
    return prompts


def load_tokenizer(config):
    from transformers import AutoTokenizer

    model = config.model
    return AutoTokenizer.from_pretrained(
        model.tokenizer_name_or_path or model.model_name_or_path,
        trust_remote_code=model.trust_remote_code,
    )
