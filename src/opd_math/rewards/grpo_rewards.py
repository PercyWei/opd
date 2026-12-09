from opd_math.rewards.math_verifier import extract_final_answer, has_answer_format, verify_answer


def _completion_text(completion: str | list[dict[str, str]]) -> str:
    if isinstance(completion, str):
        return completion
    return "\n".join(message["content"] for message in completion if message["role"] == "assistant")


def math_accuracy_reward(completions, answer, **kwargs) -> list[float]:
    return [
        float(verify_answer(extract_final_answer(_completion_text(completion)), reference))
        for completion, reference in zip(completions, answer, strict=True)
    ]


def format_reward(completions, **kwargs) -> list[float]:
    return [float(has_answer_format(_completion_text(completion))) for completion in completions]
