PROMPT_INSTRUCTION = r"Solve the following math problem. Explain your reasoning and put your final answer in \boxed{}."


def build_prompt(problem: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": f"{PROMPT_INSTRUCTION}\n\n{problem.strip()}"}]
