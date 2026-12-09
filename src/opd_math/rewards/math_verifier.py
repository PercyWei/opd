import re
from functools import lru_cache

_BRACE = re.compile(r"(?P<box>\\(?:boxed|fbox)\s*\{)|\\.|[{}]", re.DOTALL)
_AFTER_BOX = re.compile(r"(?:[\s.$!]|\\[)\]])*")
_FINAL_ANSWER = re.compile(r"^(?:the\s+)?(?:final\s+)?answer\s*(?:is\s+|:\s*)(.+)$", re.IGNORECASE)
_MATH_DELIMITERS = ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$"))


def _last_box(text: str) -> tuple[str, int] | None:
    depth = 0
    boxes = []
    last = None
    for token in _BRACE.finditer(text):
        if token["box"]:
            boxes.append((depth, token.end()))
            depth += 1
        elif token[0] == "{":
            depth += 1
        elif token[0] == "}":
            depth -= 1
            if boxes and boxes[-1][0] == depth:
                _, start = boxes.pop()
                answer = text[start : token.start()].strip()
                if answer:
                    last = (answer, token.end())
    return last


def extract_boxed_answer(text: str) -> str | None:
    box = _last_box(text)
    return box[0] if box else None


def _final_text(completion: str) -> str:
    return completion.rsplit("</think>", 1)[-1].split("<think>", 1)[0].strip()


def has_answer_format(completion: str) -> bool:
    text = _final_text(completion)
    box = _last_box(text)
    return bool(box and _AFTER_BOX.fullmatch(text, box[1]))


def _unwrap_math(answer: str) -> str:
    answer = answer.strip()
    for opening, closing in _MATH_DELIMITERS:
        if (
            answer.startswith(opening)
            and answer.endswith(closing)
            and len(answer) > len(opening) + len(closing)
        ):
            return answer[len(opening) : -len(closing)].strip()
    return answer


def extract_final_answer(completion: str) -> str | None:
    text = _final_text(completion)
    if not text:
        return None
    boxed = _last_box(text)
    last_line = text.splitlines()[-1].strip()
    explicit = _FINAL_ANSWER.fullmatch(last_line)
    if explicit and (boxed is None or text.rfind(last_line) >= boxed[1]):
        return _unwrap_math(explicit[1].removesuffix("."))
    if boxed:
        return boxed[0]
    if text == last_line or _unwrap_math(last_line) != last_line:
        return _unwrap_math(last_line)
    return None


@lru_cache(maxsize=2048)
def _parse_answer(answer: str):
    from math_verify import LatexExtractionConfig, parse

    return parse(
        rf"\boxed{{{answer}}}",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
    )


def verify_answer(prediction: str | None, reference: str) -> bool:
    if not prediction:
        return False
    prediction = _unwrap_math(prediction)
    reference = extract_boxed_answer(reference) or _unwrap_math(reference)
    if prediction == reference:
        return True

    from math_verify import verify

    return verify(_parse_answer(reference), _parse_answer(prediction))
