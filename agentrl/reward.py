"""Rule-based reward for GSM8K-style math problems.

RL post-training on verifiable tasks needs no learned reward model:
we extract the model's final answer and compare it with the gold answer.
"""
import re

_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def normalize_number(text: str) -> str:
    """'1,000' / '$1000' / '1000.0' -> '1000'. Non-numeric text is returned stripped."""
    s = text.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return s
    return str(int(v)) if v.is_integer() else str(round(v, 6))


def extract_answer(response: str, strict: bool = True) -> str | None:
    """Return the normalized final answer, or None if not found.

    strict=True : only accept the last \\boxed{...}  (format is part of the task;
                  this is what we use as the RL reward)
    strict=False: fall back to the last number in the text (useful to see how
                  much the base model "knows" but fails to format)
    """
    boxed = _BOXED.findall(response)
    if boxed:
        nums = _NUMBER.findall(boxed[-1])
        return normalize_number(nums[0]) if nums else normalize_number(boxed[-1])
    if strict:
        return None
    nums = _NUMBER.findall(response)
    return normalize_number(nums[-1]) if nums else None


def compute_reward(response: str, gold: str, strict: bool = True) -> float:
    pred = extract_answer(response, strict=strict)
    return 1.0 if pred is not None and pred == gold else 0.0
