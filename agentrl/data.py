"""GSM8K loading and prompt construction."""
from dataclasses import dataclass

from agentrl.reward import normalize_number

SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step, "
    "then give the final answer as \\boxed{ANSWER}."
)


@dataclass
class Problem:
    idx: int
    question: str
    gold: str  # normalized gold answer


def parse_gsm8k_gold(answer_field: str) -> str:
    """GSM8K answers end with '#### <number>'."""
    return normalize_number(answer_field.split("####")[-1])


def load_gsm8k(split: str = "test", limit: int | None = None, seed: int = 0) -> list[Problem]:
    from datasets import load_dataset  # lazy: keeps unit tests dependency-free

    ds = load_dataset("openai/gsm8k", "main", split=split)
    if limit is not None:
        ds = ds.shuffle(seed=seed).select(range(min(limit, len(ds))))
    return [Problem(i, ex["question"], parse_gsm8k_gold(ex["answer"])) for i, ex in enumerate(ds)]


TOOL_SYSTEM_PROMPT = (
    "You are a helpful math assistant with a Python tool. To run code, write it between "
    "<python> and </python>; its printed output will be returned between <output> and </output>. "
    "Use print() to see values. You may call the tool several times. "
    "Reason step by step and finish with the final answer as \\boxed{ANSWER}.\n\n"
    "Example:\nLet me compute the total cost.\n<python>\nprint(3 * 12 + 5)\n</python>\n"
    "<output>\n41\n</output>\nSo the total is \\boxed{41}."
)


def build_messages(problem: Problem, tools: bool = False) -> list[dict]:
    return [
        {"role": "system", "content": TOOL_SYSTEM_PROMPT if tools else SYSTEM_PROMPT},
        {"role": "user", "content": problem.question},
    ]
