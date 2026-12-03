"""Rollout = sampling responses from the current policy with an inference engine.

In GRPO each prompt is sampled `group_size` times; the group's rewards are
later compared with each other to compute advantages (lesson 3).
"""
import time
from dataclasses import dataclass

from agentrl.data import Problem, build_messages


@dataclass
class Sample:
    problem_idx: int
    prompt_ids: list[int]
    response_ids: list[int]
    text: str
    finish_reason: str  # "stop" (hit EOS) or "length" (truncated by max_tokens)
    reward: float = 0.0


class RolloutEngine:
    def __init__(
        self,
        model: str,
        gpu_memory_utilization: float = 0.85,
        enable_prefix_caching: bool = True,
        max_model_len: int = 4096,
        seed: int = 0,
    ):
        from vllm import LLM  # lazy import: only needed on GPU machines

        self.llm = LLM(
            model=model,
            dtype="bfloat16",
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=enable_prefix_caching,
            max_model_len=max_model_len,
            seed=seed,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def encode(self, messages: list[dict]) -> list[int]:
        # We tokenize ourselves (instead of passing text) because the trainer
        # will need the exact token ids the policy saw and produced.
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def generate(
        self,
        problems: list[Problem],
        group_size: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        seed: int | None = None,
    ) -> tuple[list[list[Sample]], float]:
        """Returns (groups, wall_seconds); groups[i] holds `group_size` samples of problems[i]."""
        from vllm import SamplingParams

        prompt_ids = [self.encode(build_messages(p)) for p in problems]
        params = SamplingParams(n=group_size, temperature=temperature, top_p=top_p,
                                max_tokens=max_tokens, seed=seed)

        t0 = time.perf_counter()
        outputs = self.llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], params)
        wall = time.perf_counter() - t0

        groups = []
        for p, ids, out in zip(problems, prompt_ids, outputs):
            groups.append([
                Sample(p.idx, ids, list(o.token_ids), o.text, o.finish_reason or "")
                for o in out.outputs
            ])
        return groups, wall
