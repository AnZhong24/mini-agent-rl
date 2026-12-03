"""Multi-turn tool-use rollout on vLLM.

Every trajectory is kept as *token ids* end to end:

    prompt_ids | model tokens | <output> tool tokens </output> | model tokens | ...
                 loss_mask=1    loss_mask=0                      loss_mask=1

Turn k+1 is submitted as prompt + everything generated so far. Because we only
ever append tokens (never re-render the chat template), turn k+1 shares an exact
token prefix with turn k, so vLLM's automatic prefix caching (APC) can skip
re-prefilling the history. Likewise the `group_size` samples of one prompt share
the prompt prefix. Turning APC off is our baseline (see scripts/bench_rollout.py).
"""
import os
import time
from dataclasses import dataclass, field

from agentrl.data import Problem, build_messages
from agentrl.sandbox import ToolExecutor

TOOL_OPEN, TOOL_CLOSE = "<python>", "</python>"


@dataclass
class Trajectory:
    problem_idx: int
    prompt_ids: list[int]
    response_ids: list[int] = field(default_factory=list)
    loss_mask: list[int] = field(default_factory=list)          # 1 = policy token, 0 = tool output
    rollout_logprobs: list[float] = field(default_factory=list)  # vLLM logprob of each response token
    num_tool_calls: int = 0
    num_tool_errors: int = 0
    finish_reason: str = ""
    done: bool = False
    reward: float = 0.0


def extract_code(turn_text: str) -> str | None:
    if TOOL_OPEN not in turn_text:
        return None
    return turn_text.rsplit(TOOL_OPEN, 1)[1].split(TOOL_CLOSE, 1)[0].strip("\n")


class AgentRolloutEngine:
    def __init__(
        self,
        model: str,
        gpu_memory_utilization: float = 0.85,
        enable_prefix_caching: bool = True,
        max_model_len: int = 4096,
        seed: int = 0,
        tool_parallel: bool = True,
        tool_timeout: float = 5.0,
        max_turns: int = 4,
        max_response_tokens: int = 1536,
    ):
        # In-process engine: lets the trainer hand GPU tensors to vLLM directly
        # (no pickling) when syncing weights.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM

        self.llm = LLM(
            model=model,
            dtype="bfloat16",
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=enable_prefix_caching,
            max_model_len=max_model_len,
            seed=seed,
            disable_log_stats=False,  # needed for prefix-cache hit counters
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.tools = ToolExecutor(parallel=tool_parallel, timeout=tool_timeout)
        self.max_turns = max_turns
        self.max_response_tokens = max_response_tokens
        self.max_model_len = max_model_len

    # ------------------------------------------------------------------ utils
    def encode_prompt(self, problem: Problem) -> list[int]:
        text = self.tokenizer.apply_chat_template(build_messages(problem, tools=True),
                                                  tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def encode_text(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def prefix_cache_counters(self) -> dict:
        """Cumulative (queries, hits) in tokens from vLLM's metrics; {} if unavailable."""
        out = {}
        try:
            for m in self.llm.get_metrics():
                if m.name in ("vllm:prefix_cache_queries", "vllm:prefix_cache_hits"):
                    out[m.name.split(":")[1]] = out.get(m.name.split(":")[1], 0) + m.value
        except Exception:
            pass
        return out

    def load_weights(self, named_tensors: list) -> None:
        """Push new policy weights into the running engine (HF parameter names)."""
        self.llm.apply_model(lambda model: model.load_weights(named_tensors))
        # Cached KV was computed with the *old* weights -> must be invalidated.
        self.llm.reset_prefix_cache()

    # ---------------------------------------------------------------- rollout
    def rollout(self, problems: list[Problem], group_size: int, temperature: float = 1.0,
                top_p: float = 1.0, seed: int | None = None) -> tuple[list[Trajectory], dict]:
        from vllm import SamplingParams

        trajs = []
        for p in problems:
            ids = self.encode_prompt(p)
            trajs.extend(Trajectory(p.idx, ids) for _ in range(group_size))

        st = {"gen_seconds": 0.0, "tool_seconds": 0.0, "prefill_tokens_submitted": 0,
              "turns": []}
        cache0 = self.prefix_cache_counters()
        t_start = time.perf_counter()

        for turn in range(self.max_turns + 1):
            active, inputs, params = [], [], []
            for i, t in enumerate(trajs):
                if t.done:
                    continue
                ctx = len(t.prompt_ids) + len(t.response_ids)
                budget = min(self.max_response_tokens - len(t.response_ids), self.max_model_len - ctx - 1)
                if budget <= 0:
                    t.done, t.finish_reason = True, "length"
                    continue
                active.append(t)
                inputs.append({"prompt_token_ids": t.prompt_ids + t.response_ids})
                st["prefill_tokens_submitted"] += ctx
                params.append(SamplingParams(
                    temperature=temperature, top_p=top_p, max_tokens=budget, logprobs=0,
                    stop=[TOOL_CLOSE] if turn < self.max_turns else None,
                    include_stop_str_in_output=True,
                    seed=None if seed is None else seed * 1_000_003 + i * 101 + turn,
                ))
            if not active:
                break

            t0 = time.perf_counter()
            outs = self.llm.generate(inputs, params, use_tqdm=False)
            gen_s = time.perf_counter() - t0
            st["gen_seconds"] += gen_s

            calls = []
            new_tokens = 0
            for t, o in zip(active, outs):
                c = o.outputs[0]
                ids = list(c.token_ids)
                new_tokens += len(ids)
                lps = [d[tok].logprob if d and tok in d else 0.0
                       for tok, d in zip(ids, c.logprobs or [None] * len(ids))]
                t.response_ids += ids
                t.loss_mask += [1] * len(ids)
                t.rollout_logprobs += lps
                if c.finish_reason == "stop" and c.stop_reason == TOOL_CLOSE:
                    calls.append((t, extract_code(c.text)))
                else:
                    t.done, t.finish_reason = True, c.finish_reason or "stop"

            t0 = time.perf_counter()
            results = self.tools.run_batch([code or "" for _, code in calls])
            tool_s = time.perf_counter() - t0
            st["tool_seconds"] += tool_s
            for (t, code), r in zip(calls, results):
                ok = code is not None and r.ok
                msg = r.output if code is not None else "Error: no code found between <python> and </python>"
                obs = self.encode_text(f"\n<output>\n{msg}\n</output>\n")
                t.response_ids += obs
                t.loss_mask += [0] * len(obs)
                t.rollout_logprobs += [0.0] * len(obs)
                t.num_tool_calls += 1
                t.num_tool_errors += 0 if ok else 1

            st["turns"].append({"turn": turn, "active": len(active), "new_tokens": new_tokens,
                                "gen_seconds": gen_s, "tool_calls": len(calls), "tool_seconds": tool_s})

        st["wall_seconds"] = time.perf_counter() - t_start
        cache1 = self.prefix_cache_counters()
        if cache1:
            st["prefix_cache_queries"] = cache1.get("prefix_cache_queries", 0) - cache0.get("prefix_cache_queries", 0)
            st["prefix_cache_hits"] = cache1.get("prefix_cache_hits", 0) - cache0.get("prefix_cache_hits", 0)
        return trajs, st
