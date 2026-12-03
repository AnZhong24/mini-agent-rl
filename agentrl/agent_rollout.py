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
# If the policy starts writing a tool result itself, it is hallucinating one:
# stop the trajectory there (it then has no \\boxed answer -> reward 0).
OBS_OPEN = "<output>"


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
        async_rollout: bool = False,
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
        self.async_rollout = async_rollout

    # ------------------------------------------------------------------ utils
    def encode_prompt(self, problem: Problem) -> list[int]:
        text = self.tokenizer.apply_chat_template(build_messages(problem, tools=True),
                                                  tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def encode_text(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def load_weights(self, named_tensors: list) -> None:
        """Push new policy weights into the running engine (HF parameter names)."""
        self.llm.apply_model(lambda model: model.load_weights(named_tensors))
        # Cached KV was computed with the *old* weights -> must be invalidated.
        self.llm.reset_prefix_cache()

    # ------------------------------------------------------- shared helpers
    def _new_trajs(self, problems, group_size):
        trajs = []
        for p in problems:
            ids = self.encode_prompt(p)
            trajs.extend(Trajectory(p.idx, ids) for _ in range(group_size))
        return trajs

    def _params(self, i, t, turn, temperature, top_p, seed, st, final_only=False):
        """Build sampling params for trajectory i's next turn; None if out of budget."""
        from vllm import SamplingParams
        ctx = len(t.prompt_ids) + len(t.response_ids)
        budget = min(self.max_response_tokens - len(t.response_ids), self.max_model_len - ctx - 1)
        if budget <= 0:
            t.done, t.finish_reason = True, "length"
            return None
        st["prefill_tokens_submitted"] += ctx
        kw = {}
        if final_only:
            from vllm.sampling_params import RequestOutputKind
            kw["output_kind"] = RequestOutputKind.FINAL_ONLY
        return SamplingParams(
            temperature=temperature, top_p=top_p, max_tokens=budget, logprobs=0,
            stop=[TOOL_CLOSE, OBS_OPEN] if turn < self.max_turns else [OBS_OPEN],
            include_stop_str_in_output=True,
            seed=None if seed is None else seed * 1_000_003 + i * 101 + turn, **kw)

    def _absorb_generation(self, t, o, st):
        """Append one finished generation to t. Returns the code to run, or None if t is done.
        (A tool call with no code returns "" and gets an error observation.)"""
        st["prefill_tokens_cached"] += o.num_cached_tokens or 0  # prompt tokens served from cache
        c = o.outputs[0]
        ids = list(c.token_ids)
        t.response_ids += ids
        t.loss_mask += [1] * len(ids)
        t.rollout_logprobs += [d[tok].logprob if d and tok in d else 0.0
                               for tok, d in zip(ids, c.logprobs or [None] * len(ids))]
        if c.finish_reason == "stop" and c.stop_reason == TOOL_CLOSE:
            return extract_code(c.text) or ""
        t.done = True
        t.finish_reason = "fake_output" if (c.finish_reason == "stop" and c.stop_reason == OBS_OPEN) \
            else (c.finish_reason or "stop")
        return None

    def _absorb_tool(self, t, code, r):
        ok = bool(code) and r.ok
        msg = r.output if code else "Error: no code found between <python> and </python>"
        obs = self.encode_text(f"\n<output>\n{msg}\n</output>\n")
        t.response_ids += obs
        t.loss_mask += [0] * len(obs)
        t.rollout_logprobs += [0.0] * len(obs)
        t.num_tool_calls += 1
        t.num_tool_errors += 0 if ok else 1

    # ---------------------------------------------------------------- rollout
    def rollout(self, problems: list[Problem], group_size: int, temperature: float = 1.0,
                top_p: float = 1.0, seed: int | None = None) -> tuple[list[Trajectory], dict]:
        if self.async_rollout:
            return self._rollout_async(problems, group_size, temperature, top_p, seed)
        return self._rollout_sync(problems, group_size, temperature, top_p, seed)

    def _rollout_sync(self, problems, group_size, temperature, top_p, seed):
        """Turn-synchronous: generate turn k for everyone -> run all tools -> turn k+1.
        Every turn waits for its slowest generation AND its slowest tool call."""
        trajs = self._new_trajs(problems, group_size)
        st = {"gen_seconds": 0.0, "tool_seconds": 0.0, "prefill_tokens_submitted": 0,
              "prefill_tokens_cached": 0, "turns": []}
        t_start = time.perf_counter()

        for turn in range(self.max_turns + 1):
            active, inputs, params = [], [], []
            for i, t in enumerate(trajs):
                if t.done:
                    continue
                sp = self._params(i, t, turn, temperature, top_p, seed, st)
                if sp is None:
                    continue
                active.append(t)
                inputs.append({"prompt_token_ids": t.prompt_ids + t.response_ids})
                params.append(sp)
            if not active:
                break

            t0 = time.perf_counter()
            outs = self.llm.generate(inputs, params, use_tqdm=False)
            gen_s = time.perf_counter() - t0
            st["gen_seconds"] += gen_s

            calls = []
            for t, o in zip(active, outs):
                code = self._absorb_generation(t, o, st)
                if code is not None:
                    calls.append((t, code))

            t0 = time.perf_counter()
            results = self.tools.run_batch([code for _, code in calls])
            tool_s = time.perf_counter() - t0
            st["tool_seconds"] += tool_s
            for (t, code), r in zip(calls, results):
                self._absorb_tool(t, code, r)
            st["turns"].append({"turn": turn, "active": len(active), "gen_seconds": gen_s,
                                "tool_calls": len(calls), "tool_seconds": tool_s})

        st["wall_seconds"] = time.perf_counter() - t_start
        return trajs, st

    def _rollout_async(self, problems, group_size, temperature, top_p, seed):
        """Per-trajectory asynchronous agent loop on vLLM's step() API.

        No turn barrier: as soon as one trajectory's generation stops at </python>
        its code goes to the tool thread pool; as soon as that tool returns, the
        trajectory's next turn is added to the *running* engine batch. Generation
        of other trajectories continues meanwhile (continuous batching), so tool
        latency and slow generations no longer block everyone.

        gen_seconds  = time spent inside engine.step()
        tool_seconds = time the GPU sat idle waiting only on tools (exposed tool latency)
        """
        from concurrent.futures import FIRST_COMPLETED, wait

        from agentrl.sandbox import run_python

        eng = self.llm.llm_engine
        pool = self.tools.pool
        assert pool is not None, "async rollout needs the parallel tool executor"
        trajs = self._new_trajs(problems, group_size)
        st = {"gen_seconds": 0.0, "tool_seconds": 0.0, "prefill_tokens_submitted": 0,
              "prefill_tokens_cached": 0, "turns": [], "tool_calls_total": 0}
        turn_of = [0] * len(trajs)
        owner: dict[str, int] = {}
        pending = {}  # future -> (traj index, code)
        self._req_counter = getattr(self, "_req_counter", 0)
        t_start = time.perf_counter()

        def submit(i):
            t = trajs[i]
            sp = self._params(i, t, turn_of[i], temperature, top_p, seed, st, final_only=True)
            if sp is None:
                return
            self._req_counter += 1
            rid = f"agent-{self._req_counter}"
            owner[rid] = i
            ret = eng.add_request(rid, {"prompt_token_ids": t.prompt_ids + t.response_ids}, sp)
            if isinstance(ret, str):
                owner[ret] = i

        for i in range(len(trajs)):
            submit(i)

        while eng.has_unfinished_requests() or pending:
            if eng.has_unfinished_requests():
                t0 = time.perf_counter()
                outs = eng.step()
                st["gen_seconds"] += time.perf_counter() - t0
                for o in outs:
                    if not o.finished:
                        continue
                    i = owner.pop(o.request_id)
                    code = self._absorb_generation(trajs[i], o, st)
                    if code is not None:
                        timeout = self.tools.timeout
                        pending[pool.submit(run_python, code, timeout) if code else
                                pool.submit(lambda: None)] = (i, code)
                        st["tool_calls_total"] += 1
            else:
                t0 = time.perf_counter()
                wait(list(pending), return_when=FIRST_COMPLETED)
                st["tool_seconds"] += time.perf_counter() - t0
            for fut in [f for f in pending if f.done()]:
                i, code = pending.pop(fut)
                self._absorb_tool(trajs[i], code, fut.result())
                turn_of[i] += 1
                submit(i)

        st["wall_seconds"] = time.perf_counter() - t_start
        st["num_turns"] = max(turn_of) + 1 if turn_of else 0
        return trajs, st
