"""Benchmark multi-turn rollout under different system settings.

Each configuration must run in its own process (fresh engine, fresh cache):
    python scripts/bench_rollout.py --tag apc_on
    python scripts/bench_rollout.py --tag apc_off --no-prefix-caching
    python scripts/bench_rollout.py --tag tools_seq --sequential-tools
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agentrl.agent_rollout import AgentRolloutEngine  # noqa: E402
from agentrl.data import load_gsm8k  # noqa: E402
from agentrl.evaluate import score  # noqa: E402
from agentrl.metrics import agent_rollout_stats  # noqa: E402
from agentrl.utils import env_info, git_commit, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--num-prompts", type=int, default=128)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-response-tokens", type=int, default=1536)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--async-rollout", action="store_true", help="per-trajectory async agent loop")
    ap.add_argument("--tool-backend", default="thread", choices=["thread", "process"])
    ap.add_argument("--sequential-tools", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results/bench")
    ap.add_argument("--dump", type=int, default=0, help="write N decoded trajectories for inspection")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    problems = load_gsm8k("train", limit=args.num_prompts, seed=args.seed)
    gold = {p.idx: p.gold for p in problems}
    engine = AgentRolloutEngine(args.model, gpu_memory_utilization=args.gpu_mem,
                                enable_prefix_caching=not args.no_prefix_caching, async_rollout=args.async_rollout, tool_backend=args.tool_backend,
                                tool_parallel=not args.sequential_tools, seed=args.seed,
                                max_turns=args.max_turns, max_response_tokens=args.max_response_tokens)

    # warm-up (CUDA graphs, allocator) is excluded from measurements
    engine.rollout(problems[:8], group_size=2, seed=12345)
    engine.llm.reset_prefix_cache()

    runs = []
    for r in range(args.repeats):
        engine.llm.reset_prefix_cache()  # every repeat starts from a cold cache
        t0 = time.perf_counter()
        trajs, st = engine.rollout(problems, args.group_size, temperature=1.0, seed=args.seed + r)
        score(engine, trajs, gold)
        s = agent_rollout_stats(trajs, args.group_size, st)
        s["end_to_end_seconds"] = time.perf_counter() - t0
        s["turns"] = st["turns"]
        runs.append(s)
        if args.dump and r == 0:
            with open(os.path.join(args.out, f"{args.tag}_samples.txt"), "w") as f:
                for t in trajs[:args.dump]:
                    f.write(f"===== problem {t.problem_idx} gold={gold[t.problem_idx]} reward={t.reward} "
                            f"tools={t.num_tool_calls} errors={t.num_tool_errors} finish={t.finish_reason}\n")
                    f.write(engine.decode(t.response_ids) + "\n")
        print(f"[{args.tag}] repeat {r}: wall={s['rollout_wall_seconds']:.1f}s "
              f"gen={s['rollout_gen_seconds']:.1f}s tool={s['rollout_tool_seconds']:.1f}s "
              f"acc={s['accuracy']:.3f} hit={s.get('prefix_cache_hit_rate', float('nan')):.3f}", flush=True)

    write_json(os.path.join(args.out, f"{args.tag}.json"),
               {"tag": args.tag, "config": vars(args), "git_commit": git_commit(),
                "env": env_info(), "runs": runs})


if __name__ == "__main__":
    main()
