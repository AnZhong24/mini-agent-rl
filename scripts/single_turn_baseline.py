"""Single-turn (no tool) baseline rollout on GSM8K — accuracy, GRPO learning signal, throughput.

Example:
    python scripts/single_turn_baseline.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --num-prompts 256 --group-size 8 --out outputs/single_turn
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agentrl.data import load_gsm8k  # noqa: E402
from agentrl.metrics import rollout_stats  # noqa: E402
from agentrl.reward import compute_reward  # noqa: E402
from agentrl.rollout import RolloutEngine  # noqa: E402


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def env_info() -> dict:
    info = {"python": platform.python_version(), "host": platform.node()}
    try:
        import torch
        import vllm
        info.update(torch=torch.__version__, vllm=vllm.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
    except Exception as e:  # pragma: no cover
        info["env_error"] = repr(e)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--split", default="test")
    ap.add_argument("--num-prompts", type=int, default=256)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/single_turn")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    problems = load_gsm8k(args.split, limit=args.num_prompts, seed=args.seed)
    gold = {p.idx: p.gold for p in problems}

    t_init = time.perf_counter()
    engine = RolloutEngine(args.model, gpu_memory_utilization=args.gpu_mem,
                           enable_prefix_caching=not args.no_prefix_caching, seed=args.seed)
    init_seconds = time.perf_counter() - t_init

    groups, wall = engine.generate(problems, args.group_size, temperature=args.temperature,
                                   max_tokens=args.max_tokens, seed=args.seed)

    lenient_correct = 0
    for g in groups:
        for s in g:
            s.reward = compute_reward(s.text, gold[s.problem_idx], strict=True)
            lenient_correct += compute_reward(s.text, gold[s.problem_idx], strict=False)

    stats = rollout_stats(groups, wall)
    stats["accuracy_lenient"] = lenient_correct / stats["num_samples"]
    stats["engine_init_seconds"] = init_seconds

    # Everything needed to reproduce / compare this run lives next to its results.
    record = {"config": vars(args), "git_commit": git_commit(), "env": env_info(), "stats": stats}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(record, f, indent=2)
    with open(os.path.join(args.out, "samples.jsonl"), "w") as f:
        for g in groups:
            for s in g:
                f.write(json.dumps({"problem_idx": s.problem_idx, "gold": gold[s.problem_idx],
                                    "reward": s.reward, "finish_reason": s.finish_reason,
                                    "resp_len": len(s.response_ids), "text": s.text},
                                   ensure_ascii=False) + "\n")

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
