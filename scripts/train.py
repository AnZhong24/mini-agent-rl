"""GRPO training of a tool-using math agent.

Placement (2 GPUs, one process):
    cuda:0  vLLM rollout engine (bf16)
    cuda:1  trainer (fp32 master weights, AdamW)
Each step: rollout -> reward -> old logprob -> update -> sync weights to vLLM.

    python scripts/train.py --run-name grpo_1p5b --steps 100
    python scripts/train.py --run-name grpo_1p5b --steps 100 --resume   # continue after a crash
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from agentrl.agent_rollout import AgentRolloutEngine  # noqa: E402
from agentrl.data import load_gsm8k  # noqa: E402
from agentrl.evaluate import evaluate, score  # noqa: E402
from agentrl.grpo import GRPOTrainer  # noqa: E402
from agentrl.metrics import agent_rollout_stats  # noqa: E402
from agentrl.utils import (PhaseTimer, PromptSampler, append_jsonl, env_info, git_commit,  # noqa: E402
                           AsyncCheckpointer, load_checkpoint, write_json)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-response-tokens", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--num-minibatches", type=int, default=2)
    ap.add_argument("--kl-coef", type=float, default=0.0)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--async-rollout", action="store_true", help="per-trajectory async agent loop")
    ap.add_argument("--tool-backend", default="thread", choices=["thread", "process"])
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.85)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-size", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save-final", action="store_true", help="save bf16 HF model for delivery")
    return ap.parse_args()


def main():
    args = parse_args()
    run_dir = os.path.join(args.out_root, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    metrics_path, eval_path = os.path.join(run_dir, "metrics.jsonl"), os.path.join(run_dir, "eval.jsonl")
    ckpt_path = os.path.join(run_dir, "latest.pt")
    torch.manual_seed(args.seed)

    train_set = load_gsm8k("train", seed=args.seed)
    eval_set = load_gsm8k("test", limit=args.eval_size, seed=args.seed)
    gold = {p.idx: p.gold for p in train_set}
    sampler = PromptSampler(len(train_set), args.prompts_per_step, args.seed)

    engine = AgentRolloutEngine(args.model, gpu_memory_utilization=args.vllm_gpu_mem,
                                enable_prefix_caching=not args.no_prefix_caching, async_rollout=args.async_rollout, tool_backend=args.tool_backend, seed=args.seed,
                                max_turns=args.max_turns, max_response_tokens=args.max_response_tokens)
    trainer = GRPOTrainer(args.model, device="cuda:1", lr=args.lr, micro_batch_size=args.micro_batch_size,
                          num_minibatches=args.num_minibatches, kl_coef=args.kl_coef)

    start = 0
    if args.resume and os.path.exists(ckpt_path):
        ck = load_checkpoint(ckpt_path)
        trainer.load_state(ck["trainer"])
        engine.load_weights(trainer.export_weights())
        start = ck["step"]
        print(f"resumed from step {start}", flush=True)
    else:
        for p in (metrics_path, eval_path):
            if os.path.exists(p):
                os.remove(p)
        # Version linkage: code commit + full config + environment, next to the results.
        write_json(os.path.join(run_dir, "run_meta.json"),
                   {"config": vars(args), "git_commit": git_commit(), "env": env_info(),
                    "started": time.strftime("%Y-%m-%d %H:%M:%S")})
        append_jsonl(eval_path, {"step": 0, **evaluate(engine, eval_set)})

    timer = PhaseTimer()
    ckpt = AsyncCheckpointer()
    for step in range(start, args.steps):
        t_step = time.perf_counter()
        for d in (0, 1):
            torch.cuda.reset_peak_memory_stats(d)
        problems = [train_set[i] for i in sampler.batch(step)]

        with timer("rollout"):
            trajs, st = engine.rollout(problems, args.group_size, temperature=args.temperature,
                                       seed=args.seed * 100_000 + step)
        with timer("reward"):
            score(engine, trajs, gold)
        rstats = agent_rollout_stats(trajs, args.group_size, st)

        tstats = trainer.step(trajs, args.group_size, timer)

        with timer("weight_sync"):
            engine.load_weights(trainer.export_weights())
            torch.cuda.empty_cache()

        phases = timer.reset()
        rec = {"step": step + 1, "step_seconds": time.perf_counter() - t_step,
               **{f"time/{k}": v for k, v in phases.items()},
               "time/rollout_gen": st["gen_seconds"], "time/rollout_tool": st["tool_seconds"],
               **{f"rollout/{k}": v for k, v in rstats.items()},
               **{f"train/{k}": v for k, v in tstats.items()},
               "mem/vllm_gpu_peak_gb": torch.cuda.max_memory_allocated(0) / 2**30,
               "mem/train_gpu_peak_gb": torch.cuda.max_memory_allocated(1) / 2**30,
               "turns": st["turns"]}
        append_jsonl(metrics_path, rec)
        print(f"step {step + 1:4d} | {rec['step_seconds']:6.1f}s | reward {rstats['accuracy']:.3f} | "
              f"tools/traj {rstats['tool_calls_per_traj']:.2f} | len {rstats['resp_len_mean']:.0f} | "
              f"rollout {phases.get('rollout', 0):.1f}s train {phases.get('train', 0):.1f}s "
              f"sync {phases.get('weight_sync', 0):.2f}s", flush=True)

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            append_jsonl(eval_path, {"step": step + 1, **evaluate(engine, eval_set)})
        if (step + 1) % args.ckpt_every == 0 or step + 1 == args.steps:
            blocking = ckpt.save(ckpt_path, trainer.state(), step + 1, {"run_name": args.run_name})
            print(f"checkpoint snapshot at step {step + 1} (blocking {blocking:.1f}s)", flush=True)

    ckpt.wait()
    if args.save_final:
        final = os.path.join(run_dir, "final_hf")
        trainer.model.to(torch.bfloat16).save_pretrained(final, safe_serialization=True)
        engine.tokenizer.save_pretrained(final)
        print(f"saved delivery model to {final}", flush=True)


if __name__ == "__main__":
    main()
