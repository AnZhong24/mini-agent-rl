# mini-agent-rl

A small, readable GRPO post-training system for a **multi-turn, tool-using LLM agent**:
vLLM rollout with a Python sandbox, a PyTorch GRPO trainer, in-process weight sync,
async checkpointing, and per-phase profiling. Everything runs on 2× A100.

The task: GSM8K math with a Python tool. The policy writes code between `<python>` tags,
the sandbox executes it, the printed output is appended between `<output>` tags, and the
policy continues until it writes `\boxed{answer}`. Reward = exact match of the boxed answer.

中文学习指南：[docs/GUIDE_zh.md](docs/GUIDE_zh.md)

## Architecture

```
            cuda:0 (vLLM, bf16)                           cuda:1 (trainer, fp32 master + bf16 autocast)
┌──────────────────────────────────────────┐        ┌──────────────────────────────────────────┐
│ async agent loop (add_request / step)     │ trajs  │ group-relative advantages (GRPO)          │
│  • token-level trajectories + loss_mask   │ ─────► │ old logprob → clipped PG (2 minibatches)  │
│  • prefix caching across turns & group    │        │ token-level loss, policy tokens only      │
│  • tools in a spawned process pool        │ ◄───── │ export bf16 weights                       │
└──────────────────────────────────────────┘ weights└──────────────────────────────────────────┘
       weight sync = GPU→GPU tensor copy into the live engine + prefix-cache reset (~0.15 s)
```

| file | what it does |
|---|---|
| `agentrl/agent_rollout.py` | multi-turn rollout: sync (turn-barrier) and async (per-trajectory) agent loops |
| `agentrl/sandbox.py` | subprocess Python sandbox; thread / process pool executors |
| `agentrl/grpo.py` | GRPO trainer: advantages, clipped loss, KL (optional), diagnostics |
| `agentrl/utils.py` | phase timer, run metadata, deterministic sampler, async atomic checkpoints |
| `scripts/train.py` | training loop: rollout → reward → update → weight sync → eval/ckpt |
| `scripts/bench_rollout.py` | rollout system benchmark (one config per process, 3 repeats) |
| `scripts/make_report.py` | figures + `results/summary.md` from raw logs |

Design choices worth noting:

- **Trajectories are token ids end to end.** Turns are appended as tokens (never re-rendered
  through the chat template), so the trainer scores exactly the tokens the policy sampled and
  turn *k+1* shares an exact prefix with turn *k* (prefix-cache hits).
- **`loss_mask`** zeroes tool-output tokens: they come from the environment, not the policy.
- **`<output>` is a stop string.** Early runs showed the model *hallucinating* tool results;
  now such trajectories end immediately with reward 0.
- **fp32 master weights.** At lr = 1e-6 a bf16 parameter update is rounded away.
- **Reproducibility.** Each run directory stores config, git commit, library versions and the
  Slurm job id next to its metrics; the prompt batch for step *s* depends only on (seed, *s*),
  so `--resume` replays the same data. Checkpoints are written to `*.tmp` then atomically renamed.

## Results

Qwen2.5-1.5B-Instruct, A100-80GB, vLLM 0.19.1, torch 2.10. Raw logs: `results/`.

### Rollout system benchmark

128 GSM8K prompts × 8 samples, ≤4 tool turns, ≤1536 response tokens, temperature 1.0.
Mean of 3 repeats, cold prefix cache each repeat. Same seeds in every config.

![rollout benchmark](results/rollout_benchmark.png)

| config | rollout wall (s) | speed-up |
|---|---|---|
| sync, prefix cache **off**, thread-pool tools (baseline) | 38.6 | 1.00× |
| sync, prefix cache on, **sequential** tools | 52.9 | 0.73× |
| sync, prefix cache on, thread-pool tools | 31.1 | 1.24× |
| sync, prefix cache on, process-pool tools | 24.6 | 1.57× |
| async, prefix cache on, thread-pool tools | 37.6 | 1.03× |
| **async, prefix cache on, process-pool tools** | **19.4** | **1.99×** |

What we learned:

1. **Prefix caching** (shared prompt across the group + history across turns) hits ~92% of
   prefill tokens and cuts generation time by ~26% (30.1 s → 22.2 s).
2. **Tool execution was the hidden bottleneck.** With a thread pool, tool calls cost ~9 s per
   rollout even though they run in parallel; moving them to a *spawned process pool* cut that
   to ~1 s. Our working explanation is that each call `fork`s from the main process, which holds
   the CUDA context and a large address space, plus GIL contention from the babysitting threads.
   We did not isolate the two effects.
3. **Async alone made things worse** with the thread pool (37.6 s vs 31.1 s): tool threads now
   compete with the in-process engine's scheduler loop. With the process pool the per-trajectory
   async loop removes the turn barrier and is 1.27× faster than sync (24.6 s → 19.4 s).

### GRPO training

200 steps × 32 prompts × 8 samples, lr 1e-6, no KL, async rollout + process-pool tools.
Evaluation: 500 GSM8K test problems, greedy decoding, answer must be in `\boxed{}`.
Full numbers: [results/summary.md](results/summary.md); raw logs: [results/train/](results/train/).

| step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| GSM8K test acc | 0.702 | 0.734 | 0.746 | 0.730 | 0.732 | 0.742 | 0.752 | 0.754 | **0.748** |

![training curves](results/training_curves.png)

Mean step time is 16.0 s (wall clock for 200 steps incl. 9 evaluations: 60 min):

![step time breakdown](results/step_time_breakdown.png)

What we learned:

1. **The gain is real, and mostly not formatting.** Most of it arrives in the first 25–50 steps.
   A paired re-evaluation of the base and final models on the **full** GSM8K test set
   (1319 problems, greedy, [`scripts/eval_compare.py`](scripts/eval_compare.py),
   [results](results/eval_compare/compare.json)):

   | scoring | base | trained | Δ | fixed / broken | McNemar p |
   |---|---|---|---|---|---|
   | strict (`\boxed{}` required, = training reward) | 72.6% | 77.6% | +5.1 pts | 153 / 86 | 1.7e-5 |
   | lenient (last number also counts) | 74.5% | 77.6% | +3.1 pts | 130 / 89 | 0.007 |

   About 2 points come from formatting (`\boxed{}` rate 96.6% → 99.2%); the remaining ~3 points
   are more problems actually solved, and significant. (The 500-problem subset used during
   training gives 70.2% → 74.8%.)
2. **The agent stopped using its tool.** Early tool calls failed ~40% of the time and the reward
   only checks the final answer, so GRPO learned that answering directly is safer: tool calls
   per trajectory went 0.22 → 0 within ~20 steps. A tool-success reward or an SFT warm-up on
   tool-using traces would be needed to keep the agent behaviour.
3. **The learning signal dries up.** The fraction of prompt groups whose 8 samples all get the
   same reward (zero advantage → no gradient) rose from ~10% to 70–80%. GSM8K is too easy for
   the trained policy; harder data or dynamic sampling (resample until groups are mixed, as in
   DAPO) is the next lever. This is also why steps got faster over time: fewer samples to train on.
4. **After the rollout fixes, training is the bottleneck**: generation 38%, old-logprob 10%,
   policy update 49%, weight sync 1% of the step. Tool latency is fully hidden by the async loop.
5. Systems sanity checks: trainer-vs-vLLM per-token |Δ logprob| averaged 0.006; trainer GPU
   peak 40.9 GB; the async checkpoint blocked training for 9.8 s while the 18 GB write took
   186 s in the background (the synchronous version blocked for ~170 s).

## Reproduce

```bash
# on a Slurm cluster with A100s (see slurm/common.sh for the environment)
sbatch slurm/smoke.sh                                   # unit tests + 4 steps + resume test
sbatch slurm/bench.sh                                   # rollout benchmark (1 GPU)
sbatch --export=ALL,RUN=grpo slurm/train.sh --steps 200 --async-rollout --tool-backend process
python scripts/make_report.py --run runs/grpo --bench results/bench --out results
```

CPU-only unit tests: `python -m unittest discover tests`.

## Limitations

- The sandbox is a subprocess with rlimits, **not** a security boundary.
- Rollout and training alternate, so each GPU idles while the other works; a colocated
  design with vLLM sleep mode, or off-policy async training, would raise utilization.
- Single-GPU trainer (no FSDP); fine for 1.5B, not for 7B+.
