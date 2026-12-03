"""Turn raw logs into figures + a markdown summary.

    python scripts/make_report.py --run runs/grpo_qwen2.5_1.5b --bench results/bench --out results
"""
import argparse
import glob
import json
import os
import statistics as stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def smooth(xs, k=5):
    return [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]


def training_report(run_dir, out, lines):
    m = read_jsonl(os.path.join(run_dir, "metrics.jsonl"))
    ev = read_jsonl(os.path.join(run_dir, "eval.jsonl"))
    steps = [r["step"] for r in m]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(steps, [r["rollout/accuracy"] for r in m], alpha=0.3, color="C0")
    ax[0].plot(steps, smooth([r["rollout/accuracy"] for r in m]), color="C0", label="train reward (smoothed)")
    ax[0].plot([e["step"] for e in ev], [e["accuracy"] for e in ev], "o-", color="C3", label="GSM8K test acc (greedy)")
    ax[0].set_xlabel("step"); ax[0].set_title("Reward / accuracy"); ax[0].legend()
    ax[1].plot(steps, smooth([r["rollout/tool_calls_per_traj"] for r in m]), label="tool calls / traj")
    ax[1].plot(steps, smooth([r["rollout/tool_error_rate"] for r in m]), label="tool error rate")
    ax[1].plot(steps, smooth([r["rollout/zero_signal_group_frac"] for r in m]), label="zero-signal group frac")
    ax[1].set_xlabel("step"); ax[1].set_title("Agent behaviour"); ax[1].legend()
    ax[2].plot(steps, smooth([r["rollout/resp_len_mean"] for r in m]), label="mean response tokens")
    ax[2].set_xlabel("step"); ax[2].set_title("Response length"); ax[2].legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "training_curves.png"), dpi=130); plt.close(fig)

    phases = ["time/rollout_gen", "time/rollout_tool", "time/reward", "time/old_logprob", "time/train", "time/weight_sync"]
    avg = {p: stats.mean(r.get(p, 0.0) for r in m) for p in phases}
    total = stats.mean(r["step_seconds"] for r in m)
    fig, ax = plt.subplots(figsize=(8, 3))
    left = 0.0
    for i, p in enumerate(phases):
        ax.barh([0], [avg[p]], left=left, color=f"C{i}", label=f"{p.split('/')[1]} {avg[p]:.1f}s")
        left += avg[p]
    ax.set_yticks([]); ax.set_xlabel("seconds per step"); ax.set_title(f"Step time breakdown (mean {total:.1f}s)")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    fig.tight_layout(); fig.savefig(os.path.join(out, "step_time_breakdown.png"), dpi=130); plt.close(fig)

    lines += ["## Training", "", f"Run: `{run_dir}`, {len(m)} steps.", "",
              "| eval step | GSM8K acc | tool calls/traj | tool err rate | truncated |", "|---|---|---|---|---|"]
    for e in ev:
        lines.append(f"| {e['step']} | {e['accuracy']:.3f} | {e['tool_calls_per_traj']:.2f} | "
                     f"{e['tool_error_rate']:.3f} | {e['truncated_frac']:.3f} |")
    lines += ["", f"Mean step time {total:.1f}s:", ""]
    lines += [f"- {p.split('/')[1]}: {avg[p]:.2f}s ({100 * avg[p] / total:.1f}%)" for p in phases]
    lines += [f"- trainer GPU peak memory: {max(r['mem/train_gpu_peak_gb'] for r in m):.1f} GB",
              f"- trainer-vs-vLLM |logprob diff| (mean over steps): "
              f"{stats.mean(r.get('train/logprob_mismatch_abs', 0) for r in m):.4f}", ""]


def bench_report(bench_dir, out, lines):
    files = sorted(glob.glob(os.path.join(bench_dir, "*.json")))
    if not files:
        return
    rows = []
    for f in files:
        d = json.load(open(f))
        runs = d["runs"]
        def ms(k):
            xs = [r.get(k, float("nan")) for r in runs]
            return stats.mean(xs), (stats.stdev(xs) if len(xs) > 1 else 0.0)
        rows.append((d["tag"], ms("rollout_wall_seconds"), ms("rollout_gen_seconds"), ms("rollout_tool_seconds"),
                     ms("prefix_cache_hit_rate"), ms("prefill_tokens_submitted"), ms("policy_tokens"),
                     ms("accuracy")))
    lines += ["## Rollout benchmark", "",
              f"{json.load(open(files[0]))['config']['num_prompts']} prompts x group "
              f"{json.load(open(files[0]))['config']['group_size']}, mean ± std over repeats.", "",
              "| config | rollout wall (s) | gen (s) | tool (s) | prefix-cache hit | prefill tokens submitted | policy tokens | acc |",
              "|---|---|---|---|---|---|---|---|"]
    for tag, w, g, t, h, pf, pt, a in rows:
        lines.append(f"| {tag} | {w[0]:.1f} ± {w[1]:.1f} | {g[0]:.1f} | {t[0]:.1f} | {h[0]:.3f} | "
                     f"{pf[0]:,.0f} | {pt[0]:,.0f} | {a[0]:.3f} |")
    lines.append("")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    tags = [r[0] for r in rows]
    ax.bar(tags, [r[2][0] for r in rows], label="generation")
    ax.bar(tags, [r[3][0] for r in rows], bottom=[r[2][0] for r in rows], label="tool execution")
    ax.set_ylabel("seconds"); ax.set_title("Multi-turn rollout wall time"); ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=12, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "rollout_benchmark.png"), dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--bench", default="results/bench")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lines = ["# Results", ""]
    bench_report(args.bench, args.out, lines)
    if args.run:
        training_report(args.run, args.out, lines)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
