"""Paired before/after evaluation on the full GSM8K test set.

Step 1 (one process per model, fresh engine):
    python scripts/eval_compare.py run --model Qwen/Qwen2.5-1.5B-Instruct --tag base
    python scripts/eval_compare.py run --model runs/<run>/final_hf --tag trained
Step 2:
    python scripts/eval_compare.py compare --a base --b trained

Reports strict accuracy (answer must be in \\boxed{}, = the training reward),
lenient accuracy (last number in the text also counts), and an exact McNemar
test on the per-problem differences, so we can tell whether the gain is real
and whether it is only formatting.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

OUT = "results/eval_compare"


def run(args):
    from agentrl.agent_rollout import AgentRolloutEngine
    from agentrl.data import load_gsm8k
    from agentrl.reward import compute_reward, extract_answer

    problems = load_gsm8k("test")  # all 1319 problems, original order
    engine = AgentRolloutEngine(args.model, async_rollout=True, tool_backend="process")
    trajs, _ = engine.rollout(problems, group_size=1, temperature=0.0)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{args.tag}.jsonl"), "w") as f:
        for p, t in zip(problems, trajs):
            text = engine.decode(t.response_ids)
            f.write(json.dumps({
                "idx": p.idx, "gold": p.gold,
                "strict": compute_reward(text, p.gold, strict=True),
                "lenient": compute_reward(text, p.gold, strict=False),
                "has_boxed": extract_answer(text, strict=True) is not None,
                "tool_calls": t.num_tool_calls, "resp_len": len(t.response_ids),
                "finish": t.finish_reason, "text": text}, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}/{args.tag}.jsonl")


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: discordant pairs ~ Binomial(b + c, 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(args):
    def load(tag):
        with open(os.path.join(OUT, f"{tag}.jsonl")) as f:
            return [json.loads(line) for line in f]
    A, B = load(args.a), load(args.b)
    assert [x["idx"] for x in A] == [x["idx"] for x in B]
    n = len(A)
    res = {"n": n}
    for metric in ("strict", "lenient"):
        a = [x[metric] for x in A]
        b = [x[metric] for x in B]
        gained = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
        lost = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
        res[metric] = {f"{args.a}_acc": sum(a) / n, f"{args.b}_acc": sum(b) / n,
                       "delta": (sum(b) - sum(a)) / n, "gained": gained, "lost": lost,
                       "mcnemar_p": mcnemar_exact(gained, lost)}
    for tag, rows in ((args.a, A), (args.b, B)):
        res[f"{tag}_boxed_rate"] = sum(x["has_boxed"] for x in rows) / n
        res[f"{tag}_tool_use_rate"] = sum(x["tool_calls"] > 0 for x in rows) / n
        res[f"{tag}_resp_len_mean"] = sum(x["resp_len"] for x in rows) / n
    with open(os.path.join(OUT, "compare.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--tag", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--a", default="base")
    c.add_argument("--b", default="trained")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else compare(args)
