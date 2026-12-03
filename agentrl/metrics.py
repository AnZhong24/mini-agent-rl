"""Rollout statistics that matter for both learning signal and system cost."""
from agentrl.rollout import Sample


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


def rollout_stats(groups: list[list[Sample]], wall_seconds: float) -> dict:
    samples = [s for g in groups for s in g]
    rewards = [s.reward for s in samples]
    resp_lens = [len(s.response_ids) for s in samples]
    gen_tokens = sum(resp_lens)
    prompt_tokens = sum(len(g[0].prompt_ids) for g in groups)  # each prompt prefilled once (ideally)

    # GRPO advantage = reward - group mean. If every sample in a group got the
    # same reward, all advantages are 0 and this prompt contributes no gradient.
    zero_signal = sum(1 for g in groups if len({s.reward for s in g}) == 1)

    mean_len = gen_tokens / max(len(samples), 1)
    return {
        "num_prompts": len(groups),
        "num_samples": len(samples),
        # --- learning signal ---
        "accuracy": sum(rewards) / max(len(rewards), 1),
        "pass@group": sum(1 for g in groups if any(s.reward > 0 for s in g)) / max(len(groups), 1),
        "zero_signal_group_frac": zero_signal / max(len(groups), 1),
        "truncated_frac": sum(s.finish_reason == "length" for s in samples) / max(len(samples), 1),
        # --- system cost ---
        "wall_seconds": wall_seconds,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "gen_tokens_per_s": gen_tokens / wall_seconds if wall_seconds > 0 else 0.0,
        "resp_len_mean": mean_len,
        "resp_len_p50": percentile(resp_lens, 50),
        "resp_len_p90": percentile(resp_lens, 90),
        "resp_len_p99": percentile(resp_lens, 99),
        "resp_len_max": max(resp_lens, default=0),
        # max/mean: how much longer the slowest sample is than a typical one.
        # A synchronous batch finishes only when its longest sample finishes.
        "long_tail_ratio": max(resp_lens, default=0) / mean_len if mean_len else 0.0,
    }


def agent_rollout_stats(trajs, group_size: int, st: dict) -> dict:
    """Stats for multi-turn tool-use trajectories (agentrl.agent_rollout.Trajectory)."""
    n = max(len(trajs), 1)
    groups = [trajs[i:i + group_size] for i in range(0, len(trajs), group_size)]
    policy_tokens = [sum(t.loss_mask) for t in trajs]
    resp_lens = [len(t.response_ids) for t in trajs]
    mean_len = sum(resp_lens) / n
    out = {
        "accuracy": sum(t.reward for t in trajs) / n,
        "pass@group": sum(any(t.reward > 0 for t in g) for g in groups) / max(len(groups), 1),
        "zero_signal_group_frac": sum(len({t.reward for t in g}) == 1 for g in groups) / max(len(groups), 1),
        "truncated_frac": sum(t.finish_reason == "length" for t in trajs) / n,
        "tool_calls_per_traj": sum(t.num_tool_calls for t in trajs) / n,
        "tool_error_rate": sum(t.num_tool_errors for t in trajs) / max(sum(t.num_tool_calls for t in trajs), 1),
        "fake_output_frac": sum(t.finish_reason == "fake_output" for t in trajs) / n,
        "frac_using_tool": sum(t.num_tool_calls > 0 for t in trajs) / n,
        "policy_tokens": sum(policy_tokens),
        "resp_len_mean": mean_len,
        "resp_len_p90": percentile(resp_lens, 90),
        "resp_len_max": max(resp_lens, default=0),
        "long_tail_ratio": max(resp_lens, default=0) / mean_len if mean_len else 0.0,
        "rollout_wall_seconds": st.get("wall_seconds", 0.0),
        "rollout_gen_seconds": st.get("gen_seconds", 0.0),
        "rollout_tool_seconds": st.get("tool_seconds", 0.0),
        "gen_tokens_per_s": sum(policy_tokens) / st["gen_seconds"] if st.get("gen_seconds") else 0.0,
        "prefill_tokens_submitted": st.get("prefill_tokens_submitted", 0),
        "num_turns": st.get("num_turns", len(st.get("turns", []))),
    }
    sub = st.get("prefill_tokens_submitted", 0)
    out["prefill_tokens_cached"] = st.get("prefill_tokens_cached", 0)
    out["prefill_tokens_computed"] = sub - out["prefill_tokens_cached"]
    out["prefix_cache_hit_rate"] = out["prefill_tokens_cached"] / max(sub, 1)
    return out
