"""Scoring and greedy evaluation for the tool-use agent."""
from agentrl.agent_rollout import AgentRolloutEngine, Trajectory
from agentrl.data import Problem
from agentrl.metrics import agent_rollout_stats
from agentrl.reward import compute_reward


def score(engine: AgentRolloutEngine, trajs: list[Trajectory], gold: dict[int, str]) -> None:
    for t in trajs:
        t.reward = compute_reward(engine.decode(t.response_ids), gold[t.problem_idx], strict=True)


def evaluate(engine: AgentRolloutEngine, problems: list[Problem]) -> dict:
    """Greedy (temperature 0), one sample per problem."""
    gold = {p.idx: p.gold for p in problems}
    trajs, st = engine.rollout(problems, group_size=1, temperature=0.0)
    score(engine, trajs, gold)
    s = agent_rollout_stats(trajs, 1, st)
    keep = ["accuracy", "tool_calls_per_traj", "tool_error_rate", "frac_using_tool",
            "truncated_frac", "fake_output_frac", "resp_len_mean", "rollout_wall_seconds"]
    return {k: s[k] for k in keep} | {"num_problems": len(problems)}
