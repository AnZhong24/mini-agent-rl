# Results

## Rollout benchmark

128 prompts x group 8, mean ± std over repeats.

| config | rollout wall (s) | gen (s) | tool (s) | prefix-cache hit | prefill tokens submitted | policy tokens | acc |
|---|---|---|---|---|---|---|---|
| apc_off_parallel_tools | 38.6 ± 2.8 | 30.1 | 8.3 | 0.000 | 283,323 | 275,508 | 0.540 |
| apc_on_async_procpool | 19.4 ± 0.9 | 18.9 | 0.0 | 0.919 | 283,507 | 276,044 | 0.543 |
| apc_on_async_threadpool | 37.6 ± 3.6 | 36.4 | 0.0 | 0.919 | 285,610 | 276,406 | 0.541 |
| apc_on_parallel_tools | 31.1 ± 1.5 | 22.2 | 8.7 | 0.919 | 287,096 | 276,658 | 0.539 |
| apc_on_sequential_tools | 52.9 ± 3.2 | 22.2 | 30.5 | 0.919 | 287,096 | 276,658 | 0.539 |
| apc_on_sync_procpool | 24.6 ± 0.4 | 23.4 | 1.1 | 0.919 | 287,096 | 276,658 | 0.539 |

## Training

Run: `results/train`, 200 steps.

| eval step | GSM8K acc | tool calls/traj | tool err rate | truncated |
|---|---|---|---|---|
| 0 | 0.702 | 0.01 | 0.143 | 0.004 |
| 25 | 0.734 | 0.00 | 0.000 | 0.006 |
| 50 | 0.746 | 0.00 | 0.000 | 0.004 |
| 75 | 0.730 | 0.00 | 0.000 | 0.002 |
| 100 | 0.732 | 0.00 | 0.000 | 0.004 |
| 125 | 0.742 | 0.00 | 0.000 | 0.000 |
| 150 | 0.752 | 0.00 | 0.000 | 0.000 |
| 175 | 0.754 | 0.00 | 0.000 | 0.002 |
| 200 | 0.748 | 0.00 | 0.000 | 0.002 |

Mean step time 16.0s:

- rollout_gen: 6.09s (38.1%)
- rollout_tool: 0.02s (0.1%)
- reward: 0.04s (0.2%)
- old_logprob: 1.66s (10.3%)
- train: 7.90s (49.3%)
- weight_sync: 0.16s (1.0%)
- trainer GPU peak memory: 40.9 GB
- trainer-vs-vLLM |logprob diff| (mean over steps): 0.0060

