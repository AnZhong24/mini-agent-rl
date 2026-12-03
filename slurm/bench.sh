#!/bin/bash
#SBATCH -J agentrl-bench
#SBATCH -p mc
#SBATCH --gres=gpu:a100:1
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source slurm/common.sh
# Each config is a fresh process (fresh engine + cold cache), 3 repeats each.
B="python scripts/bench_rollout.py"
$B --tag apc_off_parallel_tools --no-prefix-caching          # baseline
$B --tag apc_on_sequential_tools --sequential-tools
$B --tag apc_on_parallel_tools                                # thread pool
$B --tag apc_on_sync_procpool --tool-backend process
$B --tag apc_on_async_threadpool --async-rollout
$B --tag apc_on_async_procpool --async-rollout --tool-backend process   # final
