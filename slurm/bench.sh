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
# Rollout only uses one GPU; each config is a fresh process (fresh engine + cache).
ONLY=${ONLY:-all}
if [ "$ONLY" = async ]; then
  python scripts/bench_rollout.py --tag apc_on_async --async-rollout
  exit 0
fi
python scripts/bench_rollout.py --tag apc_on_parallel_tools
python scripts/bench_rollout.py --tag apc_off_parallel_tools --no-prefix-caching
python scripts/bench_rollout.py --tag apc_on_sequential_tools --sequential-tools
python scripts/bench_rollout.py --tag apc_on_async --async-rollout
