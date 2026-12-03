#!/bin/bash
#SBATCH -J agentrl-train
#SBATCH -p mc
#SBATCH --gres=gpu:a100:2
#SBATCH -c 32
#SBATCH --mem=192G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source slurm/common.sh
RUN=${RUN:-grpo_qwen2.5_1.5b}
python scripts/train.py --run-name "$RUN" --resume --save-final "$@"
