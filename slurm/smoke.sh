#!/bin/bash
#SBATCH -J agentrl-smoke
#SBATCH -p mc
#SBATCH --gres=gpu:a100:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source slurm/common.sh
python -m unittest discover tests
python scripts/train.py --run-name smoke --steps 3 --prompts-per-step 8 --group-size 4 \
    --eval-every 3 --eval-size 32 --ckpt-every 2
python scripts/train.py --run-name smoke --steps 4 --prompts-per-step 8 --group-size 4 \
    --eval-every 100 --eval-size 32 --ckpt-every 100 --resume
