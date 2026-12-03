# Sourced by the job scripts below.
# venv created with: ~/miniforge3/bin/python3 -m venv --system-site-packages ~/venvs/agentrl && ~/venvs/agentrl/bin/pip install yarl
source "$HOME/venvs/agentrl/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_ENABLE_V1_MULTIPROCESSING=0
cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"; nvidia-smi -L
