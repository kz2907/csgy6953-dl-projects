# Sourced by every .sbatch file, which must be submitted from Project3/.
# P3 is the Project3/ folder, wherever it was cloned. It should contain .venv/ and egspo-dllm-rl/ (see README).
export P3="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"  # set HF_HOME yourself to keep downloads elsewhere
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 WANDB_MODE=disabled
unset PYTHONPATH
export PATH="$P3/.venv/bin:$PATH"
cd "$P3"
