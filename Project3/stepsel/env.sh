# source this before running anything in stepsel/
export P3=/scratch/kz2907/dl_proj3
export HF_HOME=/scratch/kz2907/hf_cache HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 WANDB_MODE=disabled
unset PYTHONPATH
export PATH="$P3/.venv/bin:$PATH"
cd $P3/stepsel
