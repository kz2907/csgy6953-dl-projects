#!/bin/bash
#SBATCH --job-name=p3-rand-skip
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/kz2907/dl_proj3/stepsel/logs/%x_%j.out
source /scratch/kz2907/dl_proj3/stepsel/env.sh
export HF_HUB_OFFLINE=1
set -e
# Random steps, never picking blank (padding-only) ones: random_lr.sbatch plus --exclude_padding. Usage: sbatch random_skip.sbatch 1e-4 0
python train.py --model runs/pilot2_79695/sft --task countdown --rule random --exclude_padding --frac 0.25 \
  --lr $1 --seed ${2:-0} --iters 120 --eval_every 20 --out runs/random_skip_$SLURM_JOB_ID/rand_skip_lr$1
