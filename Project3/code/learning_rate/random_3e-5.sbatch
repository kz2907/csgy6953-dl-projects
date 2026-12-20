#!/bin/bash
# Random steps at the default learning rate (3e-5), 80 iterations, seed 0.
# Same as high_entropy_3e-5.sbatch except for --rule.
# Usage, from Project3/: sbatch code/learning_rate/random_3e-5.sbatch
#SBATCH --job-name=p3-random
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
source code/env.sh
export HF_HUB_OFFLINE=1
set -e
python code/common/train.py --model results/pilot2_79695/sft --task countdown --rule random --frac 0.25 \
  --iters 80 --eval_every 20 --out results/random_$SLURM_JOB_ID/rand25
