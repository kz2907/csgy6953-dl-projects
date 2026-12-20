#!/bin/bash
# High-entropy steps: the paper's rule. Trains on the 16 steps where the model was most unsure.
# Usage, from Project3/: sbatch code/step_selection/high_entropy.sbatch 1e-4 0    (learning rate, seed)
#SBATCH --job-name=p3-lr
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
python code/common/train.py --model results/pilot2_79695/sft --task countdown --rule high_entropy --frac 0.25 \
  --lr $1 --seed ${2:-0} --iters 120 --eval_every 20 --out results/lr_$SLURM_JOB_ID/lr$1
