#!/bin/bash
# High-entropy steps at learning rate 3e-4, 120 iterations, seed 0. The 1e-4 runs are in step_selection/.
# Usage, from Project3/: sbatch code/learning_rate/high_entropy_3e-4.sbatch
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
  --lr 3e-4 --seed 0 --iters 120 --eval_every 20 --out results/lr_$SLURM_JOB_ID/lr3e-4
