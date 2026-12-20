#!/bin/bash
# Lowest-entropy steps, never picking blank ones: random_skip_blanks.sbatch with --rule low_entropy.
# The opposite of the paper's rule, as a control.
# Usage, from Project3/: sbatch code/step_selection/low_entropy_skip_blanks.sbatch 1e-4 0    (learning rate, seed)
#SBATCH --job-name=p3-low-skip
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
python code/common/train.py --model results/pilot2_79695/sft --task countdown --rule low_entropy --exclude_padding --frac 0.25 \
  --lr $1 --seed ${2:-0} --iters 120 --eval_every 20 --out results/low_skip_$SLURM_JOB_ID/low_skip_lr$1
