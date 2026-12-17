#!/bin/bash
#SBATCH --job-name=p3-lowent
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
# The opposite of the paper's rule: train on the steps the model is most sure about.
# Expected to be the worst arm, which is the point - it turns high-vs-random into a trend.
# Identical to lr.sbatch except for --rule. Usage: sbatch low_entropy.sbatch 1e-4 0
python train.py --model runs/pilot2_79695/sft --task countdown --rule low_entropy --frac 0.25 \
  --lr $1 --seed ${2:-0} --iters 120 --eval_every 20 --out runs/lowent_$SLURM_JOB_ID/lowent_lr$1
