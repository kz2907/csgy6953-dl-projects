#!/bin/bash
#SBATCH --job-name=p3-rand-lr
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
# Random-step baseline for lr.sbatch: identical except for --rule. Usage: sbatch random_lr.sbatch 1e-4
python train.py --model runs/pilot2_79695/sft --task countdown --rule random --frac 0.25 \
  --lr $1 --seed ${2:-0} --iters 120 --eval_every 20 --out runs/random_lr_$SLURM_JOB_ID/rand_lr$1
