#!/bin/bash
#SBATCH --job-name=p3-uniform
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
# Evenly spaced steps, never picking blank (padding-only) ones: random_skip.sbatch with
# --rule uniform. The paper's third baseline, which beat random in its Figure 4a. Skipping
# blanks keeps it comparable to the other +nopad arms, so the only thing that varies is
# which non-blank steps get picked. Usage: sbatch uniform.sbatch 1e-4 0
python train.py --model runs/pilot2_79695/sft --task countdown --rule uniform --exclude_padding --frac 0.25 \
  --lr $1 --seed ${2:-0} --iters 120 --eval_every 20 --out runs/uniform_$SLURM_JOB_ID/uniform_lr$1
