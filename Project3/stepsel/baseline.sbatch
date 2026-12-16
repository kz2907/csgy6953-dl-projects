#!/bin/bash
#SBATCH --job-name=p3-baseline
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
# Countdown scores before RL, on 1024 validation and 1024 test problems plus the paper's test set.
R=runs/baseline_$SLURM_JOB_ID
python train.py --task countdown --eval_only --n_eval 1024 --out $R/untrained
python train.py --model runs/pilot2_79695/sft --task countdown --eval_only --n_eval 1024 --out $R/warmup
