#!/bin/bash
# Pilot 2: supervised warm-up on Countdown, cost of the 100% budget, then one RL run.
#SBATCH --job-name=p3-pilot2
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/kz2907/dl_proj3/stepsel/logs/pilot2_%j.out
source /scratch/kz2907/dl_proj3/stepsel/env.sh
export HF_HUB_OFFLINE=1
set -e
R=runs/pilot2_$SLURM_JOB_ID
python sft.py --out $R/sft
python train.py --model $R/sft --task countdown --frac 1.0 --iters 3 --n_eval 64 --out $R/cost100
python train.py --model $R/sft --task countdown --rule high_entropy --frac 0.25 --iters 80 --eval_every 20 --out $R/he25
