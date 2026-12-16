#!/bin/bash
#SBATCH --job-name=p3-he25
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
# High-entropy rerun (pilot 2 timed out at iter 72): identical to random.sbatch except for --rule.
python train.py --model runs/pilot2_79695/sft --task countdown --rule high_entropy --frac 0.25 \
  --iters 80 --eval_every 20 --out runs/he25_$SLURM_JOB_ID/he25
