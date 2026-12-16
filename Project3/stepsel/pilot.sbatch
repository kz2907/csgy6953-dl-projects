#!/bin/bash
# Go/no-go pilot: can the 0.6B model do either task at all, does reward move, and what does a run cost?
#SBATCH --job-name=p3-pilot
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/kz2907/dl_proj3/stepsel/logs/pilot_%j.out
source /scratch/kz2907/dl_proj3/stepsel/env.sh
export HF_HUB_OFFLINE=1
set -e
R=runs/pilot_$SLURM_JOB_ID
for t in sudoku countdown; do python train.py --task $t --eval_only --out $R/base_$t; done
for t in sudoku countdown; do   # cost and memory at the largest budget
  python train.py --task $t --frac 1.0 --iters 5 --eval_every 1000 --out $R/cost100_$t
done
for t in sudoku countdown; do   # does anything learn?
  python train.py --task $t --rule high_entropy --frac 0.25 --iters 100 --out $R/he25_$t
done
