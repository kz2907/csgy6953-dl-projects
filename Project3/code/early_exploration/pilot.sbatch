#!/bin/bash
# First pilot: can the 0.6B model do either task, does reward move, and what does a run cost?
# Not needed for the main results.
# Usage, from Project3/: sbatch code/early_exploration/pilot.sbatch
#SBATCH --job-name=p3-pilot
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/pilot_%j.out
source code/env.sh
export HF_HUB_OFFLINE=1
set -e
R=results/pilot_$SLURM_JOB_ID
for t in sudoku countdown; do python code/common/train.py --task $t --eval_only --out $R/base_$t; done
for t in sudoku countdown; do   # cost and memory at the largest budget
  python code/common/train.py --task $t --frac 1.0 --iters 5 --eval_every 1000 --out $R/cost100_$t
done
for t in sudoku countdown; do   # does anything learn?
  python code/common/train.py --task $t --rule high_entropy --frac 0.25 --iters 100 --out $R/he25_$t
done
