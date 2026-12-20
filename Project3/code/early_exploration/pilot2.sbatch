#!/bin/bash
# Second pilot: warm-up, cost of training on all steps, then one RL run. Its warm-up (job 79695) is the checkpoint
# that every RL run starts from; code/warmup/sft.py reproduces it.
# Usage, from Project3/: sbatch code/early_exploration/pilot2.sbatch
#SBATCH --job-name=p3-pilot2
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/pilot2_%j.out
source code/env.sh
export HF_HUB_OFFLINE=1
set -e
R=results/pilot2_$SLURM_JOB_ID
python code/warmup/sft.py --out $R/sft
python code/common/train.py --model $R/sft --task countdown --frac 1.0 --iters 3 --n_eval 64 --out $R/cost100
python code/common/train.py --model $R/sft --task countdown --rule high_entropy --frac 0.25 --iters 80 --eval_every 20 --out $R/he25
