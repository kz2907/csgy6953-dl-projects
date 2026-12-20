#!/bin/bash
# Scores before RL: the untrained model and the warm-up checkpoint, on 1024 validation and 1024 test
# problems plus the paper's test set.
# Usage, from Project3/: sbatch code/warmup/baseline.sbatch
#SBATCH --job-name=p3-baseline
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
R=results/baseline_$SLURM_JOB_ID
python code/common/train.py --task countdown --eval_only --n_eval 1024 --out $R/untrained
python code/common/train.py --model results/pilot2_79695/sft --task countdown --eval_only --n_eval 1024 --out $R/warmup
