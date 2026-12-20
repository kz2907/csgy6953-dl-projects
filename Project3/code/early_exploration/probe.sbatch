#!/bin/bash
# Early diagnostic: rollout speed, and which prompt format works best. Not needed for the main results.
# Usage, from Project3/: sbatch code/early_exploration/probe.sbatch
#SBATCH --job-name=p3-probe
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/probe_%j.out
source code/env.sh
export HF_HUB_OFFLINE=1
python code/early_exploration/probe.py
