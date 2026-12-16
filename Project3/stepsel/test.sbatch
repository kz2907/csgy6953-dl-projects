#!/bin/bash
#SBATCH --job-name=p3-test
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/kz2907/dl_proj3/stepsel/logs/test_%j.out
source /scratch/kz2907/dl_proj3/stepsel/env.sh
python -m pytest -q test_stepsel.py
