#!/bin/bash
# Unit tests. CPU only, about 1 minute.
# Usage, from Project3/: sbatch code/tests/test.sbatch
#SBATCH --job-name=p3-test
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=00:20:00
#SBATCH --output=logs/test_%j.out
source code/env.sh
python -m pytest -q code/tests/test_stepsel.py
