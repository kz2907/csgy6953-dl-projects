#!/bin/bash
#SBATCH --job-name=p3-paper-eval
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/kz2907/dl_proj3/stepsel/logs/%x_%j.out
# Scores the paper's released LLaDA-8B Countdown checkpoints with the authors' own evaluation script
# (256 test problems, greedy decoding, 128 tokens, 64 steps). Usage: sbatch eval_paper.sbatch
source /scratch/kz2907/dl_proj3/stepsel/env.sh
export HF_HUB_OFFLINE=1 TIKTOKEN_CACHE_DIR=$P3/tiktoken_cache  # cached: needed offline by their scorer
set -e
OUT=$P3/stepsel/runs/paper_eval_$SLURM_JOB_ID
BASE=$(ls -d $HF_HOME/hub/models--GSAI-ML--LLaDA-8B-Instruct/snapshots/*)
ADAPTERS=$(ls -d $HF_HOME/hub/models--fatemehdoudi97--egspo-llada-8b/snapshots/*)/countdown
cd $P3/egspo-dllm-rl/eval
for CKPT in "" $ADAPTERS/egspo $ADAPTERS/egsposa; do
  torchrun --standalone --nproc_per_node 1 eval_checkpoints.py --dataset countdown --batch_size 8 \
    --gen_length 128 --diffusion_steps 64 --output_dir $OUT --model_path $BASE --checkpoint_path "$CKPT"
  python $P3/stepsel/score_paper.py $OUT
done
