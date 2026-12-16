# Project 3: Which steps should we train on?

**Status: in progress.** The report is due December 22, 2026.

## The idea

- **Task:** Countdown. The model gets three numbers and a target, and must write an equation that hits the target.
- **Model:** a small diffusion language model. It writes each answer in 64 small steps.
- **Training:** we use reinforcement learning (RL), which rewards correct answers. To save compute, we train on
  only 16 of the 64 steps.
- **Our question:** which 16 steps should we pick?
  - **High-entropy** (the paper's method): the steps where the model was most unsure.
  - **Random** (the baseline): any 16 steps.

**We don't have a firm answer yet.** With the same settings, high-entropy solved 40.6% and random solved 33.6%. That
favors high-entropy, but with one run each, the gap could be luck. On our own test split it is much smaller
(30.9% vs. 29.7%).

## Plan

1. **Reproduce a result from the paper.** Score the authors' released 8B model with their own evaluation script and
   compare it with their published number. This checks their model, but not whether high-entropy beats random,
   because they did not release a random-steps model.
2. **Run our own experiment.** Test whether high-entropy still beats random on a much smaller model (0.6B).

## Checklist

### Done

Scores are the percent of the paper's 256 test problems solved. Each run was done once.

| | What we ran | Learning rate | RL iterations | Solved | What it tells us |
|---|---|---|---|---|---|
| ✅ | Original model, no training | - | - | 0.0% | It can't do the task |
| ✅ | Warm-up: trained on example answers, no RL | - | - | 13.7% | Starting point for every RL run |
| ✅ | RL, random steps | 3e-5 | 80 | 19.1% | Slightly better than the warm-up |
| ✅ | RL, high-entropy steps | 3e-5 | 80 | 22.3% | Too close to random to call |
| ✅ | RL, high-entropy steps | 1e-4 | 120 | **40.6%** | Best score, but training was unstable |
| ✅ | RL, random steps | 1e-4 | 120 | 33.6% | Fair comparison with the 40.6%: behind, but not clearly |
| ✅ | RL, high-entropy steps | 3e-4 | 120 | 17.2% | Learning rate is too high |

### Still to do

- [ ] **1. Score the paper's checkpoints** (job 81101, submitted December 16). Percent solved on the same 256 problems,
  with 128-token answers:

  | LLaDA-8B model | Paper | Ours |
  |---|---|---|
  | Original, no RL | 20.7% | pending |
  | EGSPO (high-entropy steps) | 82.0% | pending |
  | EGSPO-SA (the paper's full method) | 84.0% | pending |

- [ ] **2. Repeat our two main runs with seed 1** (submitted December 16), to see whether the 7-point gap holds up.
  All runs in the table above used seed 0.
  - High-entropy steps, learning rate 1e-4: job 81067
  - Random steps, learning rate 1e-4: job 81068
- [ ] **3. Make plots** of learning curves and final scores.
- [ ] **4. Study what goes wrong.** In the 40.6% run, 186 of 256 answers use the same pattern, `(a-b)+c`, and
  validation accuracy fell to 2.7% partway through before recovering.
- [ ] **5. Write the report** (8 pages maximum).

**Not doing:** the "skip blank steps" experiment (random picking that avoids steps that only write padding) and any
training of the 8B model. The first could go in the report as future work.

## Files (`stepsel/`)

- `train.py`: RL training and evaluation
- `sft.py`: supervised warm-up
- `diffusion.py`: sampling and step selection
- `tasks.py`: data splits, prompts and scoring
- `modeling_a2d_qwen3.py`: model code
- `test_stepsel.py`: tests
- `probe.py`: early diagnostic script
- `eval_paper.sbatch`, `score_paper.py`: score the paper's released checkpoints with the authors' code
- `*.sbatch`: Slurm jobs
- `runs/`: saved configs, metrics and sample outputs (no model weights)

## Setup

From `Project3/`, in a Python virtual environment:

```bash
git clone https://github.com/vishnutez/egspo-dllm-rl
git -C egspo-dllm-rl checkout a9d19d607532903f6e57a417e47f227fe6404175
pip install -r stepsel/requirements.txt
```

The scripts are set up for our cluster. Before using them elsewhere, change the paths in `stepsel/env.sh` and
the account, partition, output and `source` lines in the `.sbatch` files. Jobs run with `HF_HUB_OFFLINE=1`, so
download the model `dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1` and the dataset
`Jiayi-Pan/Countdown-Tasks-3to4` first.

## Running

### Reproduce the paper's score

From `stepsel/`, download the base model and the two Countdown adapters (about 17 GB), then submit the job:

```bash
hf download GSAI-ML/LLaDA-8B-Instruct --revision 08b83a6feb34df1a6011b80c3c00c7563e963b07
hf download fatemehdoudi97/egspo-llada-8b --revision d0a5fa17f61c0a70891be92b38bd30dd3ec651f0 \
  --include "countdown/*/adapter_*"
sbatch eval_paper.sbatch   # writes runs/paper_eval_<job id>/scores.json
```

The authors' scorer uses `tiktoken`, which downloads a file the first time it runs. If compute nodes are offline, run
`python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"` on a login node first, with
`TIKTOKEN_CACHE_DIR` set as in the job script.

### Run our experiment

From `stepsel/`. The second argument is the random seed (default 0):

```bash
python sft.py --out runs/pilot2_79695/sft   # warm-up; weights are not in this repo
sbatch lr.sbatch 1e-4 0                     # high-entropy steps
sbatch random_lr.sbatch 1e-4 0              # random steps, same settings
sbatch lr.sbatch 1e-4 1                     # repeat both with seed 1
sbatch random_lr.sbatch 1e-4 1
```

Training ran on one A100. A 120-iteration run takes about 1.5 hours and 33 GB of GPU memory.

## Acknowledgments

- Prompts, Countdown test data and scoring helpers come from
  [egspo-dllm-rl](https://github.com/vishnutez/egspo-dllm-rl).
- `modeling_a2d_qwen3.py` is adapted from
  [dllm-hub](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1) (Apache-2.0).
- We used Claude Code to help write code and documentation.
