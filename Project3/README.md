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

**High-entropy is ahead so far, and avoiding blank steps seems to explain part of its lead.** It solved 42.6% on average,
vs. 36.9% for random steps that skip blanks and 28.5% for plain random. Two seeds are too few to be sure.
**See [RESULTS.md](RESULTS.md) for all the main results.**

## Plan

1. **Reproduce a result from the paper.** Score the authors' released 8B model with their own evaluation script and
   compare it with their published number. This checks their model, but not whether high-entropy beats random,
   because they did not release a random-steps model.
2. **Run our own experiment.** Test whether high-entropy still beats random on a much smaller model (0.6B),
   and whether that is only because it avoids blank steps.

## Checklist

### Done

Scores are the percent of the paper's 256 test problems solved. All runs in this table used seed 0.

| | What we ran | Learning rate | RL iterations | Solved | What it tells us |
|---|---|---|---|---|---|
| ✅ | Original model, no training | - | - | 0.0% | It can't do the task |
| ✅ | Warm-up: trained on example answers, no RL | - | - | 13.7% | Starting point for every RL run |
| ✅ | RL, random steps | 3e-5 | 80 | 19.1% | Slightly better than the warm-up |
| ✅ | RL, high-entropy steps | 3e-5 | 80 | 22.3% | Too close to random to call |
| ✅ | RL, high-entropy steps | 1e-4 | 120 | **40.6%** | Best score, but training was unstable |
| ✅ | RL, random steps | 1e-4 | 120 | 33.6% | Fair comparison with the 40.6%: 7 points behind |
| ✅ | RL, high-entropy steps | 3e-4 | 120 | 17.2% | Learning rate is too high |

We then repeated the two main runs (learning rate 1e-4, 120 iterations) with seed 1:

| Steps | Seed 0 | Seed 1 | Average |
|---|---|---|---|
| High-entropy | 40.6% | 44.5% | **42.6%** |
| Random | 33.6% | 23.4% | 28.5% |

High-entropy also won with both seeds on our own test split (30.9% vs. 29.7%, then 34.4% vs. 19.5%). The size of the
gap varies a lot between seeds. The seed 1 runs are jobs 81067 (high-entropy) and 81068 (random).

### Remaining steps

- [x] **1. Score the paper's checkpoints** (job 81287). See [RESULTS.md](RESULTS.md).
- [x] **2. Run the "skip blank steps" experiment** (jobs 81291 and 81292). See [RESULTS.md](RESULTS.md).
- [x] **2b. Run low-entropy steps, skipping blanks** (jobs 81645 and 81646). See [RESULTS.md](RESULTS.md).
- [x] **2c. Run uniform steps, skipping blanks** (jobs 84391 and 84392). See [RESULTS.md](RESULTS.md).
- [ ] **3. Make plots** of learning curves and final scores. `stepsel/plots.py` draws them and
  `stepsel/figures/` holds the current versions; it finds runs by itself, so re-run it when a new run lands.
- [ ] **4. Study what goes wrong.** In the 40.6% run, 186 of 256 answers use the same pattern, `(a-b)+c`, and
  validation accuracy fell to 2.7% partway through before recovering.
- [ ] **5. Write the report** (8 pages maximum).

**Not doing:** any training of the 8B model.

## The "skip blank steps" experiment

**The problem.** The model always takes 64 steps, but many of them only write blanks (padding) after the answer is
finished. Training on those steps probably teaches it little about the puzzle. In our four main runs, this is the
share of the training steps picked that were blank:

| Steps | Seed 0 | Seed 1 |
|---|---|---|
| High-entropy | 10% | 7% |
| Random | 57% | 58% |

So there are two possible reasons why high-entropy wins:

- **A:** Steps where the model is unsure really are better to train on.
- **B:** High-entropy just wastes less training on blanks.

**The experiment.** Train with random picking again, but only pick from steps that write real text (the
`--exclude_padding` option in `train.py`). Everything else stays the same as the random runs at learning rate 1e-4.

| Result | What it suggests |
|---|---|
| About the same as high-entropy (42.6%) | B: skipping blanks may be enough |
| About the same as plain random (28.5%) | A: unsure steps are better to train on |
| In between | Both may play a part |

If an answer has fewer than 16 non-blank steps, we train on all of them, so these runs may train on fewer steps in
total. The `pairs` value in each `log.jsonl` records how many were used (768 per iteration in the other runs).

**The result:** in between, at 36.9% (see [RESULTS.md](RESULTS.md)). With two seeds, this is evidence, not proof. Each run takes about 1.5 hours on one A100.

## Files (`stepsel/`)

- `train.py`: RL training and evaluation
- `sft.py`: supervised warm-up
- `diffusion.py`: sampling and step selection
- `tasks.py`: data splits, prompts and scoring
- `modeling_a2d_qwen3.py`: model code
- `plots.py`: figures and a results table for the report, built from `runs/`
- `test_stepsel.py`: tests
- `probe.py`: early diagnostic script
- `eval_paper.sbatch`, `score_paper.py`: score the paper's released checkpoints with the authors' code
- `*.sbatch`: Slurm jobs
- `runs/`: saved configs, metrics and sample outputs (no model weights; the warm-up checkpoint is on Hugging Face, see [Run our experiment](#run-our-experiment))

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

From `stepsel/`. Every run starts from the warm-up checkpoint. To skip the warm-up, download ours from
[kz2907/p3-sft-warmup](https://huggingface.co/kz2907/p3-sft-warmup) (1.2 GB):

```bash
hf download kz2907/p3-sft-warmup --local-dir runs/pilot2_79695/sft
```

It needs this repo's code to load, because the model class is custom (`A2DQwen3LMHeadModel`).

The second argument is the random seed (default 0):

```bash
python sft.py --out runs/pilot2_79695/sft   # warm-up, or download it as above
sbatch lr.sbatch 1e-4 0                     # high-entropy steps
sbatch random_lr.sbatch 1e-4 0              # random steps, same settings
sbatch lr.sbatch 1e-4 1                     # repeat both with seed 1
sbatch random_lr.sbatch 1e-4 1
sbatch random_skip.sbatch 1e-4 0            # random steps that skip blanks
sbatch random_skip.sbatch 1e-4 1
sbatch low_skip.sbatch 1e-4 0               # lowest-entropy steps that skip blanks
sbatch low_skip.sbatch 1e-4 1
```

Figures and a results table, from whatever is in `runs/` (needs only matplotlib, no GPU):

```bash
python plots.py            # -> figures/
python plots.py --dark     # same figures on a dark background, for slides
```

Training ran on one A100. A 120-iteration run takes about 1.5 hours and 33 GB of GPU memory.

## Acknowledgments

- Prompts, Countdown test data and scoring helpers come from
  [egspo-dllm-rl](https://github.com/vishnutez/egspo-dllm-rl).
- `modeling_a2d_qwen3.py` is adapted from
  [dllm-hub](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1) (Apache-2.0).
- We used Claude Code to help write code and documentation.
