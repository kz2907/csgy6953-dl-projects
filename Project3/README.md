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

**We don't have an answer yet.** The best high-entropy run solved 40.6%, but random has not finished with the same
settings, so there is nothing fair to compare it with.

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
| ✅ | RL, high-entropy steps | 3e-4 | 120 | 17.2% | Learning rate is too high |

### Still to do

- [ ] **1. Run random steps at learning rate 1e-4** (job submitted December 16). This is the fair comparison with the 40.6%.
- [ ] **2. Run the "skip blank steps" experiment** (explained below). We'll decide after seeing the result of step 1.
- [ ] **3. Make plots** of learning curves and final scores. `stepsel/plots.py` draws them and
  `stepsel/figures/` holds the current versions; it finds runs by itself, so re-run it once step 1
  lands and the new arm appears on its own.
- [ ] **4. Study what goes wrong.** In the 40.6% run, 186 of 256 answers use the same pattern, `(a-b)+c`, and
  validation accuracy fell to 2.7% partway through before recovering.
- [ ] **5. Write the report** (8 pages maximum).

**Only if we have time**

- [ ] Repeat the random and high-entropy runs at 1e-4 with a different random seed, to check that the result wasn't luck.

## The "skip blank steps" experiment

This is our proposed extension of the paper. It has not been run yet.

**The problem.** The model always fills 128 slots over its 64 steps, but most answers are much shorter than that. It
fills the remaining slots with blanks (padding), so many steps only write blanks. Training on those steps
probably teaches the model little about solving the puzzle.

- **Random picking** wastes much of its training this way: about 60% of the steps it picks are blank.
- **High-entropy picking** almost never picks blank steps early in training, because the model is very sure about
  blanks and this method picks the steps it is unsure about.

**The question.** If high-entropy beats random, there are two possible reasons:

- **A:** Steps where the model is unsure really are better to train on.
- **B:** High-entropy just avoids wasting training on blanks.

**The experiment.** Train with random picking again, but only pick from steps that write real text. Everything else
stays the same as the random run at learning rate 1e-4. Then compare the scores:

| Result | What it suggests |
|---|---|
| Scores about the same as high-entropy | B: skipping blanks may be enough |
| High-entropy still scores clearly higher | A: unsure steps are better to train on |

With one run per method, a small difference could be luck. This would take about 1.5 hours on one A100, using the
`--exclude_padding` option in `train.py`.

## Files (`stepsel/`)

- `train.py`: RL training and evaluation
- `sft.py`: supervised warm-up
- `diffusion.py`: sampling and step selection
- `tasks.py`: data splits, prompts and scoring
- `modeling_a2d_qwen3.py`: model code
- `plots.py`: figures and a results table for the report, built from `runs/`
- `test_stepsel.py`: tests
- `probe.py`: early diagnostic script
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

From `stepsel/`:

```bash
python sft.py --out runs/pilot2_79695/sft   # warm-up; weights are not in this repo
sbatch lr.sbatch 1e-4                       # high-entropy steps
sbatch random_lr.sbatch 1e-4                # random steps, same settings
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
