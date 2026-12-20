# Project 3: Which steps should we train on?

A small diffusion language model writes each answer in 64 steps. To save compute, reinforcement learning (RL) can train on
only 16 of them. **Which 16 should we pick?** We test the paper's rule (EGSPO: the steps where the model was most
unsure) against random, evenly spaced and low-entropy steps, on the Countdown number puzzle.

**High-entropy scored best, and avoiding blank steps seems to explain part of its lead.** Percent of the paper's 256 test
problems solved, average of two seeds:

| Steps we train on | Solved |
|---|---|
| High-entropy (the paper's rule) | **42.6%** |
| Random, skipping blanks | 36.9% |
| Uniform, skipping blanks | 35.2% |
| Low-entropy, skipping blanks | 28.7% |
| Random (baseline) | 28.5% |
| No RL (the warm-up every run starts from) | 13.7% |

"Blanks" are steps that only write padding after the answer is finished. Two seeds are evidence, not proof.

## Findings

- **High-entropy steps scored best** on both test sets.
- **Skipping blanks explains part of that.** It lifts random from 28.5% to 36.9%, about 60% of the gap to high-entropy.
- **Which non-blank steps you pick also matters.** Low-entropy steps scored 8 points below random steps that skip blanks.
- **The models learned a narrow trick:** add two numbers and subtract the third. Across the ten main runs, they solved 1 of
  270 attempts at problems that need × or ÷.
- **The paper's released 8B models** scored 71.1% and 76.2%. That is within about 2 points of the paper's first version, but
  8 to 11 below its later ones.

![Final scores for every RL run](figures/final.png)

Details are in [RESULTS.md](results/RESULTS.md) and [FAILURES.md](results/FAILURES.md). The other figures are in
[figures/](figures), with the numbers in [summary.md](figures/summary.md).

## What's in this folder

```
Project3/
├── README.md               this file
├── requirements.txt        Python packages
├── code/                   all code, grouped by experiment
│   ├── common/             shared by every experiment
│   │   ├── train.py            RL training and evaluation
│   │   ├── diffusion.py        sampling, and the step-selection rules we compare (select_steps)
│   │   ├── tasks.py            data splits, prompts and scoring
│   │   └── modeling_a2d_qwen3.py   model code
│   ├── warmup/             supervised warm-up, and scores before RL
│   ├── step_selection/     MAIN EXPERIMENT: one job script per method
│   ├── learning_rate/      the same training at 3e-5 and 3e-4
│   ├── paper_checkpoints/  scores the paper's released 8B models
│   ├── failure_analysis/   sorts every wrong answer by type
│   ├── tests/              unit tests
│   ├── early_exploration/  pilots, not needed for the main results
│   └── env.sh              environment settings that every job loads
├── figures/                the figures, and plots.py, which makes them
├── results/                saved results
│   ├── RESULTS.md          findings, and how sure we are of them
│   ├── FAILURES.md         what goes wrong, and why
│   └── <name>_<job id>/    each run's settings, training log and final answers
└── logs/                   Slurm output (not in git)
```

## Reproduce the main results

Run every command from `Project3/`.

### 1. Set up

We used Python 3.11 on Linux. RL training needs a GPU with about 34 GB of free memory.

```bash
git clone https://github.com/kz2907/csgy6953-dl-projects
cd csgy6953-dl-projects/Project3
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# The authors' code: prompts, test data and scoring
git clone https://github.com/vishnutez/egspo-dllm-rl
git -C egspo-dllm-rl checkout a9d19d607532903f6e57a417e47f227fe6404175
```

Download the dataset and the warm-up checkpoint (1.2 GB) first, because the jobs run offline. Files go to
`~/.cache/huggingface`. To use another folder, set `HF_HOME` before downloading **and** before submitting jobs.

```bash
hf download Jiayi-Pan/Countdown-Tasks-3to4 --repo-type dataset
hf download kz2907/p3-sft-warmup --local-dir results/pilot2_79695/sft
python -m pytest -q code/tests    # about 1 minute, no GPU
```

We used dataset revision `408f70d` and base model revision `c8d24a3`, the latest on December 20, 2026.

### 2. Run the main experiments

Change the `--account` and `--partition` lines in the `.sbatch` files to match your cluster, then submit the jobs.
The arguments are the learning rate and the seed (0 or 1):

| Steps | Command | Our saved runs (seeds 0, 1) | Solved |
|---|---|---|---|
| High-entropy | `sbatch code/step_selection/high_entropy.sbatch 1e-4 <seed>` | `lr_79958`, `lr_81067` | 42.6% |
| Random, skipping blanks | `sbatch code/step_selection/random_skip_blanks.sbatch 1e-4 <seed>` | `random_skip_81291`, `random_skip_81292` | 36.9% |
| Uniform, skipping blanks | `sbatch code/step_selection/uniform_skip_blanks.sbatch 1e-4 <seed>` | `uniform_84391`, `uniform_84392` | 35.2% |
| Low-entropy, skipping blanks | `sbatch code/step_selection/low_entropy_skip_blanks.sbatch 1e-4 <seed>` | `low_skip_81645`, `low_skip_81646` | 28.7% |
| Random | `sbatch code/step_selection/random.sbatch 1e-4 <seed>` | `random_lr_80198`, `random_lr_81068` | 28.5% |
| No RL (warm-up) | `sbatch code/warmup/baseline.sbatch` | `baseline_79748` | 13.7% |

`baseline.sbatch` also scores the untrained model, so download that first:
`hf download dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1`.

Each job writes to a new folder, `results/<name>_<job id>/`. Final scores are the last `test` and `paper_test` lines of its
`log.jsonl`. Exact scores may differ a little between runs, because GPU math is not fully deterministic.

The saved `config.json` files say `runs/` where the folder is now `results/`, because we renamed it after training.

Without Slurm, run the `python code/common/train.py ...` command from the end of a `.sbatch` file, replacing `$1`, `${2:-0}` and
`$SLURM_JOB_ID`. For example, high-entropy with seed 0:

```bash
python code/common/train.py --model results/pilot2_79695/sft --task countdown --rule high_entropy --frac 0.25 \
  --lr 1e-4 --seed 0 --iters 120 --eval_every 20 --out results/my_run/high_entropy
```

### 3. Rebuild the tables and figures

No GPU needed, and it works on our saved runs without any training:

```bash
python figures/plots.py                             # rebuilds figures/
python code/failure_analysis/analyze_failures.py    # prints the tables in FAILURES.md; needs the dataset and egspo-dllm-rl
```

### 4. Score the paper's 8B checkpoints

Download the base model and the two Countdown adapters (about 17 GB), then submit the job:

```bash
hf download GSAI-ML/LLaDA-8B-Instruct --revision 08b83a6feb34df1a6011b80c3c00c7563e963b07
hf download fatemehdoudi97/egspo-llada-8b --revision d0a5fa17f61c0a70891be92b38bd30dd3ec651f0 \
  --include "countdown/*/adapter_*"
sbatch code/paper_checkpoints/eval_paper.sbatch   # writes results/paper_eval_<job id>/scores.json
```

The authors' scorer uses `tiktoken`, which downloads a file the first time it runs. If compute nodes are offline, run
`python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"` on a login node first, with
`TIKTOKEN_CACHE_DIR` set as in the job script.

## Reading a saved run

Each training run in `results/` contains:

- `config.json`: every setting
- `samples_<split>.json`: the final answer to every problem, with its score
- `log.jsonl`: one line per record. `eval` lines hold scores on a whole split, and `train` lines describe one iteration

| Field | Meaning |
|---|---|
| `solved` | Share of answers that are correct. This is the score we report |
| `formatted` | Share where an answer could be found in the text |
| `reward` | Average reward |
| `pad_frac_selected`, `pad_frac_all` | Share of blank steps, among the picked steps and among all steps |
| `entropy_selected`, `entropy_all` | How unsure the model was, on the picked steps and on all steps |
| `kl` | How far the model has drifted from the warm-up |
| `pairs` | (answer, step) pairs trained on. 768 is the most possible: 48 answers x 16 steps |
| `mean_step_selected` | Average position of the picked steps, from 0 to 63 |
| `ratio_dev`, `grad_norm`, `adv_std` | Training diagnostics: policy change, gradient size and spread of advantages |
| `sec_rollout`, `sec_iter` | Seconds spent sampling, and on the whole iteration |

The last line, `done`, gives the run time in hours and the peak GPU memory. Splits are `val`, `test` (ours) and `paper_test`.

## Data

| Split | Problems | Used for |
|---|---|---|
| Paper's test set | 256 | Main score. From the authors' repo (`countdown_cd3_test.jsonl`) |
| Our test split | 256 | Second test score |
| Validation | 256 | Tracking accuracy during training |
| Warm-up | 20,000 | Supervised warm-up only |
| RL training | The rest | RL prompts |

All but the first come from [Countdown-Tasks-3to4](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4), keeping
only problems with three numbers. We drop repeats and anything in the paper's test set, so no problem is in two splits. The
split is the same for every run. The warm-up on its own was scored on 1,024 validation and 1,024 test problems.

## Models

| Model | Role |
|---|---|
| [Qwen3-0.6B-diffusion-mdlm-v0.1](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1) | Starting point (0.6B parameters) |
| [p3-sft-warmup](https://huggingface.co/kz2907/p3-sft-warmup) | Our warm-up checkpoint. Every RL run starts here |
| [LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) with the [EGSPO adapters](https://huggingface.co/fatemehdoudi97/egspo-llada-8b) | The paper's models. We only score them |

## Hyperparameters

Every run saves its full settings in `config.json`. Between the main runs, only the step-selection rule and the seed change.

| RL (`code/common/train.py`) | |
|---|---|
| Learning rate | 1e-4 (also tried: 3e-5 and 3e-4) |
| Iterations | 120 |
| Batch | 6 problems x 8 attempts each |
| Optimizer updates per iteration | 4 |
| Steps trained on | Up to 16 of 64 (`--frac 0.25`) |
| Answer length | 128 tokens, in blocks of 32 |
| Temperature | 0.9 in training, greedy in evaluation |
| Reward | 1 if correct, 0.1 if wrong, 0 if there is no answer |
| KL penalty (`--beta`) / ratio clip (`--eps`) | 0.04 / 0.5 |
| LoRA | Rank 128, alpha 64, no dropout |
| Optimizer | AdamW, weight decay 0.1, gradient clip 0.2 |
| Seeds | 0 and 1 |

| Warm-up (`code/warmup/sft.py`) | |
|---|---|
| Learning rate / batch size | 2e-5 / 32 |
| Length | 1,500 steps. It stops early at 20% validation accuracy, but ours ended at 14.8% |
| Optimizer | AdamW, weight decay 0.01, gradient clip 1.0 |
| Seed | 0 |

## Compute

NYU HPC, one NVIDIA A100 per job, with 12 CPUs and 48 GB of RAM requested.

| | |
|---|---|
| One 120-iteration RL run | About 1.4 hours, 33 GB of GPU memory |
| All 13 RL runs and 2 baseline evaluations | 17.5 GPU-hours |

The total leaves out the warm-up, early pilots and scoring the paper's 8B models.

## Learning-rate runs

Before the main experiment, we tried other learning rates, all with seed 0. Percent of the paper's test set solved:

| Steps | Learning rate | Iterations | Solved | Our saved run | Command |
|---|---|---|---|---|---|
| High-entropy | 3e-5 | 80 | 22.3% | `he25_79957` | `sbatch code/learning_rate/high_entropy_3e-5.sbatch` |
| Random | 3e-5 | 80 | 19.1% | `random_79754` | `sbatch code/learning_rate/random_3e-5.sbatch` |
| High-entropy | 1e-4 | 120 | 40.6% | `lr_79958` | In the main experiment |
| Random | 1e-4 | 120 | 33.6% | `random_lr_80198` | In the main experiment |
| High-entropy | 3e-4 | 120 | 17.2% | `lr_79959` | `sbatch code/learning_rate/high_entropy_3e-4.sbatch` |

We used 1e-4 for the main experiment. It also scored best on validation: for high-entropy, 28.1%, vs. 20.7% at 3e-5 and
15.2% at 3e-4. The 3e-5 runs were shorter, so that comparison is not exact, and
we did not try random steps at 3e-4.

## Redo the warm-up

Only needed if you don't want to download our checkpoint. Needs a GPU:

```bash
hf download dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1
python code/warmup/sft.py --out results/pilot2_79695/sft
```

## Acknowledgments

- Prompts, Countdown test data and scoring helpers come from
  [egspo-dllm-rl](https://github.com/vishnutez/egspo-dllm-rl).
- `modeling_a2d_qwen3.py` is adapted from
  [dllm-hub](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1) (Apache-2.0).
- We used Claude Code to help write code and documentation.
