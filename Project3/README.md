# Project 3: Which denoising steps should RL train on?

**Work in progress.** We fine-tune a small diffusion language model with RL on Countdown (combine three
numbers to reach a target). The model writes each answer in 64 denoising steps, and RL updates only 16 (25%)
of them. We ask whether choosing the highest-entropy steps beats choosing steps at random.

## Results so far

Percent of problems solved on the paper's 256-problem test set, one seed per run:

| Run | Learning rate | RL iterations | Solved |
|---|---|---|---|
| Before any training | - | 0 | 0.0% |
| Supervised warm-up (start of every RL run) | - | 0 | 13.7% |
| Random steps | 3e-5 | 80 | 19.1% |
| High-entropy steps | 3e-5 | 80 | 22.3% |
| High-entropy steps | 1e-4 | 120 | 40.6% |
| High-entropy steps | 3e-4 | 120 | 17.2% |

Random steps at 1e-4 have not finished yet, so these results do not show which rule is better. In the 40.6%
run, 186 of 256 answers have the form `(a-b)+c`, and validation accuracy dropped to 2.7% partway through training.

## Experiment checklist

All experiments use Countdown. RL runs train on 25% of the steps, starting from the warm-up model.

**Done**
- [x] Evaluate the untrained model: 0.0% (`baseline.sbatch`)
- [x] Supervised warm-up (`sft.py`) and evaluation: 13.7% (`baseline.sbatch`)
- [x] Random steps, lr 3e-5, seed 0: 19.1% (`random.sbatch`)
- [x] High-entropy steps, lr 3e-5, seed 0: 22.3% (`he25.sbatch`)
- [x] High-entropy steps, lr 1e-4, seed 0: 40.6% (`lr.sbatch`)
- [x] High-entropy steps, lr 3e-4, seed 0: 17.2% (`lr.sbatch`)

**Running**
- [ ] Random steps, lr 1e-4, seed 0 (`random_lr.sbatch`)

**To do**
- [ ] High-entropy steps, lr 1e-4, seed 1
- [ ] Random steps, lr 1e-4, seed 1
- [ ] Extension (proposed): random steps that skip padding, lr 1e-4, seeds 0 and 1 (`--exclude_padding`)
- [ ] Plot learning curves and final scores
- [ ] Analyze failures: repeated answer patterns and unstable training

## Files (`stepsel/`)

- `train.py`: RL training and evaluation
- `sft.py`: supervised warm-up
- `diffusion.py`: sampling and step selection
- `tasks.py`: data splits, prompts and scoring
- `modeling_a2d_qwen3.py`: model code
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

Training ran on one A100. A 120-iteration run takes about 1.5 hours and 33 GB of GPU memory.

## Acknowledgments

- Prompts, Countdown test data and scoring helpers come from
  [egspo-dllm-rl](https://github.com/vishnutez/egspo-dllm-rl).
- `modeling_a2d_qwen3.py` is adapted from
  [dllm-hub](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1) (Apache-2.0).
- We used Claude Code to help write code and documentation.
