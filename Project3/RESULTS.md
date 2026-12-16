# Project 3 results

Updated December 16, 2026. See the [README](README.md) for the question, the setup and how to run everything.

## Summary

- **High-entropy steps scored best:** 42.6% solved on average, vs. 28.5% for random steps.
- **Avoiding blank steps seems to explain part of that.** Random picking that skips blanks scored 36.9%, which closes
  about 60% of the gap.
- **The paper's trained models scored 8 to 11 points below the published numbers** when we ran them. We don't know why yet.

We ran only two seeds per method, so the comparisons between methods are evidence, not proof.

## 1. Which steps should we train on?

All runs use the 0.6B model, learning rate 1e-4 and 120 RL iterations, and train on up to 16 of the 64 steps.

Percent solved on the paper's 256 test problems:

| Steps | Seed 0 | Seed 1 | Average |
|---|---|---|---|
| High-entropy | 40.6% | 44.5% | **42.6%** |
| Random, skipping blanks | 35.5% | 38.3% | **36.9%** |
| Random | 33.6% | 23.4% | **28.5%** |

Percent solved on our own 256-problem test split:

| Steps | Seed 0 | Seed 1 | Average |
|---|---|---|---|
| High-entropy | 30.9% | 34.4% | **32.6%** |
| Random, skipping blanks | 28.9% | 32.8% | **30.9%** |
| Random | 29.7% | 19.5% | **24.6%** |

For reference, the warm-up model that every run starts from solves 13.7% of the paper's test problems.

### Why we tested skipping blanks

Once the equation is written, the remaining steps only write blanks (padding). Random picking often trains on those
steps, and high-entropy rarely does. So high-entropy could win because unsure steps are better to learn from, or only
because it wastes less training on blanks. Picking randomly among the non-blank steps separates the two:

| Steps | Blank share of picked steps (seed 0 / seed 1) | Prefers unsure steps? | Solved |
|---|---|---|---|
| Random | 57% / 58% | No | 28.5% |
| Random, skipping blanks | 0% / 0% | No | 36.9% |
| High-entropy | 10% / 7% | Yes | 42.6% |

- **Random to skipping blanks (+8.4 points):** the gain from avoiding blanks.
- **Skipping blanks to high-entropy (+5.7 points):** what is left, which may come from preferring unsure steps.

### How sure are we?

- Most of the gain from skipping blanks comes from seed 1, where plain random did badly. On seed 0 it was +2 points on
  the paper's test set and -1 point on ours.
- High-entropy's lead over skipping blanks is under 2 points on our own split, too small to be sure of.
- The amount of training was almost the same: the skip-blanks runs used about 767.5 of 768 training pairs per iteration.

## 2. The paper's released checkpoints

Scored with the authors' own evaluation script on the same 256 problems, with 128-token answers (job 81287):

| LLaDA-8B model | Paper | Ours |
|---|---|---|
| Original, no RL | 20.7% | 20.7% (53/256) |
| EGSPO (high-entropy steps) | 82.0% | 71.1% (182/256) |
| EGSPO-SA (the paper's full method) | 84.0% | 76.2% (195/256) |

The original model matches, and the ranking is the same as in the paper. Both trained models score lower than
published. The released checkpoints or evaluation settings may differ from the ones behind the paper's numbers, but we
have not checked this.

## Where the numbers come from

All folders are in `stepsel/runs/`. Final scores are the iteration 120 `eval` lines in each `log.jsonl`.

| Result | Seed 0 | Seed 1 |
|---|---|---|
| High-entropy | `lr_79958` | `lr_81067` |
| Random, skipping blanks | `random_skip_81291` | `random_skip_81292` |
| Random | `random_lr_80198` | `random_lr_81068` |

The checkpoint scores are in `paper_eval_81287/scores.json`.
