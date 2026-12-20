# Project 3 results

Updated December 18, 2026. See the [README](../README.md) for the question, the setup and how to run everything, and
[figures/](../figures) for the figures.

## Summary

- **High-entropy steps scored best:** 42.6% solved on average, vs. 28.5% for random steps.
- **Avoiding blank steps seems to explain part of that.** Random picking that skips blanks scored 36.9%, which closes
  about 60% of the gap.
- **Low-entropy steps scored 28.7%,** about the same as plain random even though they skip blanks, and training became unstable.
  So which non-blank steps you pick matters in both directions.
- **Evenly spaced (uniform) steps, skipping blanks, scored 35.2%,** close to random skipping blanks and below
  high-entropy.
- **The paper's released models scored within about 2 points of the paper's first version (v1),** but 8 to 11 points below
  the higher numbers in v2 and v3. The released checkpoints may be the v1 models; we have not confirmed this.

We ran only two seeds per method, so the comparisons between methods are evidence, not proof.

## 1. Which steps should we train on?

All runs use the 0.6B model, learning rate 1e-4 and 120 RL iterations, and train on up to 16 of the 64 steps.

Percent solved on the paper's 256 test problems:

| Steps | Seed 0 | Seed 1 | Average |
|---|---|---|---|
| High-entropy | 40.6% | 44.5% | **42.6%** |
| Random, skipping blanks | 35.5% | 38.3% | **36.9%** |
| Uniform, skipping blanks | 34.0% | 36.3% | **35.2%** |
| Random | 33.6% | 23.4% | **28.5%** |
| Low-entropy, skipping blanks | 33.2% | 24.2% | **28.7%** |

Percent solved on our own 256-problem test split:

| Steps | Seed 0 | Seed 1 | Average |
|---|---|---|---|
| High-entropy | 30.9% | 34.4% | **32.6%** |
| Random, skipping blanks | 28.9% | 32.8% | **30.9%** |
| Uniform, skipping blanks | 25.4% | 28.9% | **27.1%** |
| Random | 29.7% | 19.5% | **24.6%** |
| Low-entropy, skipping blanks | 25.4% | 18.4% | **21.9%** |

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

### The opposite control: low-entropy steps

If entropy didn't matter once blanks are skipped, picking the *most confident* non-blank steps should score about the
same as random. It scored 28.7%, 8.2 points below random with blanks skipped (0% blanks picked, same 768 pairs per
iteration). So the ranking is high-entropy > random > low-entropy. Random and low-entropy skipped blanks;
high-entropy did not, but only 7 to 10% of its picked steps were blank.

The logs suggest why. At the start, the picked steps' average entropy was 0.08 for low-entropy, 0.50 for random with
blanks skipped and 0.79 for high-entropy: low-entropy trains on steps the model is already almost sure of. The model's
average entropy over all steps then rose in both low-entropy runs and did not come back down:

| Steps | Iteration 1 | Iteration 61 | Iteration 101 |
|---|---|---|---|
| High-entropy (seed 0) | 0.20 | 1.19 | 0.24 |
| Random, skipping blanks (seed 0) | 0.20 | 0.44 | 0.20 |
| Low-entropy (seed 0) | 0.20 | 4.37 | 5.44 |
| Low-entropy (seed 1) | 0.21 | 3.91 | 4.81 |

Its drift from the starting model was also the largest (average KL 0.40 and 0.59, vs. 0.07 to 0.35 for the others).
This points to unstable training, but we have not tested that directly, for example with a stronger KL penalty or a
lower learning rate.

### Uniform steps, skipping blanks

Uniform picks evenly spaced steps among the non-blank ones and ignores entropy. The paper's uniform rule spaces them over
all steps, so this is not an exact copy of its baseline.

- **Against random skipping blanks:** 1.6 to 3.9 points lower, on both seeds and both test sets. With two seeds, that is
  too small to say uniform is worse.
- **Against high-entropy:** 7.4 points lower on the paper's test set and 5.5 lower on ours.
- **Training:** average KL was 0.11 and 0.07, the lowest of these methods. Seed 0 wobbled at the very end: in iteration
  120, only 40% of the training answers were correctly formatted. The final evaluations were still 98 to 99% formatted.

### How sure are we?

- Most of the gain from skipping blanks comes from seed 1, where plain random did badly. On seed 0 it was +2 points on
  the paper's test set and -1 point on ours.
- High-entropy's lead over skipping blanks is under 2 points on our own split, too small to be sure of.
- Low-entropy scored below random with blanks skipped on both seeds and both test sets (by 2.3 to 14.4 points). It is
  about level with plain random, which trains on blanks more than half the time.
- The amount of training was almost the same: the skip-blanks runs used about 767.5 of 768 training pairs per iteration.

## 2. The paper's released checkpoints

Scored with the authors' own evaluation script on the same 256 problems, with 128-token answers (job 81287):

| LLaDA-8B model | Paper v1 (March 2026) | Paper v2 and v3 (May, November 2026) | Ours |
|---|---|---|---|
| Original, no RL | 20.7% | 20.7% | 20.7% (53/256) |
| EGSPO (high-entropy steps) | 70.3% | 82.0% | 71.1% (182/256) |
| EGSPO-SA (the paper's full method) | 78.5% | 84.0% | 76.2% (195/256) |

The original model matches, and the ranking is the same as in the paper. The paper's Countdown scores for its trained
models went up between [v1](https://arxiv.org/html/2603.12554v1) and [v2](https://arxiv.org/html/2603.12554v2). Ours are
within about 2 points of v1 and 8 to 11 points below v2 and v3. The released checkpoints may be the ones behind v1, but we
have not confirmed this.

## Where the numbers come from

All folders are here in `results/`. Final scores are the iteration 120 `eval` lines in each `log.jsonl`.

| Result | Seed 0 | Seed 1 |
|---|---|---|
| High-entropy | `lr_79958` | `lr_81067` |
| Random, skipping blanks | `random_skip_81291` | `random_skip_81292` |
| Random | `random_lr_80198` | `random_lr_81068` |
| Low-entropy, skipping blanks | `low_skip_81645` | `low_skip_81646` |
| Uniform, skipping blanks | `uniform_84391` | `uniform_84392` |

The checkpoint scores are in `paper_eval_81287/scores.json`.
