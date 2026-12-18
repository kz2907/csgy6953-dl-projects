# Report outline

Due December 22, 2026, 11:59pm, as a PDF on Brightspace (one upload per team). **8 pages maximum, including figures,
tables and citations.** An appendix is allowed, but every important finding must be in the main report.
Numbers come from [RESULTS.md](RESULTS.md) and [FAILURES.md](FAILURES.md).

**Working title:** Which denoising steps should we train on? Testing entropy-based step selection on a small diffusion
language model

**Page 1 must have:** both names and the GitHub link.

## 1. Introduction (~0.75 page)

- RL on all 64 steps is expensive, so the paper trains only on high-entropy steps
- Our question: does that still beat random at 0.6B, and if so, is it only because it avoids blank steps?
- Our starting hypothesis (TODO: agree on what we expected)
- Preview: high-entropy scored best, and avoiding blanks seems to explain part of it

## 2. Prior work (~0.75 page)

- How diffusion language models write an answer (LLaDA, MDLM)
- RL for these models (GRPO, d1), and the paper's method (EGSPO, EGSPO-SA)
- What the paper tested: high-entropy vs. uniform and random. It has no low-entropy or skip-blanks experiment

## 3. Method (~1.25 pages)

- Countdown task, reward, 0.6B model, warm-up
- Baseline: random steps
- The paper's rule: high-entropy steps
- Our controls: random skipping blanks, low-entropy skipping blanks
- Uniform skipping blanks: see [TO FILL IN] in section 4
- Settings: learning rate 1e-4, 120 iterations, up to 16 of 64 steps, two seeds, one A100
- Evaluation: separate train, validation and test splits, plus the paper's 256 test problems
- Fairness: same model, prompts per seed, iterations and nearly the same number of training pairs

## 4. Results (~2 pages)

- **Paper's checkpoints:** the base model matches. The trained models are within about 2 points of the paper's v1, but 8 to 11
  below v2 and v3
- **Main comparison,** percent solved, average of two seeds:

  | Steps | Paper's test set | Our test split |
  |---|---|---|
  | High-entropy | 42.6% | 32.6% |
  | Random, skipping blanks | 36.9% | 30.9% |
  | Low-entropy, skipping blanks | 28.7% | 21.9% |
  | Random | 28.5% | 24.6% |
  | Uniform, skipping blanks | [TO FILL IN] | [TO FILL IN] |

- **Investigation 1, blanks:** 57 to 58% of random's steps were blank. Skipping them closes about 60% of the gap
- **Investigation 2, low-entropy:** worse than random with blanks skipped, on both seeds and both test sets
- **Learning rate:** 3e-5, 1e-4 and 3e-4 for high-entropy (one line; table in the appendix)
- **Figures** (on Pippa's branch, `stepsel/figures/`): learning curves, final scores by seed

### [TO FILL IN] Pippa's experiments

**Uniform steps, skipping blanks** (code is on `project3-uniform-lowentropy`; no results pushed as of December 18)

- What it tests: do evenly spaced non-blank steps do as well as random or high-entropy ones?
- Difference from the paper: its uniform rule covers all steps, ours only the non-blank ones
- Settings: [TO FILL IN: confirm learning rate 1e-4, 120 iterations, seeds 0 and 1]
- Paper's test set: seed 0 [TO FILL IN], seed 1 [TO FILL IN], average [TO FILL IN]
- Our test split: seed 0 [TO FILL IN], seed 1 [TO FILL IN], average [TO FILL IN]
- What we learned: [TO FILL IN]

**Any other experiments:** [TO FILL IN, or delete]

If there are no results in time, delete this section and the uniform lines in the method and the table above, and list uniform
under next steps.

## 5. What goes wrong (~1 page)

- **One shortcut:** add two numbers, subtract the third. The eight runs solved 1 of 216 attempts at problems needing × or ÷ on the
  paper's test set. Not just guessing: high-entropy subtracts the right number 60 to 63% of the time, vs. about 33% by chance
- **Why our test split scores lower:** 29% of its problems need × or ÷, vs. 11% of the paper's
- **False arithmetic:** example output `(83-75)+18=10` (really 26)
- **Format collapse:** validation fell to 2.7% at iteration 60 because outputs stopped ending, then recovered.
  High-entropy had the fewest collapses, low-entropy the most
- One table of error types, and one small plot of the collapse (to make)

## 6. Discussion and limitations (~0.75 page)

- Did the results match our hypothesis? Did we reproduce the paper? High-entropy beat random here too, at a small scale
- High-entropy's lead over skipping blanks is under 2 points on our own split, so whether entropy adds more is still open
- High-entropy did not skip blanks (7 to 10% of its steps were blank), so that comparison is not perfectly matched
- Two seeds, one task, one small model
- Learning rate was tuned mainly on high-entropy: 3e-4 was never tried with random
- The released checkpoints may be the paper's v1 models; not confirmed
- Lessons learned (TODO)

## 7. Next steps (~0.25 page)

Untested ideas, one per failure. Details are in [FAILURES.md](FAILURES.md#next-steps).

- Only uses + and -: more × and ÷ examples in the warm-up and in RL
- False arithmetic: penalize false lines in the reasoning (first choice)
- Format collapse: lower the learning rate over time, or a stronger KL penalty
- Cleaner comparison: high-entropy with blanks skipped, and more seeds

## 8. Conclusion (~0.25 page)

- High-entropy did best, but a simple rule, avoiding blanks, seems to capture much of the benefit
- RL improved a narrow shortcut, not Countdown in general

## Contributions and acknowledgments (~0.25 page)

- What each person did (TODO: both write their own)
- Authors' code (egspo-dllm-rl), dllm-hub model code, and Claude Code

## References (~0.5 page)

Counts toward the 8 pages.

## Appendix (outside the 8 pages)

- All runs, including the learning-rate runs
- Full failure tables and formatting collapses by iteration
- Hyperparameters

## Before submitting

- [ ] Merge the plots and any uniform results into `project3`
- [ ] Push `FAILURES.md`, `analyze_failures.py` and the `RESULTS.md` fixes
- [ ] Check that course staff can open the repo and that the final work is on the branch they will see
- [ ] Check that the README's steps still work
