# What goes wrong

From the saved logs and samples; no new training. Regenerate the tables with `python code/failure_analysis/analyze_failures.py`.
"No-blank" means blank steps were skipped. Main runs only: learning rate 1e-4, 120 iterations, seeds 0 and 1.

## Summary

1. **The trained models only learned to add and subtract.** On the paper's test set, the ten runs solved 1 of 270
   attempts at problems that need × or ÷.
2. **Wrong answers come with false arithmetic.** The model writes an equation and states that it equals the target when it doesn't.
3. **The drop to 2.7% was a formatting failure.** The model stopped ending its answers, then recovered within a few iterations.
4. **High-entropy had the fewest formatting collapses during training,** and low-entropy had the most.

## 1. One pattern: subtract one number

In high-entropy seed 0, 184 of 256 answers have exactly the form `(a-b)+c`. Seed 1 splits between `a-(b-c)` (126) and
`a+(b-c)` (108). These are the same idea: add two numbers and subtract the third.

This pays off because of the problems themselves:

| Test set | Solvable with + and - only | Solvable by subtracting one number | Score from subtracting one at random |
|---|---|---|---|
| Paper's | 89.5% | 73.8% | 25.4% |
| Ours | 70.7% | 55.1% | 18.4% |

**The model is not just guessing.** When the pattern can work and the model uses it, it should pick the right number to
subtract about a third of the time by chance. On the paper's test set:

| Run | Picks the right number (seed 0 / seed 1) | Problems needing × or ÷ solved (of 27) |
|---|---|---|
| Warm-up | 28% | 2 |
| High-entropy | 60% / 63% | 0 / 0 |
| Random, no-blank | 57% / 60% | 0 / 0 |
| Uniform, no-blank | 47% / 51% | 0 / 0 |
| Random | 46% / 40% | 0 / 0 |
| Low-entropy, no-blank | 57% / 47% | 0 / 1 |

The warm-up already rarely solved × and ÷ problems, so RL did not remove a working skill. It improved the part that was
already paying off.

**This explains why high-entropy scores higher on the paper's test set than on ours** (42.6% vs. 32.6%). Ours has more
problems that need × or ÷. On problems where + and - are enough, the scores are close: 45% and 50% on the paper's set, 43% and
48% on ours.

**High-entropy and random no-blank pick the right number about equally often.** Much of high-entropy's lead over it comes from
using the pattern on more of the problems where it works (169 and 171, vs. 157 and 141). With two seeds, this is a hint only.

## 2. False arithmetic

Wrong answers on the paper's test set, out of 256:

| Run | Wrong value | Wrong numbers | Broken equation | No answer |
|---|---|---|---|---|
| Warm-up | 142 | 77 | 1 | 1 |
| High-entropy (seed 0 / 1) | 122 / 121 | 14 / 16 | 7 / 1 | 9 / 4 |
| Random, no-blank | 135 / 132 | 27 / 5 | 1 / 1 | 2 / 20 |
| Uniform, no-blank | 161 / 149 | 3 / 4 | 0 / 0 | 5 / 10 |
| Random | 152 / 155 | 8 / 25 | 5 / 3 | 5 / 13 |
| Low-entropy, no-blank | 153 / 115 | 16 / 71 | 1 / 5 | 1 / 3 |

Most runs learned to use the given numbers once each. What remains is mostly valid equations with the wrong value, and the
model nearly always claims they are right. In high-entropy, all 229 wrong-value answers that repeat the last line of the
reasoning claim to hit the target. For example, with target 10 (high-entropy, seed 0):

```
(83-75)+18=10      (really 26)
```

The warm-up does this too (136 of 140), so RL did not cause it. The reward checks only the final equation, so nothing
directly penalizes a false line in the reasoning.

## 3. The drop to 2.7%

High-entropy, seed 0, validation at iteration 60: only 14.8% of outputs contained an answer at all.

| Iteration | Samples with an answer | Blank steps | Entropy, all steps | KL from the warm-up |
|---|---|---|---|---|
| 46 | 100% | 56% | 0.25 | 0.03 |
| 55 | 94% | 36% | 0.54 | 0.27 |
| 58 | 83% | 23% | 0.72 | 0.78 |
| 60 | 38% | 11% | 1.04 | 0.95 |
| 61 | 21% | 14% | 1.19 | 1.21 |
| 63 | 94% | 43% | 0.61 | 0.39 |
| 67 | 94% | 61% | 0.30 | 0.13 |

Blank steps come after the model ends its answer. Their fall means the outputs kept getting longer, until most ran out of
room (128 tokens) before giving an answer. The warning signs appear about five iterations before the crash.

**What we can't tell:** what triggered it, or what the outputs looked like. `train.py` overwrites `samples_val.json` at each
evaluation, so the iteration-60 samples are gone.

## 4. Formatting collapses in every run

Iterations (of 120) where under 70% of training samples had an answer. These samples use temperature 0.9, so they are noisier
than the final scores.

| Steps | Seed 0 | Seed 1 |
|---|---|---|
| High-entropy | 4 | 2 |
| Uniform, no-blank | 5 | 4 |
| Random | 6 | 9 |
| Random, no-blank | 12 | 10 |
| Low-entropy, no-blank | 19 | 23 |

- All 4 in high-entropy seed 0 are the run-on failure above. In the other runs, most are not: blank steps stay above 40%
  while entropy is often high, so the model ends its output but without a readable answer.
- High-entropy has the fewest. One possible reason is that its steps include the uncertain ones where formatting starts to slip, so training
  corrects them. We have not tested this.
- Skipping blanks did not reduce collapses: random no-blank had more than plain random.

## Limits

- Two seeds per method, and one prompt format.
- Sections 1 and 2 describe final models only. We have no samples from the middle of training.

## Next steps

None of these are tested, and the causes are our best guesses.

| Failure | Likely cause | Experiment |
|---|---|---|
| Only uses + and - | RL compares 8 attempts per problem. If all 8 get the same reward, every advantage is zero, so the problem adds nothing to the policy-gradient term. The warm-up rarely solves × or ÷ problems, so this probably happens often. | Add more × and ÷ examples to the warm-up, then sample more of those problems in RL. Also try more attempts per problem. |
| False arithmetic | The reward is 1 for correct, 0.1 for wrong and 0 for no answer. A false line of reasoning costs nothing. | Subtract a small penalty for each false `expression = value` line. Count only lines that use the given numbers, so trivial lines like `1=1` earn nothing. |
| Format collapse | The model may drift too far from the warm-up: KL rose from 0.03 to 1.2 in the iteration-60 collapse. This could be a symptom instead. | Lower the learning rate over time, raise the KL penalty (`--beta`, now 0.04), or skip updates when KL spikes. |

**First choice: the arithmetic penalty.** It targets the most common error and needs only a small reward change in `tasks.py`.
Two high-entropy seeds would take about 3 GPU-hours. Compare them with the current high-entropy runs on accuracy and on
how often the reasoning is false.

Also useful:

- Save samples at every evaluation, so the next collapse can be read.
- Report scores separately for problems that need × or ÷.
- Run high-entropy with blanks skipped, so it is set up exactly like the other no-blank runs.
- Add more seeds.
