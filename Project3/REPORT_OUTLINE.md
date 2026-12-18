# Report outline (very rough)

Due December 22, 2026. 8 pages maximum. Numbers come from [RESULTS.md](RESULTS.md).

**Working title:** Which denoising steps should we train on? Testing entropy-based step selection on a small diffusion
language model

## 1. Introduction (~0.75 page)

- RL on all 64 steps is expensive, so the paper trains only on high-entropy steps
- Our question: does that still beat random at 0.6B, and if so, why?
- Preview: high-entropy scored best, but avoiding blanks seems to explain part of it

## 2. Background (~1 page)

- How diffusion language models write an answer
- RL for these models, and the paper's method (EGSPO)

## 3. Method (~1.5 pages)

- Countdown task, reward, 0.6B model, warm-up
- The three rules: high-entropy, random, random skipping blanks
- Settings: learning rate 1e-4, 120 iterations, 16 of 64 steps, two seeds

## 4. Results (~2.5 pages)

- Paper's checkpoints: the base model matches, the trained models score 8 to 11 points lower
- Main comparison: 42.6% / 36.9% / 28.5%, plus our own test split
- Blank share of the picked steps, and what skipping them changes
- Figures (to make): learning curves, final scores by seed, blank share

## 5. What goes wrong (~0.75 page)

Still needs analysis.

- The repeated `(a-b)+c` pattern
- Validation falling to 2.7% mid-run, then recovering

## 6. Limitations (~0.5 page)

- Two seeds, one task, one small model
- High-entropy's lead over skipping blanks is under 2 points on our own test split
- Learning rate was tuned mainly on high-entropy: 3e-4 was never tried with random
- Unexplained gap to the paper's published scores

## 7. Conclusion (~0.25 page)

- Avoiding blanks is a simple rule that seems to capture much of the benefit
- Whether entropy adds more is still open

## To check

- Do references and the AI-use note count toward the 8 pages?
