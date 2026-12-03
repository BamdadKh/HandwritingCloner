# Build order

Each phase ends with a test. Don't move on until it passes.

| # | Phase | Done when |
|---|---|---|
| 0 | Set up the training PC: NVIDIA driver, Python 3.12 environment, PyTorch with CUDA | PyTorch reports the 3060 Ti |
| 1 | Read and redraw `.rm` files | redrawn pages look the same as the originals |
| 2 | Smoke test the existing synthesis toolkit | it writes a readable English line |
| 3 | Calibration pages (sets A-C) and preparation tools | every line is matched to its text; spot checks are correct |
| 4 | Our pen model, pretrained on public data | held-out public lines come out readable |
| 5 | Fine-tune on your cursive | you can read it, and have trouble telling it from your real lines |
| 6 | Pressure and width model | side-by-side renders look like your pen |
| 7 | Page format and renderer, including arrows and diagrams | a hand-made page description renders convincingly |
| 8 | Math layout with your symbols | fractions, exponents, integrals and matrices read correctly |
| 9 | Solver: your examples in, page description out | answers are correct and read like your work on problems it hasn't seen |
| 10 | reMarkable output | separate plan, later |

Phases 7 and 8 don't depend on the model training, so they can start early.

## How we judge "looks like me"

- **Blind test:** mix real and generated lines and guess which is which. Near 50% correct is the target.
- **Legibility:** generated text should say what was asked, with no dropped or garbled letters.
- **Copying check:** compare output with training lines, so it isn't just replaying them.

## Main risks

| Risk | What we do |
|---|---|
| Fine-tuning on little data gives mushy or generic writing | more calibration lines; freeze early layers; word-reuse fallback |
| The model skips or repeats letters in long lines | generate shorter chunks and join them; check and resample |
| Cursive differs too much from the public data | favour cursive samples in pretraining; collect more of yours |
| Dots and crosses land wrong | check the data preparation first, since this is likely where it starts |
| Solver gets a problem wrong in convincing handwriting | check answers before using them |

If any output is for graded work, check what the course allows.

## Next step

Phase 1. Needed from you: three notebooks' raw files (normal writing, math, a page with diagrams and arrows).
