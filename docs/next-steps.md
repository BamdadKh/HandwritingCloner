# Status and next steps

Last updated 2026-12-02.

## State

Built and covered by tests, using synthetic data only:

- Reading `.rm` pages and `.rmdoc` notebooks, resampling, preview images
- Calibration sheets, line splitting, IAM-OnDB loader
- Pen model: training, fine-tuning, sampling
- Pressure and width model
- Page renderer for lines, arrows, boxes, circles, axes, curves and cross-outs
- Solver interface: example retrieval, prompt, reply checking

Not built:

- Math layout (math is drawn as a placeholder)
- Using the pressure model's output in rendered pages
- Independent checking of solver answers
- reMarkable output

Checked beyond the tests: trained on a made-up alphabet of three shapes, the pen model learns to follow the text and writes most short words correctly, with occasional wrong letters and stray strokes. This says little about real cursive.

Not verified:

- No real tablet file, IAM-OnDB file or handwriting has been used.
- The solver has not been run against Claude.
- Nothing has been trained on a GPU.

## Decided

- The target writing is cursive. Output must vary naturally and cover math, diagrams and long arrows.
- Tablet: reMarkable Paper Pure. Writing back to it comes later.
- Training happens on a separate Windows PC with a 3060 Ti. The development laptop has Intel graphics only.
- Solver: Claude Haiku 5.5 through `claude -p` on a Claude Pro plan. Pro has no extra programmatic credit.
- The cursive model and pressure model are written for this project.
- Plans live as files in `docs/`.

## Next: real data

1. Three notebooks covering normal writing, math, and diagrams with arrows, copied over USB ([data.md](data.md)). Pass test: redrawn pages look like the originals.
2. IAM-OnDB ([registration](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database), non-commercial research use), then pretraining on the 3060 Ti.
3. Written calibration sheets, then fine-tuning.
4. About 20 already-solved problems to test Haiku against.

On the training PC, PyTorch needs the CUDA build; the default Windows package is CPU only.

## Open questions

- Which software version is the Paper Pure on?
- Which subjects are the problems?
- How many pages of existing notes are there?
