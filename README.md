# HandwritingCloner

A program that writes in a particular person's cursive handwriting, including math, diagrams and arrows, and works problems the way that person does. The output is a preview image, and optionally a reMarkable notebook that has not been tried on a tablet.

**Status:** early. The code runs on synthetic data; no real handwriting has been used yet. Details are in [docs/next-steps.md](docs/next-steps.md).

## How it works

| Part | Approach |
|---|---|
| Cursive text | A small recurrent network (Graves, 2013) turns a line of text into pen strokes. It is pretrained on public handwriting, then fine-tuned on the target writer |
| Pressure and line width | A second, very small model trained only on the target writer's pages |
| Math | The writer's own symbols, placed by a typesetting layout |
| Diagrams and arrows | Code draws the shape, then adds the writer's kind of wobble |
| Solving problems and planning pages | Claude Haiku 5.5, shown the writer's worked examples. No training |

## Hardware

- Tablet: reMarkable Paper Pure
- Training: an NVIDIA RTX 3060 Ti (8 GB)

## Running it

Requires Python 3.12 or newer. Setup and tests:

```
python -m pip install -e ".[test]"
python -m pytest
```

Commands, as `python -m handwriting <command>`:

| Command | What it does |
|---|---|
| `sheets` | makes the calibration PDFs |
| `redraw` | redraws `.rm` or `.rmdoc` pages as images |
| `import-lines` | turns written sentence sheets into training samples |
| `import-symbols` | turns written symbol sheets into the writer's math symbols |
| `import-iam` | turns IAM-OnDB into training samples |
| `train-pen` | trains the pen model, or fine-tunes it with `--init` |
| `blind-test` | mixes real and generated lines on one sheet, with a key |
| `train-pressure` | trains the pressure and width model |
| `render` | renders a page description such as [examples/page.json](examples/page.json) |
| `solve` | solves a problem with Claude, checks the math and renders the page |

Each command lists its options with `--help`. Data, checkpoints and output go to `HANDWRITING_DATA` (default `~/handwriting-data`), outside the repository.

## Documentation

| File | Contents |
|---|---|
| [docs/design.md](docs/design.md) | How the parts fit together, page format, code layout |
| [docs/models.md](docs/models.md) | Which model does what, and what is built from scratch |
| [docs/data.md](docs/data.md) | Public datasets and the handwriting samples needed |
| [docs/build-plan.md](docs/build-plan.md) | Order of work, with a pass test for each phase |
| [docs/next-steps.md](docs/next-steps.md) | Current state and what comes next |
| [docs/sources.md](docs/sources.md) | What was checked, and what wasn't |
