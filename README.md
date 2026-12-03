# HandwritingCloner

A program that writes in a particular person's cursive handwriting, including math, diagrams and arrows, and works problems the way that person does. The first output is a preview image. Writing to a reMarkable tablet is planned for later.

**Status:** planning. There is no code yet.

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

## Documentation

| File | Contents |
|---|---|
| [docs/design.md](docs/design.md) | How the parts fit together, page format, code layout |
| [docs/models.md](docs/models.md) | Which model does what, and what is built from scratch |
| [docs/data.md](docs/data.md) | Public datasets and the handwriting samples needed |
| [docs/build-plan.md](docs/build-plan.md) | Order of work, with a pass test for each phase |
| [docs/next-steps.md](docs/next-steps.md) | Current state and what comes next |
| [docs/sources.md](docs/sources.md) | What was checked, and what wasn't |
