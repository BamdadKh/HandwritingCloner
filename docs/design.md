# Design

This is built, but only tried on synthetic data (see [next-steps.md](next-steps.md)). Details will change once real stroke data is available.

## Pipeline

```
problem or request
      |
      v
Solver (Claude Haiku 5.5 + similar worked examples)
      |  page description (JSON)
      v
Layout (positions, line wrapping, collision checks)
      |
      +-- text ----------> cursive pen model
      +-- math ----------> TeX positions + writer's symbols
      +-- shapes/arrows -> geometry + writer's wobble
      |
      v
Pressure and width model
      |
      v
Strokes -> preview image, or a reMarkable notebook
```

## Page description

What the solver produces and the renderer draws. Positions are fractions of page width and height, from the top left.

```json
{
  "items": [
    {"id": "t1", "type": "text", "at": [0.08, 0.10], "text": "Integrate by parts"},
    {"id": "m1", "type": "math", "at": [0.12, 0.18], "latex": "\\int x e^x dx = x e^x - e^x + C"},
    {"id": "b1", "type": "box", "around": "m1"},
    {"id": "t2", "type": "text", "at": [0.60, 0.40], "text": "u = x"},
    {"id": "a1", "type": "arrow", "from": "t2", "to": "m1", "curve": 0.2}
  ]
}
```

Other types: `line`, `circle`, `axes`, `curve`, `cross_out`.

An LLM is likely to be rough at exact positions. So the layout step, not the solver, settles final spacing and prevents overlaps.

## Stroke formats

| Stage | Per point |
|---|---|
| Raw from tablet | x, y, speed, direction, width, pressure |
| Pen model | dx, dy, pen up (even spacing, scaled to line height) |
| After pressure model | x, y, pressure, width, speed |

Raw files are kept untouched, and everything else is generated from them.

## Code layout

```
HandwritingCloner/
  docs/
  examples/     sample page description
  src/handwriting/
    ink/        read, write, resample, draw strokes
    data/       calibration sheets, line and symbol splitting, IAM-OnDB loader
    pen/        cursive model: train, sample
    pressure/   pressure and width model
    maths/      LaTeX parser, layout, symbols
    render/     page description and shapes
    solver/     example retrieval, claude -p calls, answer checking
    judge.py    blind test
  tests/
```

Data and checkpoints live outside the repository, in the folder named by `HANDWRITING_DATA` (default `~/handwriting-data`).

## Solver details

- Each worked problem is stored as: subject, topic, problem, the writer's solution, page image.
- Examples are picked by subject and topic first. Smarter search is added only if that picks badly.
- A short "how I solve things" note is kept and corrected by hand.
- The call has no tools and loads no CLAUDE.md or plugins.
- The math is checked with SymPy before being written out: identities at random points, answers by substitution, integrals by differentiating. A wrong step is sent back once; if it is still wrong, nothing is written. What cannot be read is listed as unchecked.
