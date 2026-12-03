# Status and next steps

Last updated 2026-12-03.

## State

All the code that could be written without real data is written. It is covered by tests that use synthetic data.

- Reading `.rm` pages and `.rmdoc` notebooks, resampling, preview images
- Calibration sheets, line splitting, symbol sheet import, IAM-OnDB loader
- Pen model: training, fine-tuning, sampling, blind test
- Pressure and width model, applied to text and math with `--pressure`
- Page renderer: text, math, lines, arrows, boxes, circles, axes, curves, cross-outs
- Math: LaTeX subset parser, TeX-style layout, symbols from the writer's samples, then the pen model, then built-in shapes
- Solver: example retrieval, `claude -p` calls, answer checking with SymPy
- Writing `.rmdoc` notebooks with `--rmdoc`

## Next: needed from you

In this order. Commands are `python -m handwriting <command>`.

1. **Three real notebooks** (normal writing, math, diagrams with arrows), copied over USB ([data.md](data.md)). Then `redraw notebook.rmdoc`. Pass test: the images look like the originals.
2. **IAM-OnDB** ([registration](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database), non-commercial research use). Then `import-iam` and `train-pen` on the training PC.
3. **Calibration sheets**: `sheets`, write on them, then `import-lines`, `import-symbols`, `train-pen --init`, `train-pressure` and `blind-test`.
4. **About 20 solved problems** as example files, to see where Haiku goes wrong.
5. **Try a generated notebook on the tablet**: `render examples/page.json --rmdoc test.rmdoc`.

Development setup on the laptop: `uv venv --python 3.12 .venv`, then `uv pip install --python .venv -e ".[test]" --extra-index-url https://download.pytorch.org/whl/cpu`. Tests: `.venv/Scripts/python -m pytest`.

On the training PC, PyTorch needs the CUDA build; the default Windows package is CPU only.

## Checked beyond the tests

- Pen model: trained on a made-up alphabet of three shapes, it learns to follow the text and writes most short words correctly, with occasional wrong letters and stray strokes. This says little about real cursive.
- Solver: run against Claude Haiku 5.5 on 13 made-up problems (algebra, calculus, mechanics, series, a matrix), with no worked examples. The first batch of 5 found one correct page wrongly rejected, since fixed. The second batch of 8 had no rejections. Nobody has checked these answers line by line.
- Math layout and the built-in glyphs: looked at in preview images.

## Not verified

- No real tablet file, IAM-OnDB file or handwriting has been used.
- Nothing has been trained on a GPU.
- No generated notebook has been opened on a tablet.

## Assumptions to check with real files

| Assumption | Where |
|---|---|
| `rmscene` reads this tablet's pages | `ink/rm.py` |
| Stroke width is in quarter pixels, pressure 0-255 | `ink/draw.py`, `ink/rm_write.py` |
| Tablet x is page x − 702, y is page y, same scale | `ink/rm_write.py`, `data/symbol_sheets.py` (`--x-offset`, `--scale`) |
| Annotating a sheet PDF gives coordinates that line up with the sheet | `data/symbol_sheets.py` |
| The `.content` and `.metadata` fields written are enough | `ink/rm_write.py`; compare with a real notebook |
| An `.rmdoc` can be put on the tablet at all (USB upload may take only PDF and EPUB) | not solved |

## Known limits

- **Answer checking** compares the page with itself and never sees the problem statement, so a miscopied question passes. Steps it cannot read are let through and listed by `solve`. Matrix arithmetic with a named matrix, inequalities, vectors and units are not checked. A wrong constant in an antiderivative is not noticed.
- **Math**: built-in symbols are upright print, not cursive. The writer's samples are fitted to standard boxes, which loses their own proportions. No line breaking.
- **Layout**: items that collide are moved down, which can push them off the page (a warning is printed).
- Shape wobble and overshoot are guesses until measured from the shape sheets. There is no code yet to measure them or to read those sheets.
- No check yet that generated lines are not copies of training lines.

## Decided

- The target writing is cursive. Output must vary naturally and cover math, diagrams and long arrows.
- Tablet: reMarkable Paper Pure.
- Training happens on a separate Windows PC with a 3060 Ti. The development laptop has Intel graphics only.
- Solver: Claude Haiku 5.5 through `claude -p` on a Claude Pro plan. Pro has no extra programmatic credit.
- The cursive model and pressure model are written for this project.
- Plans live as files in `docs/`.

## Open questions

- Which software version is the Paper Pure on?
- Which subjects are the problems?
- How many pages of existing notes are there?
