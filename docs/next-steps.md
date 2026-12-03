# Status and next steps

Last updated 2026-12-03.

## State

Built and covered by tests, using synthetic data only:

- Reading `.rm` pages and `.rmdoc` notebooks, resampling, preview images
- Calibration sheets, line splitting, IAM-OnDB loader
- Pen model: training, fine-tuning, sampling
- Pressure and width model
- Page renderer for lines, arrows, boxes, circles, axes, curves and cross-outs
- Solver interface: example retrieval, prompt, reply checking

Started, not yet tested or used:

- `maths/parse.py`: parses the LaTeX subset solutions use (scripts, fractions, roots, `\left...\right`, matrices and `cases`, Greek, operators, function names, `\text`) into a tree. It has been run by hand on a few expressions, with no tests yet. Known bug: `\text{...}` drops spaces.

Not built:

- Math layout (math is still drawn as a placeholder)
- Using the pressure model's output in rendered pages
- Independent checking of solver answers
- reMarkable output

## Next: code that needs no data

Work in progress, in this order:

1. **Math layout** (`maths/layout.py`, `maths/symbols.py`): turn the parse tree into boxes, TeX style, in em units with the baseline at y = 0. Scripts at 0.7 size, fractions with a bar on the math axis, stretched brackets, matrices and limits under sums. Each symbol comes from the writer's own samples where they exist, then from the pen model for letters and digits, then from built-in strokes for operators and brackets. Symbols are fitted to a box by class (tall, small, descender, operator, bracket), with slight random variation. `render_page` draws math items with it, at a larger em than text.
2. **Symbol sheet import** (`import-symbols`): split set B pages into the 5 × 12 grid cells from `calibration.grid_pages` and store each cell's strokes under its symbol. How tablet coordinates line up with the PDF sheet is not known yet (x may be centred on 0).
3. **Pressure in rendered pages**: an optional `Presser` passed to `render_page` and a `--pressure` option, applied to text and math. Width from the model is already in line heights, so placing it on the page scales it correctly. The `Presser` docstring is wrong about this and should be fixed.
4. **Answer checking** (`solver/check.py`, adds SymPy): convert the parse tree to SymPy. Treat `a = b` as an identity to check when it holds at random points or contains an integral or limit, as an answer when the left side is one symbol, and otherwise as an equation. Check answers by substituting them into the equations. Integrals are checked by differentiating, ignoring `+ C`. `solve` retries with the failed step and raises if it still fails.
5. **reMarkable output** (`ink/rm_write.py`): write v6 `.rm` pages with rmscene's block writer (author, migration, page info, root and layer groups, then one line block per stroke), and pack them as `.rmdoc` with `.content` and `.metadata`. Test it by reading the file back with `read_page`. Assumed, not checked on the tablet: x = page x − 702, pressure × 255, ballpoint pen. Uploading by USB may only accept PDF and EPUB.

Development setup on the laptop: `uv venv --python 3.12 .venv`, then `uv pip install --python .venv -e ".[test]" --extra-index-url https://download.pytorch.org/whl/cpu`. Tests: `.venv/Scripts/python -m pytest`.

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
