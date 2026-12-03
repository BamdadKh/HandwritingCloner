# Where we are and what's next

Last updated 2026-12-02. Start here when picking this up again.

## State

- Done: research and planning (these docs).
- Not done: no code, no software installed for the project, nothing tested, no data collected.

## Decided

- Your writing is cursive. Output must vary naturally and cover math, diagrams and long arrows.
- Tablet: reMarkable Paper Pure. Writing back to it comes later.
- Training on a separate Windows PC with a 3060 Ti. The laptop has Intel graphics only.
- Solver: Claude Haiku 5.5 through `claude -p` on your Pro plan. Pro has no extra programmatic credit.
- Cursive model and pressure model are our own code.
- Plans live as files in `docs/`.

## Next: get your strokes (when you have the tablet)

1. Plug the Paper Pure into the laptop by USB.
2. Turn on the USB web interface (Settings > General settings > Storage).
3. Pick three notebooks: normal writing, math, and diagrams with arrows.
4. Tell Claude their names. Claude downloads copies, parses them with `rmscene` and redraws them.

The pass test: redrawn pages look like the originals.

## Things you can do without the tablet connected

- Register for [IAM-OnDB](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database) (non-commercial research use; read the terms to be sure your use fits).
- On the 3060 Ti PC: update the NVIDIA driver and check that `nvidia-smi` shows the card.
- Collect about 20 problems you've already solved, to test Haiku against.

## Things Claude can do without the tablet

- Write the calibration sentences and symbol sheets ([data.md](data.md), sets A-C).
- Run the synthesis toolkit smoke test ([build-plan.md](build-plan.md), phase 2).
- Build the page description renderer for shapes and arrows (phase 7).

## Still to answer

- Paper Pure software version?
- Which subjects are the problems?
- How many pages of existing notes?
## Leftover

An empty Claude Doc was created by mistake: https://claude.ai/artifact/Dogkn3gNDa5k7T3ztiVuRL. It can be deleted.
