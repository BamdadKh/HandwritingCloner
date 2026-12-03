# Status and next steps

Last updated 2026-12-02.

## State

- Done: research and planning (these docs).
- Not done: no code, no project software installed, nothing tested, no data collected.

## Decided

- The target writing is cursive. Output must vary naturally and cover math, diagrams and long arrows.
- Tablet: reMarkable Paper Pure. Writing back to it comes later.
- Training happens on a separate Windows PC with a 3060 Ti. The development laptop has Intel graphics only.
- Solver: Claude Haiku 5.5 through `claude -p` on a Claude Pro plan. Pro has no extra programmatic credit.
- The cursive model and pressure model are written for this project.
- Plans live as files in `docs/`.

## Next: stroke data from the tablet

Needed: three notebooks covering normal writing, math, and diagrams with arrows. They are copied over USB ([data.md](data.md)), parsed with `rmscene` and redrawn.

Pass test: redrawn pages look like the originals.

## Work that doesn't need the tablet

- Register for [IAM-OnDB](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database) (non-commercial research use).
- Update the NVIDIA driver on the training PC and confirm `nvidia-smi` shows the card.
- Collect about 20 already-solved problems to test Haiku against.
- Write the calibration sentences and symbol sheets ([data.md](data.md), sets A-C).
- Run the synthesis toolkit smoke test ([build-plan.md](build-plan.md), phase 2).
- Build the page description renderer for shapes and arrows (phase 7).

## Open questions

- Which software version is the Paper Pure on?
- Which subjects are the problems?
- How many pages of existing notes are there?
