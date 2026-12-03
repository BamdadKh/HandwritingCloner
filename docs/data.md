# Data

## Your reMarkable files

`rmscene` ([repo](https://github.com/ricklupton/rmscene), MIT) reads the version 6 `.rm` format. Each point has `x, y, speed, direction, width, pressure`. There is **no timestamp**; stroke order is what we have for time.

**Your tablet: reMarkable Paper Pure.**

Getting the files (found by web search, not yet tried on your tablet):

1. Connect by USB and turn on the USB web interface (Settings > General settings > Storage).
2. The tablet answers at `http://10.11.99.1`. `GET /download/{document id}/rmdoc` returns a notebook as a zip containing its `.rm` pages ([setup notes](https://github.com/SamMorrowDrums/remarkable-mcp/blob/main/docs/usb-web-setup.md), [guide](https://remarkable.guide/tech/usb-web-interface.html)).

Not using developer mode/SSH: it isn't needed for this, and on some reMarkable models turning it on erases the tablet.

Still to check: that `rmscene` parses this tablet's pages correctly.

## Public datasets

All are for non-commercial use, which fits a personal project. Selling anything built on them would need another look.

| Dataset | What it is | Use here | Terms |
|---|---|---|---|
| [IAM-OnDB](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database) | English whiteboard handwriting with text; about 220 writers | main pretraining | non-commercial research, **registration required (you do this)** |
| [DeepWriting](https://ait.ethz.ch/deepwriting) | 294 writers, split into characters; extends IAM-OnDB | segmentation help, extra pretraining | CC BY-NC-SA 4.0 plus extra conditions; IAM registration too |
| [BRUSH](https://github.com/brownvc/decoupled-style-descriptors) | 170 writers, 27,649 samples, character labels | extra pretraining | non-commercial research |
| [MathWriting](https://arxiv.org/html/2404.10690v2) | about 230k human-written and 400k synthetic expressions | only if we train a math model | CC BY-NC-SA 4.0 |

Mismatch to expect: much of this is whiteboard or other-device writing, mostly not on e-ink, and not all cursive. Filtering toward cursive samples may help.

## What you need to write

Calibration pages give free labels, because we choose the text. Amounts below are starting guesses; we add more if tests say so.

| Set | What | Starting amount |
|---|---|---|
| A. Cursive lines | copy given sentences, one per ruled line | 10 pages (about 200 lines), later up to 30-50 |
| B. Math symbols | digits, letters, Greek, operators, one per box, 5 or more times each | 3-5 pages |
| C. Shapes | arrows at many lengths and angles, boxes, circles, braces, axes, cross-outs | 2 pages |
| D. Worked problems | solve normally, as you really would | as many as you have |

Write at your normal speed. Careful "sample" handwriting teaches the model the wrong thing.

Sets A-C should include the pen and thickness you usually use. Pick one pen for version 1.

## Preparing it

1. Parse strokes and redraw them to confirm they match the tablet.
2. Split into lines by vertical position. Attach late dots and crosses to the line and word they overlap.
3. Match each line to its text.
4. Resample and scale to the common point format.
5. Set aside about 10% of lines that are never trained on.

Old notes: render each page, have Claude transcribe it, then you correct the transcript. This sends page images to Anthropic, so leave out anything private.
