# Data

## reMarkable files

`rmscene` ([repo](https://github.com/ricklupton/rmscene), MIT) reads the version 6 `.rm` format. Each point has `x, y, speed, direction, width, pressure`. There is **no timestamp**; stroke order is the only record of time.

**Tablet: reMarkable Paper Pure.**

Getting the files (found by web search, not yet tried on this tablet):

1. Connect by USB and turn on the USB web interface (Settings > General settings > Storage).
2. The tablet answers at `http://10.11.99.1`. `GET /download/{document id}/rmdoc` returns a notebook as a zip containing its `.rm` pages ([setup notes](https://github.com/SamMorrowDrums/remarkable-mcp/blob/main/docs/usb-web-setup.md), [guide](https://remarkable.guide/tech/usb-web-interface.html)).

Developer mode/SSH is not used: it isn't needed for this, and on some reMarkable models turning it on erases the tablet.

Still to check: that `rmscene` parses this tablet's pages correctly.

## Public datasets

All are for non-commercial use, which fits a personal project. Selling anything built on them would need another look.

| Dataset | What it is | Use here | Terms |
|---|---|---|---|
| [IAM-OnDB](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database) | English whiteboard handwriting with text; about 220 writers | main pretraining | non-commercial research, **registration required** |
| [DeepWriting](https://ait.ethz.ch/deepwriting) | 294 writers, split into characters; extends IAM-OnDB | segmentation help, extra pretraining | CC BY-NC-SA 4.0 plus extra conditions; IAM registration too |
| [BRUSH](https://github.com/brownvc/decoupled-style-descriptors) | 170 writers, 27,649 samples, character labels | extra pretraining | non-commercial research |
| [MathWriting](https://arxiv.org/html/2404.10690v2) | about 230k human-written and 400k synthetic expressions | only if a math model is trained | CC BY-NC-SA 4.0 |

Expected mismatch: much of this is whiteboard or other-device writing, mostly not on e-ink, and not all cursive. Filtering toward cursive samples may help.

## Samples from the target writer

Calibration pages give free labels, because the text is chosen in advance. Amounts are starting guesses, to be raised if tests say so.

| Set | What | Starting amount |
|---|---|---|
| A. Cursive lines | given sentences copied, one per ruled line | 5 pages (50 lines) to start; about 200 lines or more is likely needed |
| B. Math symbols | digits, letters, Greek, operators, one per box, 5 times each | 9 pages |
| C. Shapes | arrows at many lengths and angles, boxes, circles, braces, axes, cross-outs | 2 pages |
| D. Worked problems | problems solved as they normally would be | as many as exist |

`python -m handwriting sheets` makes sets A-C as PDFs. Sentence pages are matched to their text by line order, so each ruled line holds exactly one sentence. Symbol pages are cut by their boxes with `import-symbols`; each import adds to the library. Nothing reads set C yet.

Samples should be written at normal speed. Careful "sample" handwriting teaches the model the wrong thing.

Sets A-C use the writer's usual pen and thickness. Version 1 supports one pen.

## Preparation

1. Parse strokes and redraw them to confirm they match the tablet.
2. Split into lines by vertical position. Attach late dots and crosses to the line and word they overlap.
3. Match each line to its text.
4. Resample and scale to the common point format.
5. Set aside about 10% of lines that are never trained on. Training does this and saves them beside the checkpoint for `blind-test`.

Old notes: each page is rendered, transcribed by Claude, then corrected by hand. This sends page images to Anthropic, so private pages are left out.
