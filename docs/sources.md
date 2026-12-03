# Sources and confidence

Checked 2026-12-02. None of these models or datasets has been run or benchmarked here.

## Pages read

| Source | Used for |
|---|---|
| https://github.com/ricklupton/rmscene (and `scene_items.py`) | point fields, no timestamp, MIT |
| https://github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit | MIT, pretrained checkpoints, custom data support |
| https://github.com/awei669/DiffInk | released weights use Chinese data; no VRAM figures |
| https://github.com/dailenson/SDT | English config exists, MIT |
| https://github.com/brownvc/decoupled-style-descriptors | BRUSH contents and terms; weights unavailable |
| https://github.com/emreaksan/deepwriting and https://ait.ethz.ch/deepwriting | DeepWriting contents and terms |
| https://arxiv.org/html/2404.10690v2 | MathWriting size, format, license |
| https://github.com/google-research/inksight | converts handwriting photos to strokes (Apache 2.0 code) |

InkSight isn't in the main plan. It could help if paper handwriting is ever used.

Claude model names and prices come from Anthropic reference material cached 2026-11-03. Check current pricing before relying on it.

Plan and credit rules, from official help articles:

- https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan
- https://support.claude.com/en/articles/17154008-monthly-api-credits-for-max-ultra-and-team-plans
- https://support.claude.com/en/articles/11145838-use-claude-code-with-your-pro-max-or-ultra-plan

Whether Haiku 5.5 is good enough for these problems and this handwriting is untested.

## Seen only in search results

- IAM-OnDB terms (the page itself failed to load). The writer count comes from the Graves paper (221).
- DiffusionPen description: https://github.com/koninik/DiffusionPen

## Not verified

- The Graves design details come from prior knowledge of the paper, which was not re-read.
- That SDT generates one character at a time.
- All data amounts, costs, and what fits in 8 GB are estimates.
- The DiffInk paper (file too large to fetch) and DiffMath (not read).
