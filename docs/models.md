# Models: what is used and what is built

## Summary

| Part | Choice | Existing or custom | Trained? |
|---|---|---|---|
| Read `.rm` files | `rmscene` library | existing | no |
| Cursive text to strokes | Graves-style LSTM with attention | **custom** | yes: public data, then the writer's |
| Pressure, width, speed | small 1D network | **custom** | yes: the writer's data only |
| Math symbols and layout | writer's symbol samples + TeX-style layout | **custom** | not at first |
| Diagrams and arrows | geometry + the writer's wobble statistics | **custom** | fit, not trained |
| Solve problems, plan pages | Claude Haiku 5.5 first, via `claude -p` on a Claude Pro plan | existing | no |
| Transcribe old pages | Claude Haiku 5.5 (image input) | existing | no |

"Custom" means the code is written for this project, following published designs.

## Cursive pen model

Cursive is harder than print: letters join, their shapes depend on their neighbours, and the writer goes back later to dot i's and cross t's. Storing one picture per letter won't work. The model has to generate a **whole line** from its text.

**Choice: the Graves handwriting synthesis network** ([paper](https://arxiv.org/pdf/1308.0850)).

- Input: the text. Output: pen movements one point at a time, including pen lifts.
- A moving attention window learns which character it is writing, so training needs only (line of strokes, line of text). **No letter-by-letter labels.**
- Variation comes built in: each run samples differently, and one "neatness" setting controls how much.
- It is small, which suits 8 GB.
- With one target writer, fine-tuning *is* the style step. No separate style network.
- One departure from the paper: the attention window's mixture weights are normalised.

**Build steps**

1. Smoke test with the [PyTorch toolkit](https://github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit) (MIT license, includes pretrained checkpoints). This shows the approach working before any custom code.
2. Write a version in PyTorch (about 3 LSTM layers, mixture-density output). The reason: reMarkable data has no timestamps, so a different point format is needed. The toolkit's checkpoints are unlikely to carry over.
3. Pretrain on public data, then fine-tune on the writer's lines at a low learning rate, holding some lines back for testing.

**Point format:** (dx, dy, pen up), resampled to a fixed spacing relative to line height, so public data and the writer's look alike to the model.

### Alternatives considered

| Option | Why not first |
|---|---|
| [DiffInk](https://github.com/awei669/DiffInk) (ICLR 2026, whole-line diffusion) | Best candidate for a version 2. Released weights are trained on a Chinese dataset, so English would mean training it from scratch. VRAM need not stated |
| [SDT](https://github.com/dailenson/SDT) (CVPR 2023) | Has an English configuration, but the design appears to generate one character at a time, which is wrong for joins |
| [Decoupled Style Descriptors](https://github.com/brownvc/decoupled-style-descriptors) | Non-commercial license; pretrained weights marked unavailable. Its dataset (BRUSH) is still useful |
| [DiffusionPen](https://github.com/koninik/DiffusionPen) and similar | Produce **images**, not pen strokes, so a tablet can't replay them as writing |

**Fallback if the model's output isn't good enough:** reuse whole words the writer actually wrote, with small random distortions, and use the model only for words that are missing.

## Pressure and width model

Public datasets don't include reMarkable pressure. So the pen model learns shape only, and a second small network predicts pressure, width and speed along a finished stroke. It is trained only on the writer's pages.

## Math

1. Write the expression in LaTeX.
2. `maths/parse.py` reads the subset solutions use, and `maths/layout.py` places each symbol following TeX's rules. No TeX installation is needed.
3. Each symbol is one of the writer's own samples, varied slightly. Missing ones come from the pen model (letters and digits) or built-in shapes.
4. Fraction bars, roots and brackets are drawn as stretched strokes.

Words inside math pages ("so", "therefore") go through the cursive model. A learned math generator can come later; [DiffMath](https://arxiv.org/pdf/2606.19939) is a candidate paper (not yet read).

## Diagrams, arrows, page layout

A small page description format covers `text`, `math`, `line`, `arrow`, `box`, `circle`, `axes`, `curve` and `cross_out`, each with positions. Arrows can connect two named items anywhere on the page.

A renderer draws each one and adds wobble, overshoot and arrowheads measured from the writer's pages.

## Solving problems the writer's way

- **Model:** Claude Haiku 5.5 (`claude-haiku-5-5`) first. It is tested on about 20 already-solved problems, moving up to Sonnet 5.5 only for the kinds it gets wrong. Transcription gets the same check, since messy cursive may be hard to read.
- **How it is called:** `claude -p --model claude-haiku-5-5`, signed in with a Claude Pro plan. This uses the plan's normal usage limits, with no separate bill. `ANTHROPIC_API_KEY` stays unset, or Claude Code bills that key instead.
- **Pro has no monthly programmatic credit.** The $20 credit announced in May 2026 was paused before it started, and the current API credits are for Max, Ultra and Team plans only ([help article](https://support.claude.com/en/articles/17154008-monthly-api-credits-for-max-ultra-and-team-plans)).
- **Paid API key alternative:** Haiku 5.5 is $0.10 per million input tokens and $0.50 per million output tokens (prompts up to 100K tokens).
- **Method:** a folder of worked problems, each with subject, topic, problem and solution. For a new problem, the few most similar ones are sent with a short description of the writer's habits (notation, skipped steps, how answers are boxed).
- **Output:** the page description above, not plain text.
- **Rough cost on a paid key:** estimated at well under a cent per page or problem with Haiku. Not yet measured on real pages.

Fine-tuning a local model on the solutions is unlikely to be worth it without many hundreds of them (a judgement, not tested).
