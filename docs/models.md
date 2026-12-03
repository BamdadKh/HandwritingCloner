# Models: what to use, what to build

## Summary

| Part | Use | Existing or ours | Trained? |
|---|---|---|---|
| Read `.rm` files | `rmscene` library | existing | no |
| Cursive text to strokes | Graves-style LSTM with attention | **ours** | yes: public data, then yours |
| Pressure, width, speed | small 1D network | **ours** | yes: your data only |
| Math symbols and layout | your symbol samples + TeX-style layout | **ours** (layout from a TeX engine) | not at first |
| Diagrams and arrows | geometry + your wobble statistics | **ours** | fit, not trained |
| Solve problems, plan pages | Claude Haiku 5.5 first, via `claude -p` on your Pro plan | existing | no |
| Transcribe your old pages | Claude Haiku 5.5 (image input) | existing | no |

"Ours" means we write the code. We still follow published designs.

## Cursive pen model

Cursive is harder than print: letters join, their shapes depend on their neighbours, and you go back later to dot i's and cross t's. Storing one picture per letter won't work. The model should generate a **whole line** from its text.

**Choice: the Graves handwriting synthesis network** ([paper](https://arxiv.org/pdf/1308.0850)).

- Input: the text. Output: pen movements one point at a time, including pen lifts.
- A moving attention window learns which character it is writing, so training needs only (line of strokes, line of text). **No letter-by-letter labels.**
- Variation comes built in: each run samples differently, and one "neatness" setting controls how much.
- It is small, which suits 8 GB.
- With one target writer, fine-tuning *is* the style step. No separate style network.

**How to build it**

1. Smoke test with the [PyTorch toolkit](https://github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit) (MIT license, includes pretrained checkpoints). This shows the approach working before we write anything.
2. Write our own version in PyTorch (about 3 LSTM layers, mixture-density output). Our reason: we need our own point format, because reMarkable data has no timestamps. The toolkit's checkpoints are unlikely to carry over.
3. Pretrain on public data, then fine-tune on your lines at a low learning rate, holding some lines back for testing.

**Point format:** (dx, dy, pen up), resampled to a fixed spacing relative to your line height, so public data and yours look alike to the model.

### Alternatives considered

| Option | Why not first |
|---|---|
| [DiffInk](https://github.com/awei669/DiffInk) (ICLR 2026, whole-line diffusion) | Best candidate for a version 2. Released weights are trained on a Chinese dataset, so English would mean training it ourselves. VRAM need not stated |
| [SDT](https://github.com/dailenson/SDT) (CVPR 2023) | Has an English configuration, but as I understand the design it generates one character at a time, which is wrong for joins |
| [Decoupled Style Descriptors](https://github.com/brownvc/decoupled-style-descriptors) | Non-commercial license; pretrained weights marked unavailable. Its dataset (BRUSH) is still useful |
| [DiffusionPen](https://github.com/koninik/DiffusionPen) and similar | Produce **images**, not pen strokes, so a tablet can't replay them as writing |

**Fallback if the model's output isn't good enough:** reuse whole words you actually wrote, with small random distortions, and use the model only for words you don't have.

## Pressure and width model

Public datasets don't give us reMarkable pressure. So the pen model learns shape only, and a second small network predicts pressure, width and speed along a finished stroke. Trained only on your pages.

## Math

1. Write the expression in LaTeX.
2. Let a TeX engine compute where each symbol goes (its position boxes).
3. Replace each symbol with one of your own samples, varied slightly.
4. Draw fraction bars, roots and brackets as stretched strokes.

Words inside math pages ("so", "therefore") go through the cursive model. A learned math generator can come later; [DiffMath](https://arxiv.org/pdf/2606.19939) is a paper to read (not yet read).

## Diagrams, arrows, page layout

We define a small page description format: `text`, `math`, `line`, `arrow`, `box`, `circle`, `axes`, `curve`, `cross_out`, each with positions. Arrows can connect two named items anywhere on the page.

A renderer draws each one and adds wobble, overshoot and arrowheads measured from yours.

## Solving problems the way you do

- **Model:** start with Claude Haiku 5.5 (`claude-haiku-5-5`). Test it on about 20 problems you've already solved, and move up to Sonnet 5.5 only for the kinds it gets wrong. Do the same check for transcription, since messy cursive may be hard to read.
- **How to call it:** `claude -p --model claude-haiku-5-5`, signed in with your Pro plan. This uses your plan's normal usage limits, with no separate bill. Leave `ANTHROPIC_API_KEY` unset, or Claude Code bills that key instead.
- **Pro has no monthly programmatic credit.** The $20 credit announced in May 2026 was paused before it started, and the current API credits are for Max, Ultra and Team plans only ([help article](https://support.claude.com/en/articles/17154008-monthly-api-credits-for-max-ultra-and-team-plans)).
- **If you use a paid API key instead:** Haiku 5.5 is $0.10 per million input tokens and $0.50 per million output tokens (prompts up to 100K tokens).
- **Method:** keep a folder of your worked problems, each with subject, topic, problem and your solution. For a new problem, send the few most similar ones plus a short description of your habits (notation, steps you skip, how you box answers).
- **Output:** the page description above, not plain text.
- **Rough cost on a paid key:** well under a cent per page or problem with Haiku. My estimate; measure on real pages.

Fine-tuning a local model on your solutions is not worth it unless you have many hundreds of them (my judgement).
