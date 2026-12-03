"""The blind test: real and generated lines mixed on one sheet.

Guess which is which, then compare with the key. Near half right means they
can't be told apart. The real lines should be ones training never saw.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data.samples import Sample
from .ink.draw import draw
from .ink.offsets import from_offsets
from .ink.stroke import bounds, translate_scale
from .render.page import LINE_HEIGHT, TextWriter

WIDTH, MARGIN, ROW = 1404, 90, 3 * int(LINE_HEIGHT)


def blind_sheet(
    samples: list[Sample], writer: TextWriter, count: int = 12, seed: int | None = None
) -> tuple[Image.Image, list[str]]:
    """The sheet, and for each of its rows ``real`` or ``generated``.

    Each row uses a different held-out line, shown either as written or as the
    model writes the same text, so the two can't be matched up by wording.
    """
    if not samples:
        raise ValueError("no samples to test against")
    rng = np.random.default_rng(seed)
    chosen = [samples[i] for i in rng.permutation(len(samples))[:count]]
    key = ["real" if i % 2 else "generated" for i in range(len(chosen))]
    rng.shuffle(key)

    lines = [from_offsets(s.offsets) if kind == "real" else writer(s.text) for s, kind in zip(chosen, key)]
    # One scale for every row, so size gives nothing away.
    widest = max((bounds(line)[2] - bounds(line)[0] for line in lines if line), default=1.0)
    scale = min(LINE_HEIGHT, (WIDTH - 2 * MARGIN) / max(widest, 1e-9))
    placed = []
    for row, line in enumerate(lines):
        if line:
            x0, y0, _, y1 = bounds(line)
            middle = (y0 + y1) / 2
            placed += translate_scale(line, MARGIN - x0 * scale, (row + 0.5) * ROW - middle * scale, scale)
    image = draw(placed, (WIDTH, ROW * len(lines)))
    pen = ImageDraw.Draw(image)
    for row in range(len(lines)):
        pen.text((20, (row + 0.5) * ROW - 14), str(row + 1), font=ImageFont.load_default(24), fill=110)
    return image, key
