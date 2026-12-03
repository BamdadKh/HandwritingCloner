"""Loader for IAM On-Line Handwriting Database files.

Expects the unpacked ``lineStrokes`` and ``ascii`` folders. Written from the
dataset's published layout and not yet run on the real files.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

from ..ink.stroke import Stroke
from .samples import Sample, make_sample


def read_strokes(path: str | Path) -> list[Stroke]:
    root = ET.parse(path).getroot()
    strokes = []
    for element in root.iter("Stroke"):
        points = [(float(p.get("x")), float(p.get("y"))) for p in element.findall("Point")]
        if points:
            strokes.append(Stroke(points))
    return strokes


def read_transcription(path: str | Path) -> list[str]:
    """The lines after the ``CSR:`` marker: what was actually written."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    _, marker, after = text.partition("CSR:")
    if not marker:
        return []
    return [line.strip() for line in after.splitlines() if line.strip()]


def load(root: str | Path) -> list[Sample]:
    """All lines that have both strokes and a transcription."""
    root = Path(root)
    samples = []
    for text_file in sorted((root / "ascii").rglob("*.txt")):
        folder = root / "lineStrokes" / text_file.parent.relative_to(root / "ascii")
        for number, text in enumerate(read_transcription(text_file), start=1):
            stroke_file = folder / f"{text_file.stem}-{number:02d}.xml"
            if stroke_file.exists():
                strokes = read_strokes(stroke_file)
                if strokes:
                    samples.append(make_sample(strokes, text))
    return samples
