"""Splitting a page of strokes into lines of writing."""

import numpy as np

from ..ink.stroke import Stroke, bounds


def split_lines(strokes: list[Stroke]) -> list[list[Stroke]]:
    """Group strokes into lines, top to bottom, keeping writing order within one.

    Lines are found from the vertical positions of the larger strokes. Small
    marks (dots, crosses) then join the nearest line, so ones added later still
    land with their word. Written for evenly spaced horizontal lines.
    """
    strokes = [s for s in strokes if len(s)]
    if not strokes:
        return []
    boxes = [bounds([s]) for s in strokes]
    heights = np.array([b[3] - b[1] for b in boxes])
    tall = heights[heights > 0]
    typical = float(np.percentile(tall, 75)) if len(tall) else 1.0
    large = [i for i, h in enumerate(heights) if h >= 0.5 * typical] or list(range(len(strokes)))

    centres = {i: (boxes[i][1] + boxes[i][3]) / 2 for i in range(len(strokes))}
    groups: list[list[int]] = []
    for i in sorted(large, key=centres.get):
        if groups and centres[i] - np.mean([centres[j] for j in groups[-1]]) < 0.9 * typical:
            groups[-1].append(i)
        else:
            groups.append([i])

    extents = [bounds([strokes[i] for i in g]) for g in groups]
    middles = [float(np.median([centres[i] for i in g])) for g in groups]
    for i in set(range(len(strokes))) - set(large):
        x = (boxes[i][0] + boxes[i][2]) / 2

        def distance(k):
            # Prefer a line that also covers this horizontal position.
            outside = max(extents[k][0] - x, 0, x - extents[k][2])
            return abs(centres[i] - middles[k]) + 0.25 * outside

        groups[min(range(len(groups)), key=distance)].append(i)

    return [[strokes[i] for i in sorted(g)] for g in groups]


def match_lines(strokes: list[Stroke], texts: list[str]) -> list[tuple[list[Stroke], str]]:
    """Pair the lines on a calibration page with the sentences copied, in order."""
    lines = split_lines(strokes)
    if len(lines) != len(texts):
        raise ValueError(f"found {len(lines)} lines of writing but expected {len(texts)}")
    return list(zip(lines, texts))
