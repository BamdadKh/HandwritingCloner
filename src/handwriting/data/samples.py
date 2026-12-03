"""Training samples: one JSON object per line, holding text and offsets."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..ink.offsets import normalize_line, to_offsets
from ..ink.stroke import Stroke


@dataclass
class Sample:
    text: str
    offsets: np.ndarray  # (n, 3): dx, dy, pen_up
    # (n, 3): pressure, width, speed. Only tablet data has these.
    channels: np.ndarray | None = None


def make_sample(strokes: list[Stroke], text: str) -> Sample:
    """Normalise one line of writing into a sample."""
    normalized = normalize_line([s for s in strokes if len(s)])
    channels = None
    if all(s.pressure is not None and s.width is not None and s.speed is not None for s in normalized):
        channels = np.concatenate(
            [np.stack([s.pressure, s.width, s.speed], axis=1) for s in normalized]
        ).astype(np.float32)
    return Sample(text, to_offsets(normalized), channels)


def save_samples(samples: list[Sample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for s in samples:
            record = {"text": s.text, "offsets": np.round(s.offsets, 5).tolist()}
            if s.channels is not None:
                record["channels"] = np.round(s.channels, 3).tolist()
            handle.write(json.dumps(record) + "\n")


def load_samples(*paths: str | Path) -> list[Sample]:
    samples = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                channels = record.get("channels")
                samples.append(
                    Sample(
                        record["text"],
                        np.array(record["offsets"], dtype=np.float32),
                        None if channels is None else np.array(channels, dtype=np.float32),
                    )
                )
    return samples
