"""A small 1D network predicting pressure, width and speed from pen offsets."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data.samples import Sample
from ..ink.offsets import SPACING, line_height, to_offsets
from ..ink.stroke import Stroke, resample, translate_scale


class PressureModel(nn.Module):
    def __init__(self, width: int = 48):
        super().__init__()
        self.config = dict(width=width)
        layers, channels = [], 3
        for dilation in (1, 2, 4, 8):
            layers += [nn.Conv1d(channels, width, 5, padding=2 * dilation, dilation=dilation), nn.GELU()]
            channels = width
        self.net = nn.Sequential(*layers, nn.Conv1d(width, 3, 1))

    def forward(self, offsets):  # (B, T, 3) -> (B, T, 3)
        return self.net(offsets.transpose(1, 2)).transpose(1, 2)


def train(samples: list[Sample], out: str | Path, epochs: int = 200, lr: float = 3e-3, seed: int = 0, log=print) -> float:
    """Train on tablet samples (those with channels). Returns the final loss."""
    samples = [s for s in samples if s.channels is not None]
    if not samples:
        raise ValueError("no samples with pressure data")
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stacked = np.concatenate([s.channels for s in samples])
    mean = stacked.mean(axis=0)
    std = np.where(stacked.std(axis=0) > 1e-6, stacked.std(axis=0), 1.0)
    model = PressureModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    average = 0.0
    for epoch in range(1, epochs + 1):
        total = 0.0
        for i in rng.permutation(len(samples)):
            x = torch.from_numpy(samples[i].offsets)[None].to(device)
            y = torch.from_numpy(((samples[i].channels - mean) / std).astype(np.float32))[None].to(device)
            loss = nn.functional.smooth_l1_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        average = total / len(samples)
        if epoch % 20 == 0 or epoch == epochs:
            log(f"epoch {epoch}: loss {average:.4f}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "config": model.config, "mean": mean.tolist(), "std": std.tolist()},
        out,
    )
    return average


class Presser:
    """Adds predicted pressure, width and speed to lines of strokes."""

    def __init__(self, checkpoint: str | Path):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = PressureModel(**saved["config"])
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.mean, self.std = np.array(saved["mean"]), np.array(saved["std"])

    @torch.no_grad()
    def __call__(self, strokes: list[Stroke], height: float | None = None) -> list[Stroke]:
        """The strokes with the extra channels, resampled but not moved.

        ``height`` is the line height in the strokes' own units, measured from
        them if not given. Pressure is scaled to 0-1. Width is returned in the
        strokes' units (quarter pixels once those are page pixels), so scaling
        the line scales it too. Speed stays in tablet units.
        """
        strokes = [s for s in strokes if len(s)]
        if not strokes:
            return []
        height = height or line_height(strokes)
        unit = [resample(s, SPACING) for s in translate_scale(strokes, scale=1 / height)]
        offsets = torch.from_numpy(to_offsets(unit))[None]
        values = self.model(offsets)[0].numpy() * self.std + self.mean
        values = np.clip(values, 0, None)
        out, start = [], 0
        for stroke in unit:
            part = values[start : start + len(stroke)]
            start += len(stroke)
            out.append(Stroke(stroke.xy, np.clip(part[:, 0] / 255, 0, 1), part[:, 1], part[:, 2]))
        return translate_scale(out, scale=height)
