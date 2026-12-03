"""Training and fine-tuning the pen model."""

from pathlib import Path

import numpy as np
import torch

from ..data.samples import Sample, save_samples
from .model import PenModel, loss_fn

UNKNOWN = "\x00"


def build_charset(samples: list[Sample]) -> str:
    """Printable ASCII plus anything else in the data, so fine-tuning rarely adds characters."""
    chars = {chr(c) for c in range(32, 127)}
    chars.update(c for s in samples for c in s.text)
    chars.discard(UNKNOWN)
    return UNKNOWN + "".join(sorted(chars))


def encode_text(text: str, charset: str) -> list[int]:
    index = {c: i for i, c in enumerate(charset)}
    # The trailing space gives the window somewhere to go when the line ends.
    return [index.get(c, 0) for c in text + " "]


def make_batch(samples: list[Sample], charset: str, scale: float, device):
    """Padded inputs, targets, point mask, one-hot text and text mask."""
    length = max(len(s.offsets) for s in samples)
    chars = max(len(s.text) + 1 for s in samples)
    points = np.zeros((len(samples), length + 1, 3), dtype=np.float32)
    mask = np.zeros((len(samples), length), dtype=np.float32)
    text = np.zeros((len(samples), chars, len(charset)), dtype=np.float32)
    text_mask = np.zeros((len(samples), chars), dtype=np.float32)
    for row, s in enumerate(samples):
        n = len(s.offsets)
        points[row, 1 : n + 1] = s.offsets / (scale, scale, 1)
        mask[row, :n] = 1
        codes = encode_text(s.text, charset)
        text[row, np.arange(len(codes)), codes] = 1
        text_mask[row, : len(codes)] = 1
    tensor = lambda a: torch.from_numpy(a).to(device)
    return tensor(points[:, :-1]), tensor(points[:, 1:]), tensor(mask), tensor(text), tensor(text_mask)


def offset_scale(samples: list[Sample]) -> float:
    """One scale for both axes, so shapes are not stretched."""
    return float(np.concatenate([s.offsets[:, :2] for s in samples]).std()) or 1.0


def load_checkpoint(path: str | Path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = PenModel(**saved["config"]).to(device)
    model.load_state_dict(saved["model"])
    return model, saved["charset"], saved["scale"]


def train(
    samples: list[Sample],
    out: str | Path,
    *,
    init: str | Path | None = None,
    freeze_first: bool = False,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    hidden: int = 400,
    chunk: int = 300,
    val_fraction: float = 0.1,
    seed: int = 0,
    device: str | None = None,
    log=print,
) -> float:
    """Train, saving the checkpoint with the lowest held-out loss.

    The held-out lines are saved beside it (``pen.held-out.jsonl`` for
    ``pen.pt``) for the blind test.

    With ``init`` this fine-tunes: character set and scale come from that
    checkpoint. ``freeze_first`` keeps the first layer and the window fixed.
    """
    if not samples:
        raise ValueError("no samples to train on")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    order = rng.permutation(len(samples))
    held = max(int(len(samples) * val_fraction), 1) if len(samples) > 1 else 0
    validation = [samples[i] for i in order[:held]]
    training = [samples[i] for i in order[held:]]

    if init:
        model, charset, scale = load_checkpoint(init, device)
        missing = {c for s in samples for c in s.text} - set(charset)
        if missing:
            log(f"characters unknown to the starting checkpoint: {''.join(sorted(missing))!r}")
    else:
        charset, scale = build_charset(samples), offset_scale(training)
        model = PenModel(len(charset), hidden=hidden).to(device)
    if freeze_first:
        for module in (model.lstm1, model.window):
            module.requires_grad_(False)

    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best = float("inf")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if validation:
        save_samples(validation, out.with_suffix(".held-out.jsonl"))

    for epoch in range(1, epochs + 1):
        model.train()
        # Batch lines of similar length together to waste less on padding.
        by_length = sorted(range(len(training)), key=lambda i: len(training[i].offsets) + rng.uniform(0, 100))
        batches = [by_length[i : i + batch_size] for i in range(0, len(by_length), batch_size)]
        total = 0.0
        for b in rng.permutation(len(batches)):
            inputs, targets, mask, text, text_mask = make_batch(
                [training[i] for i in batches[b]], charset, scale, device
            )
            state, line_loss = None, 0.0
            # Truncated backpropagation: gradients stop at chunk boundaries.
            for start in range(0, inputs.shape[1], chunk):
                part = slice(start, start + chunk)
                if not mask[:, part].any():
                    break
                raw, state = model(inputs[:, part], text, text_mask, state)
                loss = loss_fn(raw, targets[:, part], mask[:, part])
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                state = _detach(state)
                line_loss += loss.item() * mask[:, part].sum().item()
            total += line_loss / mask.sum().item()

        score = _evaluate(model, validation or training, charset, scale, batch_size, device)
        log(f"epoch {epoch}: train {total / len(batches):.4f}  held-out {score:.4f}")
        if not np.isfinite(score):
            raise RuntimeError("loss is no longer finite; try a lower learning rate")
        if score < best:
            best = score
            torch.save(
                {"model": model.state_dict(), "config": model.config, "charset": charset, "scale": scale},
                out,
            )
    return best


def _detach(state: dict) -> dict:
    def detach(v):
        if v is None:
            return None
        return tuple(x.detach() for x in v) if isinstance(v, tuple) else v.detach()

    return {k: detach(v) for k, v in state.items()}


@torch.no_grad()
def _evaluate(model, samples, charset, scale, batch_size, device) -> float:
    model.eval()
    total, points = 0.0, 0.0
    for i in range(0, len(samples), batch_size):
        inputs, targets, mask, text, text_mask = make_batch(samples[i : i + batch_size], charset, scale, device)
        raw, _ = model(inputs, text, text_mask)
        total += loss_fn(raw, targets, mask).item() * mask.sum().item()
        points += mask.sum().item()
    return total / points
