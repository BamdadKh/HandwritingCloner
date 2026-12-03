import numpy as np
import torch

from handwriting.__main__ import main
from handwriting.data.samples import load_samples, make_sample
from handwriting.ink.stroke import Stroke
from handwriting.judge import blind_sheet
from handwriting.pen.model import PenModel, loss_fn
from handwriting.pen.sample import Writer
from handwriting.pen.train import load_checkpoint, make_batch, train
from handwriting.pressure import model as pressure


def tiny_samples():
    samples = []
    for i, text in enumerate(["ab", "ba", "aab", "abb"]):
        t = np.linspace(0, 1, 40)
        xy = np.stack([100 * t, 20 * np.sin((4 + i) * t)], axis=1)
        n = len(xy)
        samples.append(make_sample([Stroke(xy, 100 + 50 * t, np.full(n, 8), np.full(n, 3))], text))
    return samples


def test_model_is_causal_and_state_carries_across_chunks():
    torch.manual_seed(0)
    model = PenModel(vocab_size=5, hidden=16, window=3, mixtures=2).eval()
    inputs = torch.randn(2, 12, 3)
    text = torch.eye(5)[torch.tensor([[1, 2, 3], [4, 1, 0]])]
    mask = torch.ones(2, 3)
    whole, _ = model(inputs, text, mask)
    first, state = model(inputs[:, :7], text, mask)
    second, _ = model(inputs[:, 7:], text, mask, state)
    assert torch.allclose(whole, torch.cat([first, second], dim=1), atol=1e-5)


def test_padding_does_not_change_the_loss():
    raw = torch.randn(1, 6, 13)
    targets = torch.zeros(1, 6, 3)
    mask = torch.tensor([[1.0, 1, 1, 0, 0, 0]])
    assert torch.allclose(loss_fn(raw, targets, mask), loss_fn(raw[:, :3], targets[:, :3], mask[:, :3]))


def test_inputs_lag_targets_by_one_point():
    inputs, targets, mask, _, _ = make_batch(tiny_samples(), "\x00 ab", 1.0, "cpu")
    assert torch.equal(inputs[:, 1:], targets[:, :-1])
    assert inputs[:, 0].abs().sum() == 0


def test_train_fine_tune_and_write(tmp_path):
    samples = tiny_samples()
    quiet = lambda message: None
    base, tuned = tmp_path / "base.pt", tmp_path / "tuned.pt"
    options = dict(batch_size=2, hidden=32, chunk=25, device="cpu", log=quiet)
    early = train(samples, base, epochs=1, lr=5e-3, **options)
    later = train(samples, base, epochs=15, lr=5e-3, **options)
    assert later < early

    train(samples, tuned, init=base, freeze_first=True, epochs=2, lr=1e-3, device="cpu", log=quiet)
    before, _, _ = load_checkpoint(base)
    after, _, _ = load_checkpoint(tuned)
    assert torch.equal(before.lstm1.weight_ih, after.lstm1.weight_ih)
    assert not torch.equal(before.output.weight, after.output.weight)

    writer = Writer(base, seed=1)
    strokes = writer("ab", max_points=60)
    assert strokes and sum(len(s) for s in strokes) <= 60


def test_pressure_model_learns_and_annotates(tmp_path):
    samples = tiny_samples()
    path = tmp_path / "p.pt"
    first = pressure.train(samples, path, epochs=1, log=lambda m: None)
    last = pressure.train(samples, path, epochs=40, log=lambda m: None)
    assert last < first
    presser = pressure.Presser(path)
    line = Stroke([(300, 500), (350, 510), (400, 500)])
    result = presser([line])
    assert all(((s.pressure >= 0) & (s.pressure <= 1)).all() and len(s.width) == len(s) for s in result)
    # The line stays where it was, and width follows its size.
    assert np.allclose(result[0].xy[[0, -1]], line.xy[[0, -1]])
    double = presser([Stroke(line.xy * 2)])
    assert np.allclose(double[0].width, 2 * result[0].width, rtol=1e-4)
    assert presser([]) == []


def test_blind_test_uses_held_out_lines(tmp_path):
    checkpoint = tmp_path / "pen.pt"
    train(tiny_samples(), checkpoint, epochs=1, hidden=16, device="cpu", log=lambda m: None)
    held = load_samples(tmp_path / "pen.held-out.jsonl")
    assert len(held) == 1 and held[0].text in {"ab", "ba", "aab", "abb"}

    main(["blind-test", str(checkpoint), "--seed", "1", "--out", str(tmp_path / "t.png")])
    assert (tmp_path / "t.png").exists()
    assert (tmp_path / "t.key.txt").read_text(encoding="utf-8") in {"1: real\n", "1: generated\n"}

    _, key = blind_sheet(tiny_samples(), Writer(checkpoint, seed=1), count=4, seed=2)
    assert sorted(key) == ["generated", "generated", "real", "real"]
