"""Command line: ``python -m handwriting <command>``."""

import argparse
import json
from pathlib import Path

from .config import data_dir


def _sheets(args):
    from .data.calibration import write_sheets

    for path in write_sheets(args.out):
        print(path)


def _pages(path: Path):
    from .ink.rm import read_notebook, read_page

    return read_notebook(path) if path.suffix == ".rmdoc" else [read_page(path)]


def _redraw(args):
    from .ink.draw import save_fitted

    for number, strokes in enumerate(_pages(args.source), start=1):
        if strokes:
            path = args.out / f"{args.source.stem}-{number:02d}.png"
            save_fitted(strokes, path)
            print(path)


def _import_lines(args):
    from .data.calibration import LINES_PER_PAGE, SENTENCES
    from .data.lines import match_lines
    from .data.samples import make_sample, save_samples

    samples = []
    for number, strokes in enumerate(_pages(args.source)):
        first = (args.first_page - 1 + number) * LINES_PER_PAGE
        texts = SENTENCES[first : first + LINES_PER_PAGE]
        if not strokes or not texts:
            continue
        try:
            matched = match_lines(strokes, texts)
        except ValueError as error:
            print(f"page {number + 1} skipped: {error}")
            continue
        samples += [make_sample(line, text) for line, text in matched]
    if not samples:
        raise SystemExit("no lines imported")
    save_samples(samples, args.out)
    print(f"{len(samples)} lines -> {args.out}")


def _import_iam(args):
    from .data.iamondb import load
    from .data.samples import save_samples

    samples = load(args.source)
    if not samples:
        raise SystemExit("no lines found; expected 'ascii' and 'lineStrokes' folders")
    save_samples(samples, args.out)
    print(f"{len(samples)} lines -> {args.out}")


def _train_pen(args):
    from .data.samples import load_samples
    from .pen.train import train

    train(
        load_samples(*args.samples),
        args.out,
        init=args.init,
        freeze_first=args.freeze_first,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


def _train_pressure(args):
    from .data.samples import load_samples
    from .pressure.model import train

    train(load_samples(*args.samples), args.out, epochs=args.epochs)


def _write_page(page, args):
    from .ink.draw import draw
    from .render.page import PAGE_SIZE, placeholder_writer, render_page

    writer = placeholder_writer
    if args.checkpoint:
        from .pen.sample import Writer

        writer = Writer(args.checkpoint, bias=args.bias, seed=args.seed)
    else:
        print("no --checkpoint: text is drawn as placeholder zigzags")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    draw(render_page(page, writer, seed=args.seed), PAGE_SIZE).save(args.out)
    print(args.out)


def _render(args):
    _write_page(json.loads(args.page.read_text(encoding="utf-8")), args)


def _solve(args):
    from .solver import load_examples, pick_examples, solve

    habits_file = args.examples / "habits.md"
    habits = habits_file.read_text(encoding="utf-8") if habits_file.exists() else ""
    examples = pick_examples(load_examples(args.examples), args.subject, args.topic)
    page = solve(args.problem, examples, habits)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(page, indent=2), encoding="utf-8")
    _write_page(page, args)


def main(argv=None):
    data = data_dir()
    parser = argparse.ArgumentParser(prog="handwriting")
    commands = parser.add_subparsers(required=True)

    def command(name, function, help):
        sub = commands.add_parser(name, help=help)
        sub.set_defaults(function=function)
        return sub

    sub = command("sheets", _sheets, "make calibration PDFs")
    sub.add_argument("--out", type=Path, default=data / "sheets")

    sub = command("redraw", _redraw, "redraw .rm or .rmdoc pages as PNG")
    sub.add_argument("source", type=Path)
    sub.add_argument("--out", type=Path, default=data / "redrawn")

    sub = command("import-lines", _import_lines, "turn written sentence sheets into samples")
    sub.add_argument("source", type=Path)
    sub.add_argument("--first-page", type=int, default=1, help="sheet number of the first page")
    sub.add_argument("--out", type=Path, default=data / "samples" / "mine.jsonl")

    sub = command("import-iam", _import_iam, "turn IAM-OnDB into samples")
    sub.add_argument("source", type=Path)
    sub.add_argument("--out", type=Path, default=data / "samples" / "iam.jsonl")

    sub = command("train-pen", _train_pen, "train or fine-tune the pen model")
    sub.add_argument("samples", nargs="+", type=Path)
    sub.add_argument("--out", type=Path, default=data / "checkpoints" / "pen.pt")
    sub.add_argument("--init", type=Path, help="checkpoint to fine-tune from")
    sub.add_argument("--freeze-first", action="store_true")
    sub.add_argument("--epochs", type=int, default=30)
    sub.add_argument("--batch-size", type=int, default=32)
    sub.add_argument("--lr", type=float, default=1e-3)

    sub = command("train-pressure", _train_pressure, "train the pressure model")
    sub.add_argument("samples", nargs="+", type=Path)
    sub.add_argument("--out", type=Path, default=data / "checkpoints" / "pressure.pt")
    sub.add_argument("--epochs", type=int, default=200)

    def page_options(sub):
        sub.add_argument("--checkpoint", type=Path)
        sub.add_argument("--bias", type=float, default=0.5, help="higher is neater")
        sub.add_argument("--seed", type=int)
        sub.add_argument("--out", type=Path, default=data / "out" / "page.png")

    sub = command("render", _render, "render a page description")
    sub.add_argument("page", type=Path)
    page_options(sub)

    sub = command("solve", _solve, "solve a problem and render the page (uses your Claude plan)")
    sub.add_argument("problem")
    sub.add_argument("--subject", required=True)
    sub.add_argument("--topic", default="")
    sub.add_argument("--examples", type=Path, default=data / "examples")
    page_options(sub)

    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
