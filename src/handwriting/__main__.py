"""Command line: ``python -m handwriting <command>``."""

import argparse
import json
import pickle
import sys
import warnings
import zipfile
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


def _import_symbols(args):
    from .data.symbol_sheets import import_symbols

    library = import_symbols(
        _pages(args.source), first_page=args.first_page, x_offset=args.x_offset, scale=args.scale
    )
    if not len(library):
        raise SystemExit("no symbols found in the boxes")
    if args.out.exists() and not args.replace:
        from .maths.library import SymbolLibrary

        held = SymbolLibrary.load(args.out)
        held.merge(library)
        library = held
    library.save(args.out)
    print(f"{len(library)} symbols -> {args.out}")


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


def _blind_test(args):
    from .data.samples import load_samples
    from .judge import blind_sheet
    from .pen.sample import Writer

    held_out = args.samples or [args.checkpoint.with_suffix(".held-out.jsonl")]
    writer = Writer(args.checkpoint, bias=args.bias, seed=args.seed)
    image, key = blind_sheet(load_samples(*held_out), writer, args.count, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out)
    answers = args.out.with_suffix(".key.txt")
    answers.write_text("".join(f"{i}: {kind}\n" for i, kind in enumerate(key, start=1)), encoding="utf-8")
    print(f"{args.out}\nanswers -> {answers}")


def _train_pressure(args):
    from .data.samples import load_samples
    from .pressure.model import train

    train(load_samples(*args.samples), args.out, epochs=args.epochs)


def _load_tools(args):
    """Everything writing a page needs, loaded first so a bad path fails early."""
    from PIL import Image

    from .render.page import placeholder_writer

    if args.out.suffix.lower() not in Image.registered_extensions():
        raise ValueError(f"--out needs an image extension such as .png: {args.out}")
    writer = placeholder_writer
    if args.checkpoint:
        from .pen.sample import Writer

        writer = Writer(args.checkpoint, bias=args.bias, seed=args.seed)
    else:
        print("no --checkpoint: text is drawn as placeholder zigzags")
    library = None
    symbols = args.symbols or data_dir() / "symbols.json"
    if args.symbols or symbols.exists():
        from .maths.library import SymbolLibrary

        library = SymbolLibrary.load(symbols)
    presser = None
    if args.pressure:
        from .pressure.model import Presser

        presser = Presser(args.pressure)
    return writer, library, presser


def _write_page(page, args, tools):
    from .ink.draw import draw
    from .render.page import PAGE_SIZE, render_page

    writer, library, presser = tools
    strokes = render_page(page, writer, seed=args.seed, library=library, presser=presser)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    draw(strokes, PAGE_SIZE).save(args.out)
    print(args.out)
    if args.rmdoc:
        from .ink.rm_write import write_notebook

        args.rmdoc.parent.mkdir(parents=True, exist_ok=True)
        write_notebook([strokes], args.rmdoc)
        print(args.rmdoc)


def _render(args):
    page = json.loads(args.page.read_text(encoding="utf-8"))
    _write_page(page, args, _load_tools(args))


def _solve(args):
    from .solver import AnswerError, check_page, load_examples, pick_examples, solve

    habits_file = args.examples / "habits.md"
    habits = habits_file.read_text(encoding="utf-8") if habits_file.exists() else ""
    examples = pick_examples(load_examples(args.examples), args.subject, args.topic)

    def save(page, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(page, indent=2), encoding="utf-8")

    tools = _load_tools(args)
    try:
        page = solve(args.problem, examples, habits)
    except AnswerError as error:
        # Keep the rejected page for a look, but do not write it out as handwriting.
        rejected = args.out.with_suffix(".rejected.json")
        save(error.page, rejected)
        raise SystemExit(f"{error}\nrejected page -> {rejected}") from None
    # Saved before anything else can go wrong: the reply used plan usage.
    save(page, args.out.with_suffix(".json"))
    unchecked = check_page(page).unchecked
    if unchecked:
        print("not checked, so look over these yourself:")
        for step in unchecked:
            print(f"  {step.latex}  ({step.reason})")
    _write_page(page, args, tools)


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

    sub = command("import-symbols", _import_symbols, "turn written symbol sheets into a symbol library")
    sub.add_argument("source", type=Path)
    sub.add_argument("--first-page", type=int, default=1, help="sheet number of the first page")
    sub.add_argument("--x-offset", type=float, help="added to x to get sheet pixels (guessed if not given)")
    sub.add_argument("--scale", type=float, default=1.0, help="applied to coordinates before the offset")
    sub.add_argument("--out", type=Path, default=data / "symbols.json")
    sub.add_argument("--replace", action="store_true", help="start the library afresh instead of adding to it")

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

    sub = command("blind-test", _blind_test, "mix real and generated lines to guess between")
    sub.add_argument("checkpoint", type=Path)
    sub.add_argument("samples", nargs="*", type=Path, help="real lines (default: those held out in training)")
    sub.add_argument("--count", type=int, default=12)
    sub.add_argument("--bias", type=float, default=0.5, help="higher is neater")
    sub.add_argument("--seed", type=int)
    sub.add_argument("--out", type=Path, default=data / "out" / "blind-test.png")

    sub = command("train-pressure", _train_pressure, "train the pressure model")
    sub.add_argument("samples", nargs="+", type=Path)
    sub.add_argument("--out", type=Path, default=data / "checkpoints" / "pressure.pt")
    sub.add_argument("--epochs", type=int, default=200)

    def page_options(sub):
        sub.add_argument("--checkpoint", type=Path)
        sub.add_argument("--bias", type=float, default=0.5, help="higher is neater")
        sub.add_argument("--seed", type=int)
        sub.add_argument("--symbols", type=Path, help="symbol library (default: symbols.json in the data folder)")
        sub.add_argument("--pressure", type=Path, help="pressure model checkpoint")
        sub.add_argument("--out", type=Path, default=data / "out" / "page.png")
        sub.add_argument("--rmdoc", type=Path, help="also write a reMarkable notebook (untried on a tablet)")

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
    # A redirected Windows console cannot print every math symbol.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    warnings.showwarning = lambda message, *rest, **named: print(f"warning: {message}", file=sys.stderr)
    # Mistakes in files and options get a message rather than a traceback.
    try:
        args.function(args)
    except (OSError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile, pickle.UnpicklingError) as error:
        raise SystemExit(f"error: {error}") from None


if __name__ == "__main__":
    main()
