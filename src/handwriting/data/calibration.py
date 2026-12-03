"""Calibration sheets to write on: sentences, math symbols and shapes."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PAGE = (1404, 1872)
DPI = 226
LINES_PER_PAGE = 10
# The symbol sheets: five boxes per symbol, one symbol per row.
SYMBOL_COLUMNS, SYMBOL_ROWS, SYMBOL_REPEATS = 5, 12, 5
MARGIN = 90

SENTENCES = """
The quick brown fox jumps over the lazy dog.
Pack my box with five dozen liquor jugs.
How vexingly quick daft zebras jump!
Sphinx of black quartz, judge my vow.
The five boxing wizards jump quickly.
Jackdaws love my big sphinx of quartz.
We promptly judged antique ivory buckles.
A wizard's job is to vex chumps quickly in fog.
Crazy Frederick bought many very exquisite opal jewels.
Sixty zippers were quickly picked from the woven jute bag.
Amazingly few discotheques provide jukeboxes.
Grumpy wizards make toxic brew for the evil queen.
Just keep examining every low bid quoted for zinc etchings.
My faxed joke won a pager in the cable TV quiz show.
The job requires extra pluck and zeal from every young wage earner.
Let x be a real number such that x is positive.
Suppose that f is continuous on a closed interval.
Then the limit exists and is equal to zero.
Therefore the series converges absolutely.
This follows directly from the definition above.
By symmetry, we only need to check one case.
Now substitute this back into the first equation.
We can factor out the common term on both sides.
Taking the derivative with respect to time gives:
Integrate by parts, choosing u and dv carefully.
Assume, for contradiction, that no such value exists.
The base case holds; now assume it is true for n.
Which completes the proof by induction.
Draw a free body diagram before writing anything.
The net force is zero, so the velocity is constant.
Energy is conserved because there is no friction.
Check the units: metres per second squared.
Note that the angle is measured from the vertical.
Solving for the unknown, we get the final answer.
Does this make sense when the mass is very large?
Compare both methods and explain any difference.
In general, the order of the terms matters here.
Hence the matrix is invertible if and only if k is not 3.
The graph crosses the axis at two distinct points.
Find the area between the curve and the line.
Each step should be small, clear and easy to follow.
Write down what is given and what is wanted.
There are 24 hours, 1440 minutes and 86400 seconds in a day.
Version 3.7 shipped on 15/09 at 6:45, priced at $28.
Is 1/2 + 1/3 = 5/6? Yes: 0.8333 (to 4 places).
He asked, "Where did you put the other half?"
She replied: "On the top shelf - next to the maps."
Items 8, 9 and 10 are still missing from the list.
Bright vines grew over the old stone bridge.
Kind neighbours often bring warm bread on Sundays.
""".strip().splitlines()

SYMBOLS = (
    list("0123456789")
    + list("abcdefghijklmnopqrstuvwxyz")
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + list("αβγδεθλμπρσφωΔΣΩ")
    + list("+−×÷=≠≈<>≤≥±∞∫∑√∂∇→⇒∈∀∃()[]{}|")
)

SHAPES = [
    "short arrow right", "long arrow right", "arrow left", "arrow up",
    "arrow down", "diagonal arrow", "curved arrow", "arrow across the box",
    "box", "circle", "brace {", "wide brace under",
    "straight line", "set of axes", "cross out a word", "underline",
]


def _font(size: int):
    for name in ("seguisym.ttf", "DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _blank(title: str):
    page = Image.new("L", PAGE, 255)
    pen = ImageDraw.Draw(page)
    pen.text((MARGIN, 40), title, font=_font(28), fill=90)
    return page, pen


def sentence_pages(sentences: list[str] = SENTENCES) -> list[Image.Image]:
    """Each sentence is printed small, with a ruled line below to copy it on."""
    pages = []
    step = (PAGE[1] - 160) // LINES_PER_PAGE
    for first in range(0, len(sentences), LINES_PER_PAGE):
        page, pen = _blank(f"Sentences {first // LINES_PER_PAGE + 1}: copy each line in cursive")
        for row, sentence in enumerate(sentences[first : first + LINES_PER_PAGE]):
            top = 120 + row * step
            pen.text((MARGIN, top), sentence, font=_font(26), fill=110)
            pen.line([(MARGIN, top + step - 40), (PAGE[0] - MARGIN, top + step - 40)], fill=190, width=2)
        pages.append(page)
    return pages


def grid_cell(index: int, columns: int, rows: int) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) in page pixels of one box on a grid sheet."""
    cell_w = (PAGE[0] - 2 * MARGIN) // columns
    cell_h = (PAGE[1] - 160) // rows
    x = MARGIN + (index % columns) * cell_w
    y = 100 + (index // columns) * cell_h
    return x, y, x + cell_w, y + cell_h


def symbol_labels() -> list[str]:
    """The label of every box on the symbol sheets, in order."""
    return [symbol for symbol in SYMBOLS for _ in range(SYMBOL_REPEATS)]


def grid_pages(title: str, labels: list[str], columns: int, rows: int) -> list[Image.Image]:
    """One labelled box per item."""
    pages = []
    for first in range(0, len(labels), columns * rows):
        page, pen = _blank(f"{title} {first // (columns * rows) + 1}")
        for i, label in enumerate(labels[first : first + columns * rows]):
            x, y, x1, y1 = grid_cell(i, columns, rows)
            pen.rectangle((x, y, x1, y1), outline=190, width=2)
            pen.text((x + 8, y + 4), label, font=_font(24), fill=110)
        pages.append(page)
    return pages


def write_sheets(folder: str | Path) -> list[Path]:
    """Write one PDF per set. Sheets hold only the prompts, never handwriting."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sets = {
        "sentences.pdf": sentence_pages(),
        "symbols.pdf": grid_pages("Math symbols", symbol_labels(), SYMBOL_COLUMNS, SYMBOL_ROWS),
        "shapes.pdf": grid_pages("Shapes", SHAPES, 2, 4),
    }
    paths = []
    for name, pages in sets.items():
        path = folder / name
        pages[0].save(path, save_all=True, append_images=pages[1:], resolution=DPI)
        paths.append(path)
    return paths
