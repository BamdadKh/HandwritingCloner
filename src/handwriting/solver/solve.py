"""Solve a problem in the writer's style through ``claude -p``.

Each worked example is a JSON file with ``subject``, ``topic``, ``problem``
and ``solution``. An optional ``habits.md`` beside them describes how the
writer solves things. Page images are not sent yet. The math in a reply is
checked by :mod:`.check`, and a page with a step found wrong is sent back.
"""

import json
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..render.page import PageError, validate_page
from .check import Report, check_page

MODEL = "claude-haiku-5-5"
SYSTEM = "You solve a problem and lay the solution out as a page, replying with JSON only."
# A plain question and answer: no tools, no CLAUDE.md or plugins, nothing saved.
FLAGS = ["--tools", "", "--safe-mode", "--strict-mcp-config", "--no-session-persistence"]

FORMAT = """Reply with only a JSON object, no code fence and no commentary:
{"items": [...]}
Positions are [x, y] fractions of page width and height from the top left.
Item types:
  {"id": "t1", "type": "text", "at": [0.08, 0.10], "text": "..."}   one line, under 40 characters
  {"id": "m1", "type": "math", "at": [0.12, 0.18], "latex": "..."}
  {"type": "box", "around": "m1"}   also "circle" and "cross_out"
  {"type": "arrow", "from": "t1", "to": "m1", "curve": 0.2}   ends are item ids or points; also "line"
  {"type": "axes", "from": [x, y], "to": [x, y]}
  {"type": "curve", "points": [[x, y], ...]}
Space lines of writing at least 0.035 apart.

A program checks the math, so write it like this:
- one equation or chain of equalities per math item; two values go in two items (x = 2, then x = -3)
- only these LaTeX commands: \\frac \\sqrt \\left \\right \\int \\sum \\prod \\lim \\to \\infty \\pm \\cdot \\times
  \\approx \\le \\ge \\ne \\Rightarrow \\sin \\cos \\tan \\arcsin \\arccos \\arctan \\ln \\log \\exp \\circ \\vec \\text,
  Greek letters, and the matrix, pmatrix, bmatrix, vmatrix and cases environments
- no \\therefore, \\because or align; words and units go in text items, not in math
- end every integral with its dx, and write evaluation between limits as \\left[ ... \\right]_a^b
- put brackets round what a function, d/dx, sum or limit applies to when it is more than one factor
- use \\approx for rounded values
- give each known value its own math item before using it (h = 20, with its unit in a text item)"""


@dataclass
class Example:
    subject: str
    topic: str
    problem: str
    solution: str


def load_examples(folder: str | Path) -> list[Example]:
    examples = []
    for path in sorted(Path(folder).glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        try:
            examples.append(Example(**{k: record[k] for k in ("subject", "topic", "problem", "solution")}))
        except KeyError as error:
            raise ValueError(f"{path} is missing {error}") from None
    return examples


def pick_examples(examples: list[Example], subject: str, topic: str, count: int = 3) -> list[Example]:
    """Same topic first, then same subject. Other subjects are not used."""
    same = [e for e in examples if e.subject.lower() == subject.lower()]
    same.sort(key=lambda e: e.topic.lower() != topic.lower())
    return same[:count]


def build_prompt(problem: str, examples: list[Example], habits: str = "") -> str:
    parts = ["Solve the problem the way this person works, matching their notation and steps."]
    if habits.strip():
        parts.append(f"Their habits:\n{habits.strip()}")
    for number, e in enumerate(examples, start=1):
        parts.append(f"Example {number} ({e.subject}, {e.topic})\nProblem: {e.problem}\nTheir solution:\n{e.solution}")
    parts.append(f"New problem: {problem}")
    parts.append(FORMAT)
    return "\n\n".join(parts)


def run_claude(prompt: str, model: str = MODEL) -> str:
    """Call the Claude Code CLI, billed to the signed-in plan rather than an API key."""
    executable = shutil.which("claude")
    if not executable:
        raise RuntimeError("the 'claude' command was not found on PATH")
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    result = subprocess.run(
        [executable, "-p", "--model", model, "--system-prompt", SYSTEM, *FLAGS],
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=600,
    )
    if result.returncode:
        raise RuntimeError(f"claude failed: {(result.stderr or result.stdout).strip()}")
    return result.stdout


def parse_page(reply: str) -> dict:
    """Find the JSON object in a reply and check that it can be rendered."""
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        raise PageError("reply holds no JSON object")
    try:
        page = json.loads(reply[start : end + 1])
    except json.JSONDecodeError as error:
        raise PageError(f"reply is not valid JSON: {error}") from None
    validate_page(page)
    return page


class AnswerError(ValueError):
    """The solution still has a step that checks as wrong.

    ``page`` is the last reply and ``report`` what the checker made of it.
    """

    def __init__(self, page: dict, report: Report):
        super().__init__(f"the solution has wrong steps:\n{_quote(report)}")
        self.page = page
        self.report = report


def _quote(report: Report) -> str:
    return "\n".join(f"  {step.latex}   ({step.reason})" for step in report.failed)


def solve(
    problem: str,
    examples: list[Example],
    habits: str = "",
    run: Callable[[str], str] = run_claude,
    attempts: int = 2,
) -> dict:
    """Return a page description, retrying if one is unusable or has a wrong step.

    Raises :class:`PageError` or :class:`AnswerError` if the last attempt still
    is. Steps the checker cannot read are let through.
    """
    prompt = build_prompt(problem, examples, habits)
    request = prompt
    for attempt in range(attempts):
        reply = run(request)
        try:
            page = parse_page(reply)
        except PageError as error:
            if attempt == attempts - 1:
                raise
            request = f"{prompt}\n\nYour last reply could not be used: {error}. Reply again."
            continue
        report = check_page(page)
        if not report.failed:
            return page
        if attempt == attempts - 1:
            raise AnswerError(page, report)
        request = (
            f"{prompt}\n\nYour last reply was:\n{json.dumps(page)}\n\n"
            f"An independent check found these steps wrong:\n{_quote(report)}\n"
            "Work through the problem again and reply with a corrected page."
        )
    raise ValueError("attempts must be at least 1")
