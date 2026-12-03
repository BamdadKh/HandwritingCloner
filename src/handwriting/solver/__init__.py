"""Asking Claude to solve a problem and lay out the answer as a page."""

from .check import Report, Step, check_math, check_page
from .solve import AnswerError, Example, load_examples, pick_examples, solve

__all__ = [
    "AnswerError", "Example", "Report", "Step", "check_math", "check_page",
    "load_examples", "pick_examples", "solve",
]
