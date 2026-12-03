"""Asking Claude to solve a problem and lay out the answer as a page."""

from .solve import Example, load_examples, pick_examples, solve

__all__ = ["Example", "load_examples", "pick_examples", "solve"]
