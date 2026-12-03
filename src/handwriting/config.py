"""Locations of files that stay outside the repository."""

import os
from pathlib import Path


def data_dir() -> Path:
    """Directory for datasets and checkpoints (``HANDWRITING_DATA``)."""
    return Path(os.environ.get("HANDWRITING_DATA", Path.home() / "handwriting-data"))
