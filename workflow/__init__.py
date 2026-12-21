"""Workflow: from lab to production projects using Streamlit."""

from pathlib import Path

with open(Path(__file__).resolve().parent / "VERSION", encoding="utf-8") as _f:
    __version__ = _f.read().strip()

__all__ = ["__version__"]
