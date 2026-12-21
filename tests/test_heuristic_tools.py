"""Tests for the file splitting and recombination utilities."""

import numpy as np
import pytest

pytest.importorskip("numba", reason="workflow.heuristic requires numba")

from workflow.heuristic.tools import recombine_and_split, recombine_files, split_file


def _make_text_file(path, rows, cols=3):
    """Write a numeric text file with the given number of rows."""
    data = np.arange(rows * cols, dtype=float).reshape(rows, cols)
    np.savetxt(path, data)


def test_split_file_and_recombine(tmp_path):
    """Splitting and recombining reproduces the original file content."""
    original = tmp_path / "data.txt"
    _make_text_file(original, rows=100)
    split_file(str(original), chunk_size=500)

    parts = sorted(tmp_path.glob("data.txt_part_*"))
    assert len(parts) > 1

    output = tmp_path / "recombined.txt"
    recombine_files(str(tmp_path / "data.txt_part_*"), str(output))
    assert output.read_text() == original.read_text()


def test_recombine_and_split(tmp_path):
    """Recombined part files are loaded back as a numeric array."""
    original = tmp_path / "values.txt"
    _make_text_file(original, rows=50)
    split_file(str(original), chunk_size=300)

    result = recombine_and_split(str(tmp_path / "values.txt_part_*"))
    assert result is not None
    assert len(result) == 50
    assert len(result[0]) == 3
    assert result[0][0] == 0.0
    assert result[-1][-1] == 149.0


def test_recombine_and_split_missing_files(tmp_path, capsys):
    """A pattern without matches returns None instead of raising."""
    result = recombine_and_split(str(tmp_path / "nothing_part_*"))
    assert result is None
    assert "No files found" in capsys.readouterr().out
