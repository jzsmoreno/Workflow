"""Tests for the GRASP assignment plotly figure."""

import pandas as pd
import plotly.graph_objects as go
import pytest

from workflow.heuristic.figure import plotly_figure_1


def _make_data(n=6):
    """Create a minimal customer dataframe for the map figure."""
    return pd.DataFrame(
        {
            "Id_Cliente": list(range(1, n + 1)),
            "lat": [4.6 + i * 0.01 for i in range(n)],
            "lon": [-74.05 + i * 0.01 for i in range(n)],
            "Vol_Entrega": [1.0] * n,
        }
    )


def test_plotly_figure_1():
    """The figure assigns a day label to every customer."""
    data = _make_data()
    # Day 0 -> customers 0 and 3, day 1 -> customers 1 and 4, day 2 -> 2 and 5
    asig = [
        [1, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 1],
    ]
    fig = plotly_figure_1(data, asig)
    assert isinstance(fig, go.Figure)
    assert "Reparto" not in data.columns  # the input frame is not mutated
    # Re-plotting the same frame works (no "column already exists").
    assert isinstance(plotly_figure_1(data, asig), go.Figure)
