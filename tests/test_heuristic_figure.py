"""Tests for the GRASP assignment plotly figure."""

import pandas as pd
import plotly.graph_objects as go
import pytest

pytest.importorskip("numba", reason="workflow.heuristic requires numba")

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
    asig = [[1, 2, 3], [4, 5, 6]]
    fig = plotly_figure_1(data, asig)
    assert isinstance(fig, go.Figure)
    assert "Reparto" in data.columns
    assert data["Reparto"].tolist() == [0, 1, 2, 0, 1, 2]
