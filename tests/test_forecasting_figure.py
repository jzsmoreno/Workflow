"""Tests for the forecasting plotly figure utilities."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from workflow.forecasting.figure import plot_displot, plot_series, plot_time_series


def _make_df(n_rows=10, n_cols=3):
    """Create a small dataframe with integer column names."""
    rng = np.random.default_rng(42)
    return pd.DataFrame(rng.random((n_rows, n_cols)), columns=list(range(n_cols)))


def test_plot_series():
    """The figure contains the real series and the prediction traces."""
    df = _make_df()
    data_pred = np.zeros((3, 10))
    data_pred[0, :] = np.arange(10)
    fig = plot_series(df, data_pred, i=0)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
    assert [t.name for t in fig.data] == ["prediction", "0"]
    assert fig.data[0].y.tolist() == list(range(10))


def test_plot_time_series():
    """A single column is rendered as a line chart."""
    df = _make_df()
    fig = plot_time_series(df, i=1)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert fig.data[0].y.tolist() == df[1].tolist()


def test_plot_displot():
    """A histogram is built with the real values and the prediction column."""
    df = _make_df(n_rows=6)
    data_pred = np.zeros((3, 6))
    data_pred[0, :] = np.linspace(0, 1, 6)
    fig = plot_displot(df, data_pred, i=0)
    assert isinstance(fig, go.Figure)
    assert "prediction" not in df.columns  # the input frame is not mutated
    # the first trace holds the real values of column 0
    assert fig.data[0].y.tolist() == df[0].tolist()
