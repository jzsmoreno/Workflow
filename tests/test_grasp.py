"""Tests for the GRASP delivery-assignment heuristic."""

import random

import numpy as np
import pandas as pd
import pytest

from workflow.heuristic.grasp import centros, grasp


def _make_data(n=8, seed=0):
    """Create a minimal customer dataframe with Frecuencia in {1, 2}."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "Id_Cliente": list(range(1, n + 1)),
            "Frecuencia": [1 if i % 2 == 0 else 2 for i in range(n)],
            "Vol_Entrega": [10.0] * n,
            "lat": [0.0] * n,
            "lon": [0.0] * n,
        }
    )


def _make_evalu(n=8):
    """Distance matrix: distance grows with the index gap."""
    return [[abs(i - j) for j in range(n)] for i in range(n)]


def test_grasp_assigns_every_visit_once():
    """Every customer's Frecuencia is covered exactly once across days."""
    random.seed(0)
    np.random.seed(0)
    data = _make_data()
    asig = grasp(data, _make_evalu(), n_days=2)
    assert len(asig) == 2 and all(len(row) == 8 for row in asig)
    assert all(v in (0, 1) for row in asig for v in row)
    # Each customer is visited exactly Frecuencia times in total.
    totals = [sum(asig[d][j] for d in range(2)) for j in range(8)]
    assert totals == data["Frecuencia"].tolist()


def test_centros_selects_distinct_centers():
    """Centers are distinct customer IDs, the first with Frecuencia == 1."""
    random.seed(1)
    np.random.seed(1)
    data = _make_data()
    X = list(data[["Id_Cliente", "Frecuencia", "Vol_Entrega", "lat", "lon"]].to_numpy())
    centers = centros(X, _make_evalu(), n_days=3)
    assert len(centers) == 3 and len(set(centers)) == 3
    assert data.loc[data["Id_Cliente"] == centers[0], "Frecuencia"].iloc[0] == 1


def test_grasp_rejects_single_day():
    """A single delivery day cannot produce distinct centers."""
    with pytest.raises(ValueError):
        grasp(_make_data(), _make_evalu(), n_days=1)


def test_grasp_rejects_mismatched_evalu():
    """The evaluation matrix must have one row per customer."""
    with pytest.raises(ValueError):
        grasp(_make_data(), _make_evalu(n=4), n_days=2)
