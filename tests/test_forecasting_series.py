"""Tests for the time series forecasting utilities."""

import numpy as np
import pandas as pd

from workflow.forecasting.series import (
    convert_to_df,
    create_index,
    create_train_test_set,
    forecasting,
)


def test_create_index():
    """The index starts in January of the given year and spans the series length."""
    date = create_index(np.zeros((1, 12)), start="2018")
    assert len(date) == 12
    assert str(date[0]) == "2018-01"


def test_convert_to_df():
    """The transposed 2D array becomes a dataframe with a monthly index."""
    data = np.arange(8).reshape(2, 4)
    df = convert_to_df(data)
    assert df.shape == (4, 2)
    assert df.iloc[0].tolist() == [0, 4]


def test_create_train_test_set():
    """Series are split by rows, and the last columns become the targets."""
    data = np.arange(50, dtype=float).reshape(10, 5)
    (x_train, y_train), (x_test, y_test) = create_train_test_set(data, p_train=0.7, steps=2)
    assert x_train.shape == (7, 3)
    assert y_train.shape == (7, 2)
    assert x_test.shape == (3, 3)
    assert y_test.shape == (3, 2)
    assert y_train[0, 0] == 3.0
    assert x_test[0, 0] == 35.0


class FakeModel:
    """Minimal model stub returning a constant one-step prediction."""

    def predict(self, x, verbose=0):
        return np.ones((x.shape[0], 1))


class FakeScaler:
    """Scaler stub that returns its input unchanged."""

    def scale(self, x):
        return x


def test_forecasting():
    """Predictions are appended until the series reaches the target length m."""
    train = np.zeros((2, 5, 1))
    out = forecasting(FakeModel(), train, 8, FakeScaler(), steps=1)
    assert out.shape == (2, 8)
    assert np.all(out[:, 5:] == 1.0)
    assert np.all(out[:, :5] == 0.0)
