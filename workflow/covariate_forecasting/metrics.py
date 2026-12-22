"""Backtest error metrics (MAE / RMSE / MAPE), shared by backtest and plots."""

from __future__ import annotations

import numpy as np


def compute_metrics(pred, actual) -> dict:
    """Compute MAE, RMSE and MAPE for paired prediction/actual arrays.

    MAPE is computed only over non-zero actuals (dividing by zero is
    meaningless); when there are none it is reported as 0.0 rather than
    NaN. This unifies the two previous implementations, which disagreed on
    zero actuals (one masked them out, the other clamped the denominator
    to 1e-12 and inflated the score).

    Parameters
    ----------
    pred, actual : array-like
        Forecast and realized values of equal length.

    Returns
    -------
    dict
        ``{"mae": float, "rmse": float, "mape": float}`` (MAPE in percent).

    Raises
    ------
    ValueError
        If the arrays are empty or have different lengths.
    """
    pred = np.asarray(pred, dtype=np.float64).ravel()
    actual = np.asarray(actual, dtype=np.float64).ravel()
    if pred.size == 0 or actual.size == 0:
        raise ValueError("compute_metrics requires non-empty arrays")
    if pred.shape != actual.shape:
        raise ValueError(f"pred and actual shapes differ: {pred.shape} vs {actual.shape}")
    error = pred - actual
    nonzero = actual != 0.0
    mape = (
        float(np.mean(np.abs(error[nonzero]) / np.abs(actual[nonzero]))) * 100
        if nonzero.any()
        else 0.0
    )
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape": mape,
    }
