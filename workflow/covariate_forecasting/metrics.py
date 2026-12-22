"""Backtest error metrics (RMSE / WAPE), shared by backtest and plots."""

from __future__ import annotations

import numpy as np


def compute_metrics(pred, actual) -> dict:
    """Compute RMSE and WAPE for paired prediction/actual arrays.

    WAPE (Weighted Absolute Percentage Error) is ``sum|error| / sum|actual|
    x 100``. Unlike point-wise percentage errors it is insensitive to
    near-zero actuals, which makes it the preferred headline metric for
    intermittent or low-volume demand; it is reported as 0.0 when the total
    actuals is zero.

    Parameters
    ----------
    pred, actual : array-like
        Forecast and realized values of equal length.

    Returns
    -------
    dict
        ``{"rmse": float, "wape": float}`` (WAPE in percent).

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
    abs_actual = np.abs(actual).sum()
    wape = float(np.abs(error).sum() / abs_actual * 100) if abs_actual > 0 else 0.0
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape": wape,
    }
