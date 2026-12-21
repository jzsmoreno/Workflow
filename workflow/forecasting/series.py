"""Series preprocessing and multi-step forecasting utilities."""

import numpy as np
import pandas as pd


def create_index(data_series, start="2018"):
    """Create a monthly datetime index for a time series array."""
    n = data_series.shape[1]
    stop = np.datetime64("2018") + np.timedelta64(n, "M")
    date = np.arange(start + "-01", stop, dtype="datetime64[M]")
    return date


def convert_to_df(data_series):
    """Convert a 2D time series array to a dataframe with a monthly index."""
    return pd.DataFrame(data_series[:, :].T, index=create_index(data_series))


def create_train_test_set(data_series, p_train=0.7, steps=4):
    """
    Divide a set of time series (2D) into training and test sets, splitting by rows (series).

    Parameters
    ----------
    - data_series: ndarray or array-like of shape (n_series, n_steps)
    - p_train: float, proportion of series used for training
    - steps: int, number of steps to predict (at the end of each series)

    Returns
    -------
    - train: [x_train, y_train]
    - test: [x_test, y_test]
    """
    n_series, n_steps = data_series.shape

    n_train = int(n_series * p_train)

    # Training set
    x_train = data_series[:n_train, :-steps]
    y_train = data_series[:n_train, -steps:]

    # Test set
    x_test = data_series[n_train:, :-steps]
    y_test = data_series[n_train:, -steps:]

    return [x_train, y_train], [x_test, y_test]


def forecasting(model, train, m, scaler):
    """
    Run multi-step-ahead forecasting with a trained model.

    At each iteration the model is fed the LAST ``n`` timesteps of the
    (augmented) series and predicts the next ``steps`` values; the prediction
    is appended and the process repeats until the series reaches ``m``
    timesteps.

    Parameters
    ----------
    - model: trained model with a ``.predict`` interface
    - train: input window of shape (n_series, n, 1) (or (n_series, n))
    - m: int, target series length (number of timesteps to reach)
    - scaler: DataScaler used to rescale the data before training

    Returns
    -------
    ndarray of shape (n_series, m), predictions rescaled back to the
    original data space
    """
    data_pred = np.copy(train)
    if data_pred.ndim == 2:
        data_pred = data_pred[:, :, np.newaxis]
    n = data_pred.shape[1]

    while data_pred.shape[1] < m:
        # Feed the last ``n`` timesteps (the window the model was trained on).
        y_pred_one = model.predict(data_pred[:, -n:], verbose=0)
        data_pred = np.concatenate([data_pred, y_pred_one[:, :, np.newaxis]], axis=1)

    data_pred = data_pred[:, :m, 0]
    series_pred = scaler.scale(np.copy(data_pred))
    return series_pred
