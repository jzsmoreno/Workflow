"""Publication-quality evaluation plots for the forecasting pipeline."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

#: Okabe-Ito palette (colorblind-safe, easy to distinguish).
COLOR_TARGET = "#0072B2"
COLOR_BT = "#D55E00"
COLOR_UP = "#2E7D32"
COLOR_DOWN = "#C62828"


def _shade_forecast(ax, split_x, end_x):
    ax.axvspan(split_x, end_x, color="gray", alpha=0.08, zorder=0)


def plot_evaluation(
    hist_dates,
    hist_target,
    fc_dates,
    target_pred,
    bt=None,
    bt_dates=None,
    n_val=1.0,
):
    """Build the 2-panel evaluation figure.

    Parameters
    ----------
    hist_dates, hist_target : DatetimeIndex, np.ndarray
        Historical dates and target values.
    fc_dates, target_pred : DatetimeIndex, np.ndarray, or None
        Forecast dates and projected target (Timestral, primary model).
        When `None` the projection panel shows the history only.
    bt : dict or None, default `None`
        Backtest results with keys ``pred``, ``actual``, ``rmse`` and
        ``wape``.
    bt_dates : DatetimeIndex or None, default `None`
        Dates of the backtest points; falls back to ``fc_dates``.
    n_val : float, default `1.0`
        Proportion of points used in the backtest, shown in the backtest
        panel title.

    Returns
    -------
    fig : `matplotlib.figure.Figure`
        Figure with the target projection and walk-forward backtest panels.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150, constrained_layout=True)
    split_x = hist_dates[-1]
    has_forecast = fc_dates is not None and target_pred is not None

    ax = axes.flat[0]
    ax.plot(hist_dates, hist_target, lw=1.4, color=COLOR_TARGET, label="target (history)")
    if has_forecast:
        ax.plot(
            fc_dates,
            target_pred,
            lw=1.8,
            color=COLOR_DOWN,
            label="forecast (Timestral, primary model)",
        )
    ax.axvline(split_x, color="gray", ls=":", lw=1)
    if has_forecast:
        _shade_forecast(ax, split_x, fc_dates[-1])
        ax.annotate(
            "forecast →",
            xy=(split_x, 0.03),
            xycoords=("data", "axes fraction"),
            xytext=(4, 0),
            textcoords="offset points",
            color="gray",
            fontsize=8,
            va="bottom",
        )
    ax.set_title(
        "Target projection (primary model: Timestral)", fontsize=11, fontweight="bold", loc="left"
    )
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.3)
    ax.margins(y=0.05)

    ax = axes.flat[1]
    if bt is not None:
        bt_d = bt_dates if bt_dates is not None else fc_dates
        actual = np.asarray(bt["actual"], dtype=np.float64)
        pred = np.asarray(bt["pred"], dtype=np.float64)
        over = float(np.mean(pred >= actual)) * 100
        under = float(np.mean(pred < actual)) * 100
        ax.fill_between(
            bt_d,
            actual.min(),
            actual,
            color=COLOR_TARGET,
            alpha=0.12,
            interpolate=True,
            label="target real (trend)",
        )
        ax.plot(bt_d, actual, lw=1.2, color=COLOR_TARGET, label="target real")
        ax.plot(bt_d, pred, lw=1.6, color=COLOR_BT, label="projection (walk-forward)")
        ax.fill_between(
            bt_d,
            actual,
            pred,
            where=pred >= actual,
            color=COLOR_UP,
            alpha=0.35,
            label="overestimation",
        )
        ax.fill_between(
            bt_d,
            actual,
            pred,
            where=pred < actual,
            color=COLOR_DOWN,
            alpha=0.35,
            label="underestimation",
        )
        ax.text(
            0.98,
            0.95,
            f"RMSE = {bt['rmse']:.3f}\n"
            f"WAPE = {bt.get('wape', float('nan')):.1f}%\n"
            f"overestimation = {over:.0f}%\nunderestimation = {under:.0f}%",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85, edgecolor="gray"),
        )
        pct = int(round(n_val * 100))
        ax.set_title(
            f"Walk-forward backtest ({pct}% of points)", fontsize=11, fontweight="bold", loc="left"
        )
    else:
        ax.text(
            0.5, 0.5, "no backtest", transform=ax.transAxes, ha="center", va="center", color="gray"
        )
        ax.set_title("Backtest", fontsize=11, fontweight="bold", loc="left")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.3)
    ax.margins(y=0.05)

    for ax in axes.flat:
        ax.tick_params(axis="x", rotation=45, labelsize=10)
        ax.set_ylabel("value", fontsize=10)

    fig.suptitle("Covariate-augmented forecasting evaluation", fontsize=13, fontweight="bold")
    return fig
