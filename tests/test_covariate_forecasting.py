"""Tests for the refactored covariate_forecasting package.

The heavy models (Timestral, GRU) are stubbed out: these tests cover the
orchestration, frequency inference, metrics, the GRU cache and the
secondary covariate extension, which is where the refactor changed behavior.
"""

import datetime

import numpy as np
import polars as pl
import pytest

from workflow.covariate_forecasting.frequency import FrequencyResolver, normalize_freq
from workflow.covariate_forecasting.gru_cache import GruCache
from workflow.covariate_forecasting.metrics import compute_metrics
from workflow.covariate_forecasting.pipeline import CovariateForecastPipeline
from workflow.covariate_forecasting.primary import PrimaryForecaster
from workflow.covariate_forecasting.secondary import SecondaryForecaster


def _monthly_frame(n=10, group=None):
    end = pl.date(2024, 1, 1).dt.offset_by(f"{n - 1}mo")
    dates = pl.select(pl.date_range(datetime.date(2024, 1, 1), end, "1mo")).to_series()
    data = {"date": dates, "y": np.arange(n, dtype=np.float64) + 1.0, "IS_WEEKEND": np.zeros(n)}
    if group is not None:
        data["grp"] = [group] * n
    return pl.DataFrame(data)


def _make_pipeline(**overrides):
    kwargs = dict(
        target="y", date_col="date", covariates=("IS_WEEKEND",), horizon=3, n_val=0.5, verbose=False
    )
    kwargs.update(overrides)
    return CovariateForecastPipeline(**kwargs)


class _FakePrimary:
    def forecast(self, frame, target, date_col, covariates, h):
        return np.arange(1, h + 1, dtype=np.float64)


def _stub_primary(pipeline):
    pipeline._primary = _FakePrimary()
    return pipeline


# -- frequency / metrics / gru cache / primary -----------------------------
def test_normalize_freq_aliases_and_unknown():
    assert normalize_freq("MS") == "1mo"
    assert normalize_freq("W") == "1w"
    assert normalize_freq("1mo") == "1mo"
    assert normalize_freq(None) is None
    with pytest.raises(ValueError, match="unknown freq"):
        normalize_freq("fortnightly")


def test_future_dates_exclude_last_date():
    dates = _monthly_frame(12)["date"]
    assert FrequencyResolver("1mo").future_dates(dates, 2).to_list() == [
        datetime.date(2025, 1, 1),
        datetime.date(2025, 2, 1),
    ]
    with pytest.raises(ValueError):
        FrequencyResolver("1mo").future_dates(dates, 0)


def test_compute_metrics_returns_rmse_and_wape():
    m = compute_metrics([1, 2, 100], [1, 2, 0])
    assert set(m) == {"rmse", "wape"}
    assert m["rmse"] == pytest.approx(np.sqrt(10000 / 3))
    # WAPE weights errors by the total actuals instead of per-point
    assert m["wape"] == pytest.approx(100 / 3 * 100)
    assert compute_metrics([2.0], [1.0])["wape"] == pytest.approx(100.0)
    # all-zero actuals: WAPE degrades to 0.0 instead of exploding
    assert compute_metrics([1.0, 2.0], [0.0, 0.0])["wape"] == 0.0
    with pytest.raises(ValueError):
        compute_metrics([], [])


def test_gru_cache_memory_and_missing_disk(tmp_path):
    cache = GruCache(root=tmp_path)
    assert cache.get("x") is None
    cache.put("x", "model", 7)
    assert cache.get("x") == ("model", 7)
    assert cache.lock_for("x") is cache.lock_for("x")
    assert cache.find(cache.disk_path("x"), np.zeros(10, dtype=np.float32), 2, 5) == (None, -1)
    assert GruCache(root=None).disk_path("x") is None


def test_primary_min_max_and_forecast(monkeypatch):
    pf = PrimaryForecaster(model_id="dummy")
    norm, lo, scale = pf.min_max(np.array([2.0, 4.0, 6.0]))
    assert (norm.tolist(), lo, scale) == ([0.0, 0.5, 1.0], 2.0, 4.0)
    monkeypatch.setattr(pf, "predict", lambda y, cov, h: np.arange(1, h + 1, dtype=np.float64))
    frame = _monthly_frame(6)
    future = pl.DataFrame(
        {
            "date": [datetime.date(2024, 7, 1), datetime.date(2024, 8, 1)],
            "y": [np.nan, np.nan],
            "IS_WEEKEND": [0.0, 0.0],
        }
    )
    out = pf.forecast(
        pl.concat([frame, future], how="diagonal_relaxed"), "y", "date", ("IS_WEEKEND",), h=2
    )
    assert out.tolist() == [1.0, 2.0]


# -- secondary / pipeline --------------------------------------------------
def test_extend_covariates_weekend_from_calendar():
    sec = SecondaryForecaster(method="gru", log=lambda _msg: None)
    hist = _monthly_frame(4)
    future = pl.Series([datetime.date(2024, 5, 4), datetime.date(2024, 5, 5)])  # Sat, Sun
    out = sec.extend_covariates(hist, future, ("IS_WEEKEND",), "date", "y")
    assert out.height == 6
    assert out["IS_WEEKEND"].tail(2).to_list() == [1.0, 1.0]
    assert out["y"].tail(2).is_nan().all()


def test_pipeline_init_validation():
    with pytest.raises(ValueError, match="secondary_method"):
        _make_pipeline(secondary_method="bogus")
    with pytest.raises(ValueError, match="horizon"):
        _make_pipeline(horizon=0)
    with pytest.raises(ValueError, match="n_val"):
        _make_pipeline(n_val=0.0)
    with pytest.raises(ValueError, match="unknown freq"):
        _make_pipeline(freq="fortnightly")


def test_forecast_returns_future_rows_with_covariates():
    pipe = _stub_primary(_make_pipeline())
    out = pipe.forecast(_monthly_frame(10))
    assert out.height == 3
    assert out["y"].to_list() == [1.0, 2.0, 3.0]
    assert out["date"].to_list() == [
        datetime.date(2024, 11, 1),
        datetime.date(2024, 12, 1),
        datetime.date(2025, 1, 1),
    ]
    assert "IS_WEEKEND" in out.columns


def test_forecast_rejects_empty_and_missing_columns():
    pipe = _stub_primary(_make_pipeline())
    with pytest.raises(ValueError, match="empty"):
        pipe.forecast(_monthly_frame(10).head(0))
    with pytest.raises(ValueError, match="missing required columns"):
        pipe.forecast(_monthly_frame(10).drop("IS_WEEKEND"))


def test_backtest_metrics_and_frame():
    pipe = _stub_primary(_make_pipeline(n_val=0.5))
    results = pipe.backtest(_monthly_frame(10))
    payload = results[None]
    # Walk-forward: last 5 rows evaluated, each one step ahead from the
    # real history; the fake primary always predicts 1.0 for h=1.
    assert payload["frame"].height == 5
    assert payload["frame"]["y_pred"].to_list() == [1.0] * 5
    assert payload["frame"]["y"].to_list() == [6.0, 7.0, 8.0, 9.0, 10.0]
    errors = [v - 1 for v in range(6, 11)]
    assert payload["metrics"]["rmse"] == pytest.approx(np.sqrt(np.mean([e**2 for e in errors])))
    assert payload["metrics"]["wape"] == pytest.approx(100 * sum(errors) / sum(range(6, 11)))


def test_backtest_default_n_val_1_evaluates_whole_series():
    """Regression: n_val=1.0 (the default) used to raise ValueError."""
    pipe = _stub_primary(_make_pipeline(n_val=1.0))
    assert pipe.n_val == 1.0
    results = pipe.backtest(_monthly_frame(100))
    payload = results[None]
    # Every row except the first is evaluated (start = max(1, 100 - 100)).
    assert payload["frame"].height == 99
    assert payload["frame"]["y"].to_list()[0] == 2.0
    errors = [v - 1 for v in range(2, 101)]
    assert payload["metrics"]["rmse"] == pytest.approx(np.sqrt(np.mean([e**2 for e in errors])))


def test_fourier_cache_reuses_fitted_model(monkeypatch):
    """Second projection of the same series must reuse the cached model."""
    import likelihood.models as lm
    import likelihood.tools as lt

    fits = {"count": 0}

    class _StubModel:
        def __init__(self, data):
            self.data = data

        def fit(self, sigma, mov):
            fits["count"] += 1

        def predict(self, h, save=False):
            return np.tile(self.data, (1, h))

    monkeypatch.setattr(lm, "FourierRegression", _StubModel)
    monkeypatch.setattr(lt, "get_period", lambda s: 0)

    sec = SecondaryForecaster(method="fourier", log=lambda _msg: None)
    series = np.sin(np.arange(60) / 5.0) * 10 + 40
    first = sec.forecast_one(series, 3)
    assert fits["count"] > 0
    fits_after_first = fits["count"]
    second = sec.forecast_one(series, 3)
    assert fits["count"] == fits_after_first  # no refit on cache hit
    assert np.array_equal(first, second)
    assert len(sec._fourier_cache) == 1
    # A different series must miss the cache.
    sec.forecast_one(series + 1.0, 3)
    assert len(sec._fourier_cache) == 2


def test_backtest_one_reports_step_count():
    """_backtest_one calls on_step exactly once per walk-forward step."""
    import workflow.covariate_forecasting.pipeline as mod
    from workflow.covariate_forecasting.primary import PrimaryForecaster

    class _FakePrimary(PrimaryForecaster):
        def __init__(self, **kw):
            pass

        def forecast(self, frame, target, date_col, covariates, h=21):
            return np.full(h, float(frame[target].drop_nans().tail(1)[0]))

    original = mod.PrimaryForecaster
    mod.PrimaryForecaster = _FakePrimary
    try:
        pipe = CovariateForecastPipeline(
            target="y", date_col="date", covariates=("IS_WEEKEND",), secondary_method="fourier"
        )
        hist = _monthly_frame(10)
        ticks = []
        pipe._backtest_one(hist, None, 1.0, on_step=lambda: ticks.append(None))
        assert len(ticks) == 9  # rows 1..9 evaluated
    finally:
        mod.PrimaryForecaster = original


def test_clear_cache_removes_cached_models(tmp_path):
    """clear_cache=True wipes the GRU disk cache before forecast/backtest."""
    import workflow.covariate_forecasting.pipeline as mod
    from workflow.covariate_forecasting.primary import PrimaryForecaster

    class _FakePrimary(PrimaryForecaster):
        def __init__(self, **kw):
            pass

        def forecast(self, frame, target, date_col, covariates, h=21):
            return np.full(h, float(frame[target].drop_nans().tail(1)[0]))

    # seed a fake GRU cache directory on disk
    cache_dir = tmp_path / "hub"
    gru_dir = cache_dir / "gru_cache" / "MEAN_7D"
    gru_dir.mkdir(parents=True)
    stale = gru_dir / "T10.keras"
    stale.write_bytes(b"stale model")

    original = mod.PrimaryForecaster
    mod.PrimaryForecaster = _FakePrimary
    try:
        pipe = CovariateForecastPipeline(
            target="y",
            date_col="date",
            covariates=("IS_WEEKEND",),
            secondary_method="fourier",
            cache_dir=str(cache_dir),
            clear_cache=True,
        )
        # manual reset also works
        pipe.reset_cache()
        assert not (cache_dir / "gru_cache").exists()

        # ...and forecast() clears it again even if re-created
        (cache_dir / "gru_cache").mkdir(parents=True)
        stale = cache_dir / "gru_cache" / "x.keras"
        stale.write_bytes(b"stale model")
        out = pipe.forecast(_monthly_frame(6))
        assert out.height == pipe.horizon  # 1 group x horizon rows
        assert not (cache_dir / "gru_cache").exists()
    finally:
        mod.PrimaryForecaster = original


def test_backtest_and_plot_accept_per_call_n_val():
    """backtest()/plot_evaluation() accept n_val, validated and applied."""
    import workflow.covariate_forecasting.pipeline as mod
    from workflow.covariate_forecasting.primary import PrimaryForecaster

    class _FakePrimary(PrimaryForecaster):
        def __init__(self, **kw):
            pass

        def forecast(self, frame, target, date_col, covariates, h=21):
            return np.full(h, float(frame[target].drop_nans().tail(1)[0]))

    original = mod.PrimaryForecaster
    mod.PrimaryForecaster = _FakePrimary
    try:
        pipe = _make_pipeline(n_val=1.0)
        # per-call n_val=0.3 on a 10-row frame -> last 3 rows evaluated
        res = pipe.backtest(_monthly_frame(10), n_val=0.3)
        assert res[None]["frame"].height == 3
        # full-table backtest restricted to 30% via n_val
        assert pipe.backtest(_monthly_frame(10), n_val=0.3)[None]["metrics"] is not None
        # invalid values rejected
        for bad in (0, 1.5, "abc", -0.1):
            with pytest.raises(ValueError):
                pipe.backtest(_monthly_frame(10), n_val=bad)
        # None falls back to the pipeline n_val
        assert pipe.backtest(_monthly_frame(10))[None]["frame"].height == 9
        # plot_evaluation validates n_val too
        with pytest.raises(ValueError):
            pipe.plot_evaluation(_monthly_frame(10), n_val=2.0)
        fig = pipe.plot_evaluation(_monthly_frame(10), n_val=0.3)
        assert fig is not None
    finally:
        mod.PrimaryForecaster = original


def test_plot_evaluation_n_val_only_affects_backtest_panel():
    """n_val must not truncate the first panel (history + forecast)."""
    import matplotlib

    matplotlib.use("Agg")
    import workflow.covariate_forecasting.pipeline as mod

    class _FakePrimary(mod.PrimaryForecaster):
        def __init__(self, **kw):
            pass

        def forecast(self, frame, target, date_col, covariates, h=21):
            return np.full(h, 1.0)

    original = mod.PrimaryForecaster
    mod.PrimaryForecaster = _FakePrimary
    try:
        pipe = _make_pipeline(n_val=0.9)
        frame = _monthly_frame(10)
        bt = pipe.backtest(frame, n_val=0.3)
        fig = pipe.plot_evaluation(frame, bt=bt, n_val=0.3)
        ax1, ax2 = fig.axes
        # panel 1 spans the full history regardless of n_val
        full_span = ax1.get_xlim()[1] - ax1.get_xlim()[0]
        assert full_span > 200  # ~10 months, not truncated to 30%
        # panel 2 reflects the per-call n_val in its title
        assert "30%" in ax2.get_title(loc="left")
        plt_close = matplotlib.pyplot.close
        plt_close(fig)
    finally:
        mod.PrimaryForecaster = original


def test_exact_mean7_replaces_projected_future_rows():
    """MEAN_7D future rows are replaced by the exact rolling mean.

    Regression: polars can hand out read-only column views, so the
    replacement must build a fresh array.
    """
    import workflow.covariate_forecasting.pipeline as mod

    class _FakePrimary(mod.PrimaryForecaster):
        def __init__(self, **kw):
            pass

        def forecast(self, frame, target, date_col, covariates, h=21):
            return np.full(h, 1.0)

    original = mod.PrimaryForecaster
    mod.PrimaryForecaster = _FakePrimary
    try:
        pipe = _make_pipeline(covariates=["IS_WEEKEND", "MEAN_7D"], horizon=2)
        hist = pl.DataFrame(
            [
                pl.Series(
                    "date",
                    np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]"),
                ),
                pl.Series("y", np.array([1.0, 2.0, 3.0])),
                pl.Series("IS_WEEKEND", np.zeros(3)),
                pl.Series("MEAN_7D", np.array([1.0, 1.5, 2.0])),
            ]
        )
        preds, future = pipe._forecast_group(hist, 2, None)
        # row 0: mean of last 7 known = mean([1,2,3]) = 2.0
        # row 1: mean of [1,2,3, pred0=1] = 7/4 = 1.75
        assert future["MEAN_7D"].to_list() == pytest.approx([2.0, 1.75])
        assert preds.tolist() == [1.0, 1.0]
    finally:
        mod.PrimaryForecaster = original
