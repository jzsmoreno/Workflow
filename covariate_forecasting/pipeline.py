"""Two-stage forecasting pipeline: secondary covariate projection + Timestral target."""

from __future__ import annotations

import numpy as np
import polars as pl
import torch

from .covariates import DEFAULT_COVARIATES, build_covariate_expr
from .plots import plot_evaluation

#: polars `every=` value per pandas freq alias.
_FREQ_MAP = {"MS": "1mo", "ME": "1mo"}

#: (polars interval, max median gap in days) candidates for frequency inference.
_FREQ_CANDIDATES = (("1d", 1), ("1w", 7), ("1mo", 31), ("3mo", 92), ("1y", 366))


class CovariateForecastPipeline:
    """Forecast a target with Timestral, projecting covariates with a secondary model.

    The pipeline works per group (e.g. store key): covariate features are
    projected into the future with FourierRegression (IS_WEEKEND is derived
    from the calendar instead) and the target is forecast with Timestral using
    the whole historical series as context.
    """

    def __init__(
        self,
        target: str,
        date_col: str,
        covariates=DEFAULT_COVARIATES,
        group_by: str | None = None,
        horizon: int = 21,
        n_val: float = 1.0,
        freq: str | None = None,
        model_id: str = "mistralai/Timestral-209M",
        local_files_only: bool = True,
        device: str = "cpu",
        cache_dir: str | None = None,
    ) -> None:
        """Initialize the pipeline configuration.

        Parameters
        ----------
        target : `str`
            Name of the target column.
        date_col : `str`
            Name of the date column.
        covariates : sequence of `str`, default `DEFAULT_COVARIATES`
            Covariate columns expected in the table.
        group_by : `str` or `None`, default `None`
            Group column; one model fit per group.
        horizon : `int`, default `21`
            Number of future steps to forecast.
        n_val : `float`, default `1.0`
            Proportion of each group used in the backtest.
        freq : `str` or `None`, default `None`
            pandas-style frequency alias; when `None` it is inferred from the
            median gap between consecutive dates (day, week, month, quarter
            or year).
        model_id : `str`, default `mistralai/Timestral-209M`
            Identifier of the primary model.
        local_files_only : `bool`, default `True`
            Load the model from the local cache only.
        device : `str`, default `cpu`
            Torch device for inference.
        cache_dir : `str` or `None`, default `None`
            Hugging Face cache directory for model weights.
        """
        self.target = target
        self.date_col = date_col
        self.covariates = tuple(covariates)
        self.group_by = group_by
        self.horizon = horizon
        self.n_val = n_val
        self.freq = None if freq is None else _FREQ_MAP.get(freq, freq)
        self._freq_resolved = None
        self.model_id = model_id
        self.local_files_only = local_files_only
        self.device = device
        self.cache_dir = cache_dir
        self._forecaster = None

    @property
    def forecaster(self):
        """Lazily load the primary model (Timestral).

        Returns
        -------
        TimestralForecaster
            The loaded primary forecasting model.
        """
        if self._forecaster is None:
            from timestral import TimestralForecaster

            kwargs = dict(device=self.device)
            if self.cache_dir is not None:
                kwargs["cache_dir"] = self.cache_dir
            self._forecaster = TimestralForecaster.from_pretrained(
                self.model_id, local_files_only=self.local_files_only, **kwargs
            )
        return self._forecaster

    def _infer_freq(self, dates: pl.Series) -> str:
        """Infer the sampling interval from the median gap between dates.

        Parameters
        ----------
        dates : `pl.Series`
            Historical dates of the series.

        Returns
        -------
        freq : `str`
            Polars interval label (e.g. `1d`, `1w`, `1mo`, `3mo`, `1y`).
        """
        gaps = dates.sort().diff().drop_nulls().dt.total_days()
        if gaps.len() == 0:
            return "1mo"
        median_gap = float(np.median(gaps))
        for interval, max_gap in _FREQ_CANDIDATES:
            if median_gap <= max_gap * 1.5:
                return interval
        return "1y"

    def _resolve_freq(self, dates: pl.Series) -> str:
        """Return the effective frequency, inferring it from `dates` on first use.

        Parameters
        ----------
        dates : `pl.Series`
            Historical dates of the series.

        Returns
        -------
        freq : `str`
            Polars interval label used for the future date range.
        """
        if self.freq is not None:
            return self.freq
        if self._freq_resolved is None:
            self._freq_resolved = self._infer_freq(dates)
        return self._freq_resolved

    def _future_dates(self, dates: pl.Series, h: int) -> pl.Series:
        """Build the future date series.

        Parameters
        ----------
        dates : `pl.Series`
            Historical dates of the series.
        h : `int`
            Number of future steps.

        Returns
        -------
        pl.Series
            `h` dates strictly after the last historical date.
        """
        freq = self._resolve_freq(dates)
        last_date = dates.sort()[-1]
        suffix, mult = {
            "1d": ("d", 1),
            "1w": ("w", 1),
            "1mo": ("mo", 1),
            "3mo": ("mo", 3),
            "1y": ("y", 1),
        }[freq]
        end = pl.Series([last_date]).dt.offset_by(f"{h * mult}{suffix}")[0]
        return pl.select(pl.date_range(last_date, end, freq, closed="right")).to_series()

    def _extend_covariates(
        self, cov_mat: np.ndarray, h: int, future_dates: pl.Series
    ) -> np.ndarray:
        """Extend covariates from (n_cov, T) to (n_cov, T + h).

        IS_WEEKEND is computed directly from the calendar; the remaining
        covariates are projected by the secondary model (FourierRegression).

        Parameters
        ----------
        cov_mat : `np.ndarray`
            Historical covariate matrix of shape (n_cov, T).
        h : `int`
            Number of future steps to append.
        future_dates : `pl.Series`
            Future dates corresponding to the appended steps.

        Returns
        -------
        np.ndarray
            Extended matrix of shape (n_cov, T + h).
        """
        forecasts = []
        for i, name in enumerate(self.covariates):
            if name == "IS_WEEKEND":
                fc = (future_dates.dt.weekday() >= 6).to_numpy().astype(np.float64)
            else:
                fc = self._secondary_forecast(cov_mat[i], h)
            forecasts.append(fc)
        return np.concatenate([cov_mat, np.stack(forecasts, axis=0)], axis=1)

    def _secondary_forecast(self, series: np.ndarray, h: int) -> np.ndarray:
        """Project h steps ahead for one covariate with FourierRegression.

        It denoises the series with FFT (sigma computed from the data as the
        roughness ratio) and trains ARIMA on sliding windows, so the projection
        starts from the last real value (no drift or divergence). The window
        size is chosen between the dominant period detected by `get_period`
        and the default window; both candidates are trained on the first 80%
        of the series, compared by MAE on the remaining 20%, and the winner
        is refit on the full series.

        Parameters
        ----------
        series : `np.ndarray`
            Historical values of one covariate.
        h : `int`
            Number of future steps.

        Returns
        -------
        np.ndarray
            Array of shape (h,) with the projected values.
        """
        from likelihood.models import FourierRegression
        from likelihood.tools import get_period

        if len(series) < 2 or np.std(series) == 0.0:
            return np.full(h, series[-1])
        try:
            sigma = float(np.clip(np.std(np.diff(series)) / np.std(series), 0.0, 1.0))
            n = max(5, int(len(series) * 0.8))
            try:
                period = int(get_period(series))
            except Exception:
                period = 0
            movs = [m for m in (period, 200) if 2 <= m <= n - 1]
            if not movs:
                movs = [min(200, n - 1)]
            best_mov, best_mae = None, float("inf")
            for mov in movs:
                model = FourierRegression(series[:n][None, :])
                model.fit(sigma=sigma, mov=mov)
                pred = model.predict(len(series) - n, save=False)[0][-(len(series) - n) :]
                actual = series[n:]
                mae = float(np.mean(np.abs(pred - actual)))
                if mae < best_mae:
                    best_mae, best_mov = mae, mov
            model = FourierRegression(series[None, :])
            model.fit(sigma=sigma, mov=best_mov)
            return model.predict(h, save=False)[0, -h:]
        except Exception:
            return np.full(h, series[-1])

    def _timestral_predict(self, y_hist: np.ndarray, cov_ext: np.ndarray, h: int) -> np.ndarray:
        """Forecast the target with Timestral using the whole series as context.

        Parameters
        ----------
        y_hist : `np.ndarray`
            Historical target values.
        cov_ext : `np.ndarray`
            Extended covariate matrix including the projected future steps.
        h : `int`
            Number of future steps.

        Returns
        -------
        np.ndarray
            Median forecast of shape (h,).
        """
        context_batch = y_hist[None, np.newaxis, :].astype(np.float32)
        covariate_batch = cov_ext[:, -(len(y_hist) + h) :][None, :, :].astype(np.float32)
        with torch.no_grad():
            forecast = self.forecaster.forecast(context_batch, h, known_covariates=covariate_batch)
        return forecast.median[0, 0, :].detach().cpu().numpy().astype(np.float64)

    def _project_group(self, sub: pl.DataFrame, h: int):
        """Project covariates and target h steps ahead for one group.

        Parameters
        ----------
        sub : `pl.DataFrame`
            Historical rows of one group.
        h : `int`
            Number of future steps.

        Returns
        -------
        future_dates : `pl.Series`
            Future dates.
        cov_ext : `np.ndarray`
            Extended covariate matrix.
        pred : `np.ndarray`
            Target forecast of shape (h,).
        """
        y_hist = sub[self.target].to_numpy().astype(np.float64)
        future_dates = self._future_dates(sub[self.date_col], h)
        cov_mat = np.stack([sub[c].to_numpy().astype(np.float64) for c in self.covariates], axis=0)
        cov_ext = self._extend_covariates(cov_mat, h, future_dates)
        pred = self._predict_target(y_hist, cov_ext, h)
        return future_dates, cov_ext, pred

    def _predict_target(self, y_hist: np.ndarray, cov_ext: np.ndarray, h: int) -> np.ndarray:
        """Predict the target with min-max normalization and 3-sigma clipping.

        Parameters
        ----------
        y_hist : `np.ndarray`
            Historical target values.
        cov_ext : `np.ndarray`
            Extended covariate matrix.
        h : `int`
            Number of future steps.

        Returns
        -------
        np.ndarray
            Clipped forecast of shape (h,).
        """
        y_norm, lo, scale = self._min_max(y_hist)
        pred = self._timestral_predict(y_norm, cov_ext, h) * scale + lo
        mu, sigma = float(np.mean(y_hist)), float(np.std(y_hist))
        return np.clip(pred, mu - 2.9 * sigma, mu + 2.9 * sigma)

    @staticmethod
    def _min_max(series: np.ndarray) -> tuple:
        """Normalize a series to [0, 1] and return the inverse-transform params.

        Parameters
        ----------
        series : `np.ndarray`
            Values to normalize.

        Returns
        -------
        normalized : `np.ndarray`
            Series scaled to [0, 1].
        lo : `float`
            Minimum used for the inverse transform.
        scale : `float`
            Range used for the inverse transform (1 if degenerate).
        """
        lo, hi = float(series.min()), float(series.max())
        scale = hi - lo
        if scale == 0.0:
            return np.zeros_like(series), lo, 1.0
        return (series - lo) / scale, lo, scale

    def forecast(self, df: pl.DataFrame) -> pl.DataFrame:
        """Forecast the target horizon steps ahead for every group.

        Parameters
        ----------
        df : `pl.DataFrame`
            Historical table with target, covariates and optional group column.

        Returns
        -------
        pl.DataFrame
            Table with `date_col`, `PREDICTION`, `IS_FORECAST_COVARIATE` and
            the group column when `group_by` is set.
        """
        rows = []
        for key, sub in self._groups(df):
            future_dates, _, pred = self._project_group(sub, self.horizon)
            frame = {
                self.date_col: future_dates,
                "PREDICTION": pred,
                "IS_FORECAST_COVARIATE": True,
            }
            if key is not None:
                frame = {self.group_by: key, **frame}
            rows.append(pl.DataFrame(frame))
        if self.group_by:
            return pl.concat(rows).sort(self.group_by, self.date_col)
        return pl.concat(rows)

    def backtest(self, df: pl.DataFrame) -> dict:
        """Walk-forward backtest over the last `n_val` proportion of the series.

        For each point, the context is the full history up to (but excluding)
        that point, the next step is projected with the primary model using the
        covariates projected from the past only, and the projection is compared
        against the real value. The window rolls forward one point at a time.

        Parameters
        ----------
        df : `pl.DataFrame`
            Historical table with target, covariates and optional group column.

        Returns
        -------
        dict
            Dictionary with `pred`, `actual`, `dates`, `group`, `mae`,
            `rmse` and `mape` entries.
        """
        pred_all, actual_all, dates_all, group_all = [], [], [], []
        for key, sub in self._groups(df):
            n_eval = max(1, int(round(sub.height * self.n_val)))
            start = max(1, sub.height - n_eval)
            preds, actuals, dates = [], [], []
            for i in range(start, sub.height):
                train = sub[:i]
                future_dates = self._future_dates(train[self.date_col], 1)
                cov_mat = np.stack(
                    [train[c].to_numpy().astype(np.float64) for c in self.covariates], axis=0
                )
                cov_ext = self._extend_covariates(cov_mat, 1, future_dates)
                y_hist = train[self.target].to_numpy().astype(np.float64)
                preds.append(self._predict_target(y_hist, cov_ext, 1)[0])
                actuals.append(sub[self.target][i])
                dates.append(future_dates[0])
            pred_all.append(np.array(preds, dtype=np.float64))
            actual_all.append(np.array(actuals, dtype=np.float64))
            dates_all.append(dates)
            group_all.append(np.full(len(preds), str(key)))
        pred = np.concatenate(pred_all)
        actual = np.concatenate(actual_all)
        flat_dates = [d for group in dates_all for d in group]
        nonzero = actual != 0.0
        mape = (
            float(np.mean(np.abs(pred[nonzero] - actual[nonzero]) / np.abs(actual[nonzero]))) * 100
        )
        return {
            "pred": pred,
            "actual": actual,
            "dates": pl.Series(self.date_col, flat_dates),
            "group": np.concatenate(group_all),
            "mae": float(np.mean(np.abs(pred - actual))),
            "rmse": float(np.sqrt(np.mean((pred - actual) ** 2))),
            "mape": mape,
        }

    def plot_evaluation(
        self,
        df: pl.DataFrame,
        result: pl.DataFrame,
        bt: dict | None = None,
        group: str | None = None,
    ):
        """Build the publication-quality evaluation figure (2 panels).

        Parameters
        ----------
        df : `pl.DataFrame`
            Historical table used to fit the models.
        result : `pl.DataFrame`
            Output of :meth:`forecast`.
        bt : `dict` or `None`, default `None`
            Output of :meth:`backtest`.
        group : `str` or `None`, default `None`
            Group value to plot; when set, only that group is shown and the
            backtest metrics are recomputed for it.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure with the target projection and walk-forward backtest panels.
        """
        sub = df.sort(self.date_col)
        if group is not None and self.group_by:
            sub = sub.filter(pl.col(self.group_by) == group)
            result = result.filter(pl.col(self.group_by) == group)
        hist_dates = sub[self.date_col].to_numpy()
        hist_target = sub[self.target].to_numpy().astype(np.float64)
        n_hist = len(hist_dates)
        fc_dates = result[self.date_col].to_numpy()
        cov_hist = {c: sub[c].to_numpy().astype(np.float64) for c in self.covariates}
        future_dates = self._future_dates(sub[self.date_col], self.horizon)
        cov_ext = self._extend_covariates(
            np.stack([cov_hist[c] for c in self.covariates], axis=0),
            self.horizon,
            future_dates,
        )
        cov_proj = {
            c: np.concatenate([cov_hist[c], cov_ext[i, n_hist:]])
            for i, c in enumerate(self.covariates)
        }
        if bt is not None and group is not None and "group" in bt:
            mask = bt["group"] == group
            bt = {
                "pred": bt["pred"][mask],
                "actual": bt["actual"][mask],
                "dates": bt["dates"].filter(pl.Series(mask)),
                "mae": float(np.mean(np.abs(bt["pred"][mask] - bt["actual"][mask]))),
                "rmse": float(np.sqrt(np.mean((bt["pred"][mask] - bt["actual"][mask]) ** 2))),
                "mape": float(
                    np.mean(
                        np.abs(bt["pred"][mask] - bt["actual"][mask])
                        / np.maximum(np.abs(bt["actual"][mask]), 1e-12)
                    )
                )
                * 100,
            }
        bt_dates = bt["dates"].to_numpy() if bt is not None else None
        return plot_evaluation(
            hist_dates=hist_dates,
            hist_target=hist_target,
            fc_dates=fc_dates,
            target_pred=result["PREDICTION"].to_numpy().astype(np.float64),
            cov_hist=cov_hist,
            cov_proj=cov_proj,
            bt=bt,
            bt_dates=bt_dates,
            n_val=self.n_val,
        )

    def _groups(self, df: pl.DataFrame):
        """Yield (group_key, sorted sub-table) for every group.

        Parameters
        ----------
        df : `pl.DataFrame`
            Table possibly containing the group column.

        Yields
        ------
        key : `str` or `None`
            Group value, or `None` when `group_by` is not set.
        sub : `pl.DataFrame`
            Rows of the group sorted by date.
        """
        if self.group_by is None:
            yield None, df.sort(self.date_col)
            return
        for key in sorted(df[self.group_by].unique().to_list()):
            yield key, df.filter(pl.col(self.group_by) == key).sort(self.date_col)
