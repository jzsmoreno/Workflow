"""Two-stage forecasting pipeline: secondary covariate projection + Timestral target."""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

from .covariates import DEFAULT_COVARIATES
from .frequency import FrequencyResolver
from .metrics import compute_metrics
from .plots import plot_evaluation
from .primary import PrimaryForecaster
from .secondary import SECONDARY_METHODS, SecondaryForecaster


class CovariateForecastPipeline:
    """Forecast a target with Timestral, projecting covariates secondarily.

    The pipeline works per group (e.g. store key): covariate features are
    projected into the future with the secondary model selected by
    ``secondary_method`` (IS_WEEKEND is derived from the calendar instead)
    and the target is forecast with Timestral using the whole historical
    series as context.
    """

    def __init__(
        self,
        target: str,
        date_col: str,
        covariates=DEFAULT_COVARIATES,
        group_by: str | None = None,
        horizon: int = 21,
        n_val: float = 0.2,
        freq: str | None = None,
        model_id: str = "mistralai/Timestral-209M",
        local_files_only: bool = True,
        device: str = "cpu",
        cache_dir: str | None = None,
        secondary_method: str = "gru",
        npoints: int = 14,
        gru_epochs: int = 500,
        warm_epochs: int | None = None,
        clear_cache: bool = False,
        verbose: bool = True,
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
        n_val : `float`, default `0.2`
            Proportion of each group used as the walk-forward backtest
            evaluation window (at least one row). `1.0` evaluates the whole
            series, starting from the second row.
        freq : `str` or `None`, default `None`
            pandas-style frequency alias; when `None` it is inferred from the
            median gap between consecutive dates (day, week, month, quarter
            or year).
        model_id : `str`, default `"mistralai/Timestral-209M"`
            Identifier of the primary model.
        local_files_only : `bool`, default `True`
            Load the model from the local cache only.
        device : `str`, default `"cpu"`
            Torch device for inference.
        cache_dir : `str` or `None`, default `None`
            Hugging Face cache directory for model weights.
        secondary_method : `str`, default `"gru"`
            Secondary model used to project the covariates: `"fourier"`
            (FourierRegression) or `"gru"` (a SimpleNetGRU trained per
            covariate, cached in memory and, when `cache_dir` is set, on
            disk).
        npoints : `int`, default `14`
            Chunk length of the GRU training windows: the covariate series is
            split in chunks of `npoints` points, the first chunk is the input
            and the following `npoints` points the target, and so on, so the
            network learns the continuation of the series from different
            parts.
        gru_epochs : `int`, default `500`
            Number of training epochs of the per-covariate SimpleNetGRU.
        warm_epochs : `int` or `None`, default `None`
            Epochs used to re-fit the cached GRU at each backtest step.
            `None` derives a light value from `gru_epochs` (`// 20`, min 2);
            `0` reuses the cached model without re-fitting it (fastest).
        clear_cache : `bool`, default `True`
            When `True`, delete every cached secondary model (the GRU
            on-disk cache directory and both in-memory caches) at the start
            of :meth:`forecast` / :meth:`backtest`, so nothing from a
            previous run is reused.
        verbose : `bool`, default `True`
            Whether to print progress messages describing the current stage.
        """

        if not target or not isinstance(target, str):
            raise ValueError(f"target must be a non-empty str, got {target!r}")
        if not date_col or not isinstance(date_col, str):
            raise ValueError(f"date_col must be a non-empty str, got {date_col!r}")
        if horizon is None or int(horizon) < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon!r}")
        n_val = self._validate_n_val(n_val)
        if secondary_method not in SECONDARY_METHODS:
            raise ValueError(
                f"unknown secondary_method: {secondary_method!r}; "
                f"expected one of {SECONDARY_METHODS}"
            )
        if int(gru_epochs) < 1:
            raise ValueError(f"gru_epochs must be >= 1, got {gru_epochs!r}")
        if warm_epochs is not None and int(warm_epochs) < 0:
            raise ValueError(f"warm_epochs must be >= 0 or None, got {warm_epochs!r}")
        covariates = tuple(covariates or DEFAULT_COVARIATES)
        if target in covariates or date_col in covariates:
            raise ValueError(f"covariates must not include target/date_col: {covariates}")
        if group_by is not None and group_by in covariates:
            raise ValueError(f"group_by must not be a covariate: {group_by!r}")
        self.target = target
        self.date_col = date_col
        self.covariates = covariates
        self.group_by = group_by
        self.horizon = int(horizon)
        self.n_val = float(n_val)
        self.secondary_method = secondary_method
        self.npoints = max(2, int(npoints))
        self.gru_epochs = int(gru_epochs)
        #: Epochs used to re-fit the cached GRU at each backtest step;
        #: `None` derives a light value from `gru_epochs` (// 20, min 2).
        #: `0` reuses the cached model without re-fitting it at all.
        self.warm_epochs = None if warm_epochs is None else int(warm_epochs)
        self.clear_cache = bool(clear_cache)
        self.verbose = bool(verbose)
        self._quiet = False
        self.frequency = FrequencyResolver(freq)
        self._primary = PrimaryForecaster(
            model_id=model_id,
            local_files_only=local_files_only,
            device=device,
            cache_dir=cache_dir,
        )
        self._secondary = SecondaryForecaster(
            method=secondary_method,
            npoints=self.npoints,
            gru_epochs=self.gru_epochs,
            warm_epochs=self.warm_epochs,
            gru_cache_root=Path(cache_dir) / "gru_cache" if cache_dir else None,
            log=self._log,
        )

    # -- shared helpers ---------------------------------------------------
    def reset_cache(self) -> None:
        """Delete all cached secondary models from the current run.

        Removes the GRU on-disk cache directory (when `cache_dir` was set),
        the GRU in-memory cache and the Fourier in-memory cache. Timestral
        weights are untouched. Called automatically at the start of
        :meth:`forecast` / :meth:`backtest` when `clear_cache=True`.
        """
        self._secondary.clear_cache()

    def _log(self, msg: str, force: bool = False) -> None:
        """Print a progress message when ``verbose`` (or when ``force``)."""
        if self.verbose and (force or not self._quiet):
            print(msg)

    def _validate_frame(self, df: pl.DataFrame) -> None:
        """Check that the input frame has the columns and rows needed."""
        if df.height == 0:
            raise ValueError("input dataframe is empty")
        required = [self.target, self.date_col, *self.covariates]
        if self.group_by is not None:
            required.append(self.group_by)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"missing required columns: {missing}")
        if df[self.date_col].null_count() > 0 or df[self.target].null_count() > 0:
            raise ValueError(f"{self.date_col} and {self.target} must not contain nulls")

    def _split_groups(self, df: pl.DataFrame) -> list[tuple[object, pl.DataFrame]]:
        """Split a frame into (key, sorted frame) pairs, one per group.

        Groups with fewer than two rows are dropped (a single point has no
        history to forecast from). Returns one ``(None, frame)`` when no
        grouping is configured.
        """
        if self.group_by is None:
            return [(None, df.sort(self.date_col))]
        out = []
        for key, group in df.partition_by(self.group_by, as_dict=True).items():
            if group.height < 2:
                self._log(f"  skipping group {key!r}: only {group.height} row(s)")
                continue
            # polars returns single-column grouping keys as 1-tuples; unwrap
            # them so group labels stay scalar (and comparable).
            if isinstance(key, tuple) and len(key) == 1:
                key = key[0]
            out.append((key, group.sort(self.date_col)))
        return out

    def _future_dates(self, dates: pl.Series, h: int) -> pl.Series:
        return self.frequency.future_dates(dates, h)

    def _extend_covariates(self, hist: pl.DataFrame, future_dates: pl.Series, name) -> pl.DataFrame:
        return self._secondary.extend_covariates(
            hist, future_dates, self.covariates, self.date_col, self.target, name=name
        )

    def _forecast_group(self, hist: pl.DataFrame, h: int, name) -> tuple[np.ndarray, pl.DataFrame]:
        """Forecast one group: project covariates, then run Timestral.

        Returns ``(predictions, future_frame)`` where `future_frame` holds
        the `h` future rows (dates plus projected covariates, target `NaN`).

        When ``MEAN_7D`` is among the covariates it is the rolling mean of the
        target itself, so its projected values are replaced by the exact
        rolling mean over the known history followed by the point forecasts
        (a second Timestral pass feeds the corrected covariate back in). This
        removes the projection error of that covariate, which is what the
        primary model actually consumes.
        """
        future_dates = self._future_dates(hist[self.date_col], h)
        full = self._extend_covariates(hist, future_dates, name)
        preds = self._primary.forecast(full, self.target, self.date_col, self.covariates, h=h)
        if "MEAN_7D" in self.covariates:
            exact = self._exact_mean7(hist[self.target].to_numpy(), preds, h)
            # Build a fresh array: polars columns can be read-only views.
            mean7 = np.empty(full.height, dtype=np.float64)
            n_hist = full.height - h
            mean7[:n_hist] = full["MEAN_7D"].to_numpy()[:n_hist]
            mean7[n_hist:] = exact  # keep history, replace projected future rows
            full = full.with_columns(pl.Series("MEAN_7D", mean7))
            preds = self._primary.forecast(full, self.target, self.date_col, self.covariates, h=h)
        return preds, full.tail(h)

    @staticmethod
    def _exact_mean7(hist_vals: np.ndarray, preds: np.ndarray, h: int) -> np.ndarray:
        """Exact MEAN_7D over history + forecasts.

        For future position `k` the window holds the last `min(7, ...)` known
        values, i.e. history plus ``preds[:k]`` (the point forecast for the
        current position is excluded, matching what a projection could know).
        """
        out = np.empty(h, dtype=np.float64)
        seq = np.asarray(hist_vals, dtype=np.float64)
        for k in range(h):
            out[k] = seq[-7:].mean() if seq.size else 0.0
            seq = np.append(seq, preds[k])
        return out

    def forecast(self, df: pl.DataFrame) -> pl.DataFrame:
        """Forecast every group for `self.horizon` steps.

        Parameters
        ----------
        df : `pl.DataFrame`
            Historical data with `target`, `date_col`, the covariates and
            optionally the `group_by` column.

        Returns
        -------
        `pl.DataFrame`
            Forecast rows with the date column, the target column (point
            forecasts) and the projected covariates.
        """
        self._validate_frame(df)
        if self.clear_cache:
            self.reset_cache()
        groups = self._split_groups(df)
        if not groups:
            raise ValueError(f"no usable groups: every {self.group_by!r} group has < 2 rows")
        results = []
        for key, hist in groups:
            name = key if key is not None else None
            self._log(f"Forecasting group {name!r} (h={self.horizon})...")
            preds, future_frame = self._forecast_group(hist, self.horizon, name)
            frame = future_frame.with_columns(pl.Series(self.target, preds.tolist()))
            if self.group_by is not None:
                frame = frame.with_columns(pl.lit(key).alias(self.group_by))
            results.append(frame)
        return pl.concat(results, how="vertical_relaxed")

    @staticmethod
    def _validate_n_val(n_val) -> float:
        """Validate an `n_val` proportion and return it as a float."""
        try:
            value = float(n_val)
        except (TypeError, ValueError):
            raise ValueError(f"n_val must be a number in (0, 1], got {n_val!r}")
        if not 0.0 < value <= 1.0:
            raise ValueError(f"n_val must be in (0, 1], got {n_val!r}")
        return value

    @staticmethod
    def _n_steps(hist: pl.DataFrame, n_val: float) -> int:
        """Number of walk-forward steps a backtest of `hist` would run."""
        n_eval = max(1, int(round(len(hist) * n_val)))
        return max(0, len(hist) - max(1, len(hist) - n_eval))

    def _backtest_one(self, hist: pl.DataFrame, name, n_val: float, on_step=None) -> dict:
        """Walk-forward backtest for one group.

        The last ``n_val`` proportion of the history (at least one row) is
        the evaluation window. For each point in it, the model forecasts
        exactly one step ahead from the real history up to (but excluding)
        that point, using covariates projected from the past only; the
        prediction is then compared against the real value. Origins roll
        forward one point at a time, so `n_val=1.0` evaluates the whole
        series instead of leaving an empty validation set.

        Steps are independent (each uses the real history as context) and
        run in parallel; results are reassembled in chronological order.
        `on_step`, when given, is called once per completed step (useful to
        drive a progress bar).
        """
        n_eval = max(1, int(round(len(hist) * n_val)))
        start = max(1, len(hist) - n_eval)

        def _run_step(i: int) -> tuple[float, float]:
            preds, _future = self._forecast_group(hist.head(i), 1, name)
            return float(preds[0]), float(hist[self.target][i])

        steps = list(range(start, len(hist)))
        results: list[tuple[float, float]] = [None] * len(steps)  # type: ignore[list-item]
        with ThreadPoolExecutor(max_workers=min(4, len(steps))) as pool:
            futures = {pool.submit(_run_step, i): k for k, i in enumerate(steps)}
            for fut in as_completed(futures):
                results[futures[fut]] = fut.result()
                if on_step is not None:
                    on_step()

        frame = hist.slice(start)
        frame = frame.with_columns(
            pl.Series(f"{self.target}_pred", [pred for pred, _actual in results])
        )
        if self.group_by is not None:
            frame = frame.with_columns(pl.lit(name).alias(self.group_by))
        metrics = compute_metrics(
            [pred for pred, _actual in results],
            [actual for _pred, actual in results],
        )
        return {"frame": frame, "metrics": metrics}

    def backtest(self, df: pl.DataFrame, plot: bool = False, n_val: float | None = None) -> dict:
        """Walk-forward backtest of the pipeline on every group.

        Each group is evaluated one step at a time over the last `n_val`
        proportion of its history, always forecasting from the real history
        up to (but excluding) the evaluated point.

        Parameters
        ----------
        df : `pl.DataFrame`
            Historical data (same schema as :meth:`forecast`).
        plot : `bool`, default `False`
            When `True`, show the evaluation figure for each group.
        n_val : `float` or `None`, default `None`
            Proportion of each group's history to evaluate, in (0, 1].
            `None` falls back to the pipeline's `n_val`; a smaller value
            evaluates only the most recent part of the (possibly full) table.

        Returns
        -------
        dict
            Mapping of group key (`None` when ungrouped) to
            ``{"frame": <merged validation frame>, "metrics": {...}}``.
        """
        self._validate_frame(df)
        n_val = self.n_val if n_val is None else self._validate_n_val(n_val)
        groups = self._split_groups(df)
        if not groups:
            raise ValueError(f"no usable groups: every {self.group_by!r} group has < 2 rows")
        start = time.time()
        self._log(f"Backtesting {len(groups)} group(s)...", force=True)
        self._quiet = True
        total_steps = sum(self._n_steps(hist, n_val) for _, hist in groups)
        bar = None
        if self.verbose:
            # Fall back to an ASCII bar when the console encoding cannot
            # render the Unicode block characters (e.g. Windows cp1252).
            try:
                "\u2588".encode(sys.stdout.encoding or "utf-8")
                ascii_bar = False
            except (UnicodeEncodeError, LookupError):
                ascii_bar = True
            bar = tqdm(
                total=total_steps,
                desc=f"Backtest ({len(groups)} group(s))",
                unit="step",
                dynamic_ncols=True,
                ascii=ascii_bar,
            )
        try:
            results = {}
            with ThreadPoolExecutor(max_workers=min(4, len(groups))) as pool:
                futures = {
                    pool.submit(
                        self._backtest_one,
                        hist,
                        key,
                        n_val,
                        bar.update if bar is not None else None,
                    ): key
                    for key, hist in groups
                }
                for fut in as_completed(futures):
                    key = futures[fut]
                    results[key] = fut.result()
        finally:
            self._quiet = False
            if bar is not None:
                bar.close()
        for key, payload in results.items():
            metrics = payload["metrics"]
            self._log(
                f"Group {key!r}: RMSE={metrics['rmse']:.3f} WAPE={metrics['wape']:.2f}%",
                force=True,
            )
        if plot:
            for key in results:
                self.plot_evaluation(df, None, bt=results, group=key, n_val=n_val)
        self._log(f"Backtest finished in {time.time() - start:.1f}s", force=True)
        return results

    def plot_evaluation(self, table, result=None, bt=None, group=None, n_val: float | None = None):
        """Build the 2-panel evaluation figure for one group.

        Parameters
        ----------
        table : `pl.DataFrame`
            Historical data (same schema as :meth:`forecast`).
        result : `pl.DataFrame` or `None`, default `None`
            Forecast rows as returned by :meth:`forecast`; when `None` the
            primary-model projection panel shows the history only.
        bt : dict or `None`, default `None`
            Backtest results as returned by :meth:`backtest` (group key to
            ``{"frame": ..., "metrics": {...}}``).
        group : object or `None`, default `None`
            Group key to plot; required when the pipeline is grouped and
            several groups exist, otherwise the first group is used.
        n_val : `float` or `None`, default `None`
            Proportion of history the backtest panel spans, in (0, 1];
            `None` falls back to the pipeline's `n_val`. Only affects the
            shaded history window shown behind the forecast.

        Returns
        -------
        `matplotlib.figure.Figure`
            Figure with the target projection and walk-forward backtest
            panels.
        """
        self._validate_frame(table)
        groups = self._split_groups(table)
        if not groups:
            raise ValueError(f"no usable groups: every {self.group_by!r} group has < 2 rows")

        def _unkey(key):
            return key[0] if isinstance(key, tuple) and len(key) == 1 else key

        if group is None:
            if self.group_by is not None and len(groups) > 1:
                raise ValueError(
                    f"group is required when {self.group_by!r} has "
                    f"{len(groups)} groups; available keys: "
                    f"{[_unkey(k) for k, _ in groups]}"
                )
            group = _unkey(groups[0][0])
        hist = next(h for key, h in groups if _unkey(key) == group)

        fc_dates = fc_target = None
        cov_proj = {c: hist[c].to_numpy() for c in self.covariates}
        if result is not None and result.height > 0:
            res = result
            if self.group_by is not None and group is not None:
                res = res.filter(pl.col(self.group_by) == group)
            if res.height > 0:
                fc_dates = res[self.date_col].to_numpy()
                fc_target = res[self.target].to_numpy()
                for c in self.covariates:
                    cov_proj[c] = np.concatenate([cov_proj[c], res[c].to_numpy()])

        bt_payload = None
        if bt is not None:
            for key, payload in bt.items():
                if _unkey(key) == group:
                    bt_payload = payload
                    break
        bt_dict = bt_dates = None
        if bt_payload is not None:
            frame = bt_payload["frame"]
            metrics = bt_payload["metrics"]
            bt_dict = {
                "pred": frame[f"{self.target}_pred"].to_numpy(),
                "actual": frame[self.target].to_numpy(),
                "rmse": metrics["rmse"],
                "wape": metrics["wape"],
            }
            bt_dates = frame[self.date_col].to_numpy()

        return plot_evaluation(
            hist[self.date_col].to_numpy(),
            hist[self.target].to_numpy(),
            fc_dates,
            fc_target,
            {c: hist[c].to_numpy() for c in self.covariates},
            cov_proj,
            bt=bt_dict,
            bt_dates=bt_dates,
            n_val=self.n_val if n_val is None else self._validate_n_val(n_val),
        )
