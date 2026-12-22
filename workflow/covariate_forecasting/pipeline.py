"""Two-stage forecasting pipeline: secondary covariate projection + Timestral target."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import polars as pl
import torch

#: Repository root, used to import `forecasting.model_tensor` and
#: `workflow.forecasting.series` when the package is used from a checkout.
_REPO_ROOT = Path(__file__).resolve().parents[2]

#: Allowed secondary forecasting methods.
_SECONDARY_METHODS = ("fourier", "gru")

from .covariates import DEFAULT_COVARIATES, build_covariate_expr
from .plots import plot_evaluation

#: polars `every=` value per pandas freq alias.
_FREQ_MAP = {"MS": "1mo", "ME": "1mo"}

#: (polars interval, max median gap in days) candidates for frequency inference.
_FREQ_CANDIDATES = (("1d", 1), ("1w", 7), ("1mo", 31), ("3mo", 92), ("1y", 366))


class CovariateForecastPipeline:
    """Forecast a target with Timestral, projecting covariates with a secondary model.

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
        n_val: float = 1.0,
        freq: str | None = None,
        model_id: str = "mistralai/Timestral-209M",
        local_files_only: bool = True,
        device: str = "cpu",
        cache_dir: str | None = None,
        secondary_method: str = "gru",
        npoints: int = 14,
        gru_epochs: int = 500,
        warm_epochs: int | None = None,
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
        verbose : `bool`, default `True`
            Whether to print progress messages describing the current stage.
        """
        if secondary_method not in _SECONDARY_METHODS:
            raise ValueError(f"unknown secondary_method: {secondary_method!r}")
        self.secondary_method = secondary_method
        self.npoints = max(2, int(npoints))
        self.gru_epochs = int(gru_epochs)
        #: Epochs used to re-fit the cached GRU at each backtest step;
        #: `None` derives a light value from `gru_epochs` (// 20, min 2).
        #: `0` reuses the cached model without re-fitting it at all.
        self.warm_epochs = None if warm_epochs is None else int(warm_epochs)
        self.verbose = bool(verbose)
        self._quiet = False
        self._gru_cache = {}
        self._gru_locks = {}
        self._gru_locks_guard = threading.Lock()
        # Persistent on-disk GRU cache (one directory per covariate, one
        # model per history length, validated against the series prefix).
        self._gru_disk_dir = None
        if cache_dir is not None:
            self._gru_disk_dir = Path(cache_dir) / "gru_cache"
            self._gru_disk_dir.mkdir(parents=True, exist_ok=True)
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

    def _gru_disk_path(self, name) -> Path | None:
        if name is None or self._gru_disk_dir is None:
            return None
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))
        return self._gru_disk_dir / safe

    def _gru_prefix_hash(self, scaled: np.ndarray, t: int) -> str:
        return hashlib.sha256(
            np.ascontiguousarray(scaled[:t], dtype=np.float32).tobytes()
        ).hexdigest()

    def _gru_disk_find(self, path: Path | None, scaled: np.ndarray, n: int, t: int):
        """Load the newest saved GRU for a prefix of the current series."""
        if path is None or not path.exists():
            return None, -1
        import tensorflow as tf

        best_model, best_t = None, -1
        for f in sorted(path.glob("T*.keras")):
            try:
                saved_t = int(f.stem[1:])
            except ValueError:
                continue
            if saved_t > t or saved_t <= best_t:
                continue
            meta_f = path / f"meta_T{saved_t}.json"
            if not meta_f.exists():
                continue
            try:
                meta = json.loads(meta_f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if meta.get("n") != n or meta.get("T") != saved_t:
                continue
            if meta.get("hash") != self._gru_prefix_hash(scaled, saved_t):
                continue
            try:
                best_model = tf.keras.models.load_model(f)
                best_t = saved_t
            except Exception:
                continue
        return best_model, best_t

    def _gru_disk_save(self, path: Path | None, model, scaled: np.ndarray, n: int, t: int) -> None:
        if path is None:
            return
        try:
            path.mkdir(parents=True, exist_ok=True)
            model.save(path / f"T{t}.keras")
            (path / f"meta_T{t}.json").write_text(
                json.dumps({"T": t, "n": n, "hash": self._gru_prefix_hash(scaled, t)}),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _log(self, msg: str, force: bool = False) -> None:
        """Print a progress message when ``verbose`` (or when ``force``).

        Parameters
        ----------
        msg : `str`
            Message to print.
        force : `bool`, default `False`
            Print even when the per-step logs of ``backtest`` are muted.
        """
        if self.verbose and (force or not self._quiet):
            print(msg)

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
        covariates are projected by the secondary model (`fourier` or `gru`).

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
        n_cov = len(self.covariates)
        for i, name in enumerate(self.covariates):
            if name == "IS_WEEKEND":
                self._log(f"  [{i + 1}/{n_cov}] covariante IS_WEEKEND: calendario")
                fc = (future_dates.dt.weekday() >= 6).to_numpy().astype(np.float64)
            else:
                self._log(
                    f"  [{i + 1}/{n_cov}] covariante {name}: proyectando "
                    f"{h} paso(s) con el método '{self.secondary_method}'..."
                )
                fc = self._secondary_forecast(cov_mat[i], h, name)
            forecasts.append(fc)
        return np.concatenate([cov_mat, np.stack(forecasts, axis=0)], axis=1)

    def _secondary_forecast(
        self, series: np.ndarray, h: int, name: str | None = None
    ) -> np.ndarray:
        """Project h steps ahead for one covariate with the configured method.

        Parameters
        ----------
        series : `np.ndarray`
            Historical values of one covariate.
        h : `int`
            Number of future steps.
        name : `str` or `None`, default `None`
            Covariate name; when given, the GRU can be warm-started from the
            model cached in previous backtest steps.

        Returns
        -------
        np.ndarray
            Array of shape (h,) with the projected values.
        """
        if self.secondary_method == "gru":
            return self._secondary_forecast_gru(series, h, name)
        return self._fourier_forecast(series, h)

    def _secondary_forecast_gru(
        self, series: np.ndarray, h: int, name: str | None = None
    ) -> np.ndarray:
        """Project h steps ahead for one covariate with a per-covariate SimpleNetGRU.

        The covariate is rescaled with `DataScaler` and split into chunks of
        `npoints` points: the first chunk of the series is the input of the
        first training sample and the following `npoints` points the target,
        the next chunk becomes the input of the second sample, and so on.
        The network therefore learns how the series continues from many
        different positions. To project the future, the last `npoints` points
        are fed to the model and its prediction is appended, repeating the
        process until `h` steps have been produced (see `forecasting`).
        Trained models are cached in memory per covariate and, when
        `cache_dir` is set, also persisted under `{cache_dir}/gru_cache/`
        (one `.keras` file per history length, validated against a hash of
        the series prefix, so a stale model is never reused). On a cache hit
        the model is warm-started instead of retrained. The cache and the
        fit are guarded by a per-covariate lock so the backtest can run its
        steps in parallel.

        Parameters
        ----------
        series : `np.ndarray`
            Historical values of one covariate.
        h : `int`
            Number of future steps.
        name : `str` or `None`, default `None`
            Covariate name; used as cache key for the warm start.

        Returns
        -------
        np.ndarray
            Array of shape (h,) with the projected values.
        """
        try:
            from likelihood.tools import DataScaler

            from forecasting.model_tensor import SimpleNetGRU
            from workflow.forecasting.series import forecasting
        except ImportError:
            if str(_REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(_REPO_ROOT))
            try:
                from likelihood.tools import DataScaler

                from forecasting.model_tensor import SimpleNetGRU
                from workflow.forecasting.series import forecasting
            except ImportError:
                return np.full(h, series[-1])
        import tensorflow as tf

        n = self.npoints
        T = len(series)
        if h <= 0 or T < 2 * n + 1 or np.std(series) == 0.0:
            return np.full(h, series[-1])
        try:
            scaler = DataScaler(series[None, :], n=None)
            scaled = scaler.rescale()[0]
            x_train, y_train = [], []
            start = 0
            while start + 2 * n <= T:
                x_train.append(scaled[start : start + n])
                y_train.append(scaled[start + n : start + 2 * n])
                start += n
            x_train = np.asarray(x_train, dtype=np.float32)[..., None]
            y_train = np.asarray(y_train, dtype=np.float32)
        except Exception:
            return np.full(h, series[-1])
        with self._gru_locks_guard:
            lock = self._gru_locks.setdefault(name, threading.Lock())
        try:
            with lock:
                cached = self._gru_cache.get(name) if name is not None else None
                warm_epochs = (
                    self.warm_epochs
                    if self.warm_epochs is not None
                    else max(2, self.gru_epochs // 20)
                )
                disk_model, disk_t = self._gru_disk_find(self._gru_disk_path(name), scaled, n, T)
                warm = (cached is not None and T >= cached[1]) or (
                    disk_model is not None and disk_t <= T
                )
                # A cached model trained on exactly this prefix needs no fit.
                exact = (cached is not None and cached[1] == T) or (
                    disk_model is not None and disk_t == T
                )
                if warm and (warm_epochs <= 0 or exact):
                    # Reuse the cached model as-is (fastest path): project
                    # directly instead of re-fitting it.
                    model = cached[0] if (cached is not None and T >= cached[1]) else disk_model
                    self._gru_cache[name] = (model, T)
                    ctx = scaled[-n:][None, :, None].astype(np.float32)
                    n_pred = int(np.ceil(h / n)) * n
                    pred = forecasting(model, ctx, T + n_pred, scaler)[0, -h:]
                    return np.asarray(pred, dtype=np.float64)
                if warm:
                    if cached is not None and T >= cached[1]:
                        model, src = cached[0], "del modelo cacheado en memoria"
                    else:
                        model, src = disk_model, f"del modelo cacheado en disco (T={disk_t})"
                    self._log(
                        f"    SimpleNetGRU: warm-start {src} "
                        f"({warm_epochs} épocas de ajuste sobre {len(x_train)} ventanas)"
                    )
                else:
                    self._log(
                        f"    SimpleNetGRU: {len(x_train)} ventanas de entrenamiento "
                        f"(npoints={n}, {self.gru_epochs} épocas)"
                    )
                    model = SimpleNetGRU(output_units=n)
                    model.compile(
                        loss="mse",
                        optimizer=tf.keras.optimizers.Adam(learning_rate=0.005),
                        metrics=["mae"],
                    )
                self._gru_cache[name] = (model, T)
                cold = not warm
                fit_epochs = warm_epochs if warm else self.gru_epochs
                interval = max(1, fit_epochs // 10)

                def _on_epoch(epoch, logs=None):
                    if (epoch + 1) % interval == 0 or epoch == fit_epochs - 1:
                        loss = (logs or {}).get("loss", float("nan"))
                        self._log(f"      época {epoch + 1}/{fit_epochs} — loss: {loss:.4f}")

                early_stopping = tf.keras.callbacks.EarlyStopping(
                    monitor="loss",
                    patience=max(10, fit_epochs // 5),
                    restore_best_weights=True,
                )
                reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="loss",
                    factor=0.5,
                    patience=max(3, fit_epochs // 10),
                    min_lr=1e-5,
                )
                callbacks = [
                    early_stopping,
                    reduce_lr,
                    tf.keras.callbacks.LambdaCallback(on_epoch_end=_on_epoch),
                ]
                model.fit(
                    x_train,
                    y_train,
                    epochs=fit_epochs,
                    verbose=0,
                    callbacks=callbacks,
                )
                if cold:
                    # Persist only freshly trained models; warm-started ones
                    # are already on disk (or in memory) for a shorter prefix.
                    self._gru_disk_save(self._gru_disk_path(name), model, scaled, n, T)
                # Extend the series in chunks of ``npoints`` and keep the last h.
                n_pred = int(np.ceil(h / n)) * n
                self._log(f"    generando proyección de {h} paso(s)...")
                ctx = scaled[-n:][None, :, None].astype(np.float32)
                pred = forecasting(model, ctx, T + n_pred, scaler)[0, -h:]
                return np.asarray(pred, dtype=np.float64)

        except Exception:
            return np.full(h, series[-1])

    def _fourier_forecast(self, series: np.ndarray, h: int) -> np.ndarray:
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
            self._log(
                f"    FourierRegression: movs candidatos {movs} (periodo detectado: {period})"
            )
            best_mov, best_mae = None, float("inf")
            for mov in movs:
                model = FourierRegression(series[:n][None, :])
                model.fit(sigma=sigma, mov=mov)
                pred = model.predict(len(series) - n, save=False)[0][-(len(series) - n) :]
                actual = series[n:]
                mae = float(np.mean(np.abs(pred - actual)))
                if mae < best_mae:
                    best_mae, best_mov = mae, mov
            self._log(
                f"    FourierRegression: mov ganador {best_mov}, reentrenando con la serie completa"
            )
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
        self._log(f"    Timestral: proyectando el objetivo {h} paso(s)...")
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
        groups = list(self._groups(df))
        self._log(f"[forecast] {len(groups)} grupo(s), horizonte {self.horizon}")
        rows = []
        for idx, (key, sub) in enumerate(groups):
            label = key if key is not None else "global"
            self._log(f"[forecast] grupo '{label}' ({idx + 1}/{len(groups)}): {sub.height} filas")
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

    def _progress_bar(self, done: int, total: int, t0: float) -> None:
        """Render a single-line progress bar, updated in place."""
        if not self.verbose:
            return
        width = 30
        filled = int(width * done / total) if total else width
        bar = "#" * filled + "-" * (width - filled)
        pct = done / total if total else 1.0
        sys.stdout.write(f"\r  [{bar}] {pct:3.0%} ({done}/{total}) - {time.time() - t0:.1f}s")
        sys.stdout.flush()
        if done >= total:
            sys.stdout.write("\n")
            sys.stdout.flush()

    def backtest(self, df: pl.DataFrame, n_jobs: int | None = None) -> dict:
        """Walk-forward backtest over the last `n_val` proportion of the series.

        For each point, the context is the full history up to (but excluding)
        that point, the next step is projected with the primary model using the
        covariates projected from the past only, and the projection is compared
        against the real value. The window rolls forward one point at a time.

        Because every step uses the real history as context, the steps are
        independent and can be evaluated in parallel: the steps run on a
        thread pool (the GRU cache is guarded by a per-covariate lock, while
        the primary-model inference runs concurrently). Progress is shown as a
        single-line bar; no other output is produced during the run.

        Parameters
        ----------
        df : `pl.DataFrame`
            Historical table with target, covariates and optional group column.
        n_jobs : `int` or `None`, default `None`
            Number of threads used to evaluate the backtest steps in parallel.
            `None` uses all available CPU cores.

        Returns
        -------
        dict
            Dictionary with `pred`, `actual`, `dates`, `group`, `mae`,
            `rmse` and `mape` entries.
        """
        if n_jobs is None:
            n_jobs = os.cpu_count() or 1
        groups = list(self._groups(df))
        pred_all, actual_all, dates_all, group_all = [], [], [], []
        self._quiet = True  # mute the per-step covariate/target logs
        try:
            for key, sub in groups:
                n_eval = max(1, int(round(sub.height * self.n_val)))
                start = max(1, sub.height - n_eval)
                t0 = time.time()

                def _run_step(i: int):
                    train = sub[:i]
                    future_dates = self._future_dates(train[self.date_col], 1)
                    cov_mat = np.stack(
                        [train[c].to_numpy().astype(np.float64) for c in self.covariates], axis=0
                    )
                    cov_ext = self._extend_covariates(cov_mat, 1, future_dates)
                    y_hist = train[self.target].to_numpy().astype(np.float64)
                    return (
                        self._predict_target(y_hist, cov_ext, 1)[0],
                        sub[self.target][i],
                        future_dates[0],
                    )

                steps = list(range(start, sub.height))
                results = [None] * len(steps)
                done = 0
                if n_jobs <= 1:
                    for i in steps:
                        results[i - start] = _run_step(i)
                        done += 1
                        self._progress_bar(done, len(steps), t0)
                else:
                    workers = min(n_jobs, len(steps))
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        futures = {ex.submit(_run_step, i): k for k, i in enumerate(steps)}
                        for fut in as_completed(futures):
                            results[futures[fut]] = fut.result()
                            done += 1
                            self._progress_bar(done, len(steps), t0)
                # Keep chronological order regardless of completion order.
                preds, actuals, dates = [], [], []
                for pred, actual, date in results:
                    preds.append(pred)
                    actuals.append(actual)
                    dates.append(date)
                pred_all.append(np.array(preds, dtype=np.float64))
                actual_all.append(np.array(actuals, dtype=np.float64))
                dates_all.append(dates)
                group_all.append(np.full(len(preds), str(key)))
        finally:
            self._quiet = False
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
