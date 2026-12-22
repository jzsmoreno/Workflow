"""Secondary covariate projection: FourierRegression and per-covariate GRU.

Works on numpy covariate matrices of shape (n_cov, T), as produced by the
pipeline. IS_WEEKEND is derived from the calendar; every other covariate
is projected by the configured secondary model. When a model cannot be
imported or trained, the last observed value is repeated, so a broken
secondary model degrades the forecast instead of crashing the pipeline.
"""

from __future__ import annotations

import hashlib
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl

from .gru_cache import GruCache

#: Allowed secondary forecasting methods.
SECONDARY_METHODS = ("fourier", "gru")

LogFn = Callable[[str], None]

#: Repository root, used to import `forecasting.model_tensor` when the
#: package is used from a checkout.
_REPO_ROOT = Path(__file__).resolve().parents[2]


class SecondaryForecaster:
    """Project covariate columns `h` steps into the future.

    Parameters
    ----------
    method : `str`
        ``"fourier"`` (FourierRegression per covariate) or ``"gru"``
        (a SimpleNetGRU per covariate, cached in memory and on disk when
        a cache root is given).

    FourierRegression models are cached in memory per distinct covariate
    series (validated by a SHA-256 hash of the series), so repeated
    projections of the same series reuse the fitted model instead of
    retraining it.
    npoints : `int`
        Chunk length of the GRU training windows.
    gru_epochs : `int`
        Number of training epochs of the per-covariate SimpleNetGRU.
    warm_epochs : `int` or `None`
        Epochs used to re-fit the cached GRU at each backtest step;
        `None` derives a light value from `gru_epochs` (``// 20``, min 2),
        `0` reuses the cached model without re-fitting it at all.
    gru_cache_root : `Path` or `None`
        Directory for the persistent GRU cache; `None` keeps it in memory.
    log : callable or `None`
        Called with progress messages; defaults to printing.
    """

    def __init__(
        self,
        method: str,
        npoints: int = 14,
        gru_epochs: int = 500,
        warm_epochs: int | None = None,
        gru_cache_root: Path | None = None,
        log: LogFn | None = None,
    ) -> None:
        if method not in SECONDARY_METHODS:
            raise ValueError(
                f"unknown secondary_method: {method!r}; " f"expected one of {SECONDARY_METHODS}"
            )
        if gru_epochs < 1:
            raise ValueError(f"gru_epochs must be >= 1, got {gru_epochs!r}")
        if warm_epochs is not None and warm_epochs < 0:
            raise ValueError(f"warm_epochs must be >= 0, got {warm_epochs!r}")
        self.method = method
        self.npoints = max(2, int(npoints))
        self.gru_epochs = int(gru_epochs)
        self.warm_epochs = warm_epochs
        self._log = self._default_log if log is None else log
        self._cache = GruCache(root=gru_cache_root, log=self._log)
        # In-memory cache of fitted FourierRegression models, keyed by the
        # hash of the covariate series they were fitted on. Bounded FIFO.
        self._fourier_cache: OrderedDict[str, object] = OrderedDict()
        self._fourier_lock = threading.Lock()
        self._fourier_max = 64

    def clear_cache(self) -> None:
        """Drop every cached secondary model (Fourier in-memory + GRU disk/memory).

        Call this before a run that must not reuse any previously trained
        model; the next projection will refit from scratch.
        """
        with self._fourier_lock:
            self._fourier_cache.clear()
        self._cache.clear()

    @staticmethod
    def _default_log(msg: str) -> None:
        print(msg)

    def extend_covariates(
        self,
        hist: pl.DataFrame,
        future_dates: pl.Series,
        covariates: tuple[str, ...],
        date_col: str,
        target: str,
        name=None,
    ) -> pl.DataFrame:
        """Append projected covariate rows for `future_dates` to `hist`.

        The returned frame has `len(hist) + len(future_dates)` rows: the
        history untouched, followed by future rows whose covariate values
        come from the secondary model and whose target is `NaN`.
        """
        h = len(future_dates)
        if h < 1:
            raise ValueError(f"need at least one future date, got {h}")
        missing = [c for c in (date_col, target, *covariates) if c not in hist.columns]
        if missing:
            raise ValueError(f"history frame is missing columns: {missing}")
        cov_mat = np.stack([hist[c].to_numpy().astype(np.float64) for c in covariates], axis=0)
        extended = self.project_covariates(cov_mat, h, future_dates, covariates)
        future_frame = pl.DataFrame({date_col: future_dates, target: pl.Series([float("nan")] * h)})
        for j, c in enumerate(covariates):
            future_frame = future_frame.with_columns(pl.Series(c, extended[j, -h:].tolist()))
        return pl.concat([hist, future_frame], how="diagonal_relaxed")

    def project_covariates(
        self,
        cov_mat: np.ndarray,
        h: int,
        future_dates: pl.Series,
        covariates: tuple[str, ...],
    ) -> np.ndarray:
        """Extend covariates from (n_cov, T) to (n_cov, T + h)."""
        forecasts = []
        n_cov = len(covariates)
        for i, name in enumerate(covariates):
            if name == "IS_WEEKEND":
                self._log(f"  [{i + 1}/{n_cov}] covariate IS_WEEKEND: calendar")
                fc = (future_dates.dt.weekday() >= 6).to_numpy().astype(np.float64)
            else:
                self._log(
                    f"  [{i + 1}/{n_cov}] covariate {name}: projecting "
                    f"{h} step(s) with method '{self.method}'..."
                )
                fc = self.forecast_one(cov_mat[i], h, name)
            forecasts.append(fc)
        return np.concatenate([cov_mat, np.stack(forecasts, axis=0)], axis=1)

    def forecast_one(self, series: np.ndarray, h: int, name: str | None = None) -> np.ndarray:
        """Project `h` steps ahead for one covariate with the configured method."""
        if self.method == "gru":
            return self._forecast_gru(series, h, name)
        return self._forecast_fourier(series, h)

    # -- Fourier ----------------------------------------------------------
    def _forecast_fourier(self, series: np.ndarray, h: int) -> np.ndarray:
        """Project `h` steps ahead for one covariate with FourierRegression.

        It denoises the series with FFT (sigma computed from the data as
        the roughness ratio) and trains ARIMA on sliding windows, so the
        projection starts from the last real value (no drift or
        divergence). The window size is chosen between the dominant
        period detected by `get_period` and the default window; both
        candidates are trained on the first 80% of the series, compared
        by MAE on the remaining 20%, and the winner is refit on the full
        series.
        """
        try:
            from likelihood.models import FourierRegression
            from likelihood.tools import get_period
        except ImportError:
            return np.full(h, series[-1])
        if len(series) < 2 or np.std(series) == 0.0:
            return np.full(h, series[-1])
        key = hashlib.sha256(np.ascontiguousarray(series, dtype=np.float64).tobytes()).hexdigest()
        with self._fourier_lock:
            cached = self._fourier_cache.get(key)
            if cached is not None:
                self._fourier_cache.move_to_end(key)
        if cached is not None:
            self._log("    FourierRegression: cache hit, reusing fitted model")
            return cached.predict(h, save=False)[0, -h:]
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
                f"    FourierRegression: candidate movs {movs} " f"(detected period: {period})"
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
                f"    FourierRegression: winning mov {best_mov}, " "refitting on the full series"
            )
            model = FourierRegression(series[None, :])
            model.fit(sigma=sigma, mov=best_mov)
        except Exception:
            return np.full(h, series[-1])
        with self._fourier_lock:
            if len(self._fourier_cache) >= self._fourier_max:
                self._fourier_cache.popitem(last=False)
            self._fourier_cache[key] = model
        return model.predict(h, save=False)[0, -h:]

    # -- GRU --------------------------------------------------------------
    def _load_gru_deps(self):
        """Import DataScaler / SimpleNetGRU / forecasting, retrying from repo root."""
        try:
            from likelihood.tools import DataScaler

            from forecasting.model_tensor import SimpleNetGRU
            from workflow.forecasting.series import forecasting
        except ImportError:
            if str(_REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(_REPO_ROOT))
            from likelihood.tools import DataScaler

            from forecasting.model_tensor import SimpleNetGRU
            from workflow.forecasting.series import forecasting
        return DataScaler, SimpleNetGRU, forecasting

    def _forecast_gru(self, series: np.ndarray, h: int, name: str | None = None) -> np.ndarray:
        """Project `h` steps ahead for one covariate with a per-covariate SimpleNetGRU.

        The covariate is rescaled with `DataScaler` and split into chunks
        of `npoints` points: the first chunk of the series is the input of
        the first training sample and the following `npoints` points the
        target, the next chunk becomes the input of the second sample,
        and so on. The network therefore learns how the series continues
        from many different positions. To project the future, the last
        `npoints` points are fed to the model and its prediction is
        appended, repeating the process until `h` steps have been produced
        (see `forecasting`). Trained models are cached in memory per
        covariate and, when a cache root is set, also persisted under
        `that root (one` (one `.keras` file per history length,
        validated against a hash of the series prefix, so a stale model
        is never reused). On a cache hit the model is warm-started instead
        of retrained. The cache and the fit are guarded by a
        per-covariate lock so the backtest can run its steps in parallel.
        """
        try:
            DataScaler, SimpleNetGRU, forecasting = self._load_gru_deps()
            import tensorflow as tf
        except ImportError:
            return np.full(h, series[-1])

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
        try:
            with self._cache.lock_for(name):
                return self._forecast_gru_locked(
                    h,
                    name,
                    n,
                    T,
                    scaled,
                    x_train,
                    y_train,
                    scaler,
                    SimpleNetGRU,
                    forecasting,
                    tf,
                )
        except Exception:
            return np.full(h, series[-1])

    def _forecast_gru_locked(
        self, h, name, n, T, scaled, x_train, y_train, scaler, SimpleNetGRU, forecasting, tf
    ):
        """Cache-aware GRU projection; caller must hold the per-covariate lock."""
        warm_epochs = (
            self.warm_epochs if self.warm_epochs is not None else max(2, self.gru_epochs // 20)
        )
        cached = self._cache.get(name) if name is not None else None
        model = source = None
        exact = False
        if cached is not None and T >= cached[1]:
            model, source = cached[0], "the in-memory cache"
            exact = cached[1] == T
        else:
            disk_model, disk_t = self._cache.find(self._cache.disk_path(name), scaled, n, T)
            if disk_model is not None and disk_t <= T:
                model, source = disk_model, f"the disk cache (T={disk_t})"
                exact = disk_t == T
        warm = model is not None
        if warm and (warm_epochs <= 0 or exact):
            # Reuse the cached model as-is (fastest path): project
            # directly instead of re-fitting it.
            self._cache.put(name, model, T)
            return self._project_with_gru(model, scaled, n, T, h, forecasting, scaler)
        if warm:
            self._log(
                f"    SimpleNetGRU: warm-start from {source} "
                f"({warm_epochs} fitting epochs over {len(x_train)} windows)"
            )
            fit_epochs = warm_epochs
        else:
            self._log(
                f"    SimpleNetGRU: {len(x_train)} training windows "
                f"(npoints={n}, {self.gru_epochs} epochs)"
            )
            model = SimpleNetGRU(output_units=n)
            model.compile(
                loss="mse",
                optimizer=tf.keras.optimizers.Adam(learning_rate=0.005),
                metrics=["mae"],
            )
            fit_epochs = self.gru_epochs
        self._fit_gru(model, x_train, y_train, fit_epochs, tf)
        # Only cache/persist after a successful fit.
        self._cache.put(name, model, T)
        if not warm:
            # Persist only freshly trained models; warm-started ones are
            # already on disk (or in memory) for a shorter prefix.
            self._cache.save(self._cache.disk_path(name), model, scaled, n, T)
        return self._project_with_gru(model, scaled, n, T, h, forecasting, scaler)

    @staticmethod
    def _project_with_gru(model, scaled, n, T, h, forecasting, scaler):
        """Extend the series in chunks of `npoints` and keep the last `h`."""
        n_pred = int(np.ceil(h / n)) * n
        ctx = scaled[-n:][None, :, None].astype(np.float32)
        return np.asarray(forecasting(model, ctx, T + n_pred, scaler)[0, -h:], dtype=np.float64)

    def _fit_gru(self, model, x_train, y_train, fit_epochs: int, tf) -> None:
        """Train `model` with early stopping, LR reduction and progress logs."""
        interval = max(1, fit_epochs // 10)

        def _on_epoch(epoch, logs=None):
            if (epoch + 1) % interval == 0 or epoch == fit_epochs - 1:
                loss = (logs or {}).get("loss", float("nan"))
                self._log(f"      epoch {epoch + 1}/{fit_epochs} - loss: {loss:.4f}")

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="loss",
                patience=max(10, fit_epochs // 5),
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="loss",
                factor=0.5,
                patience=max(3, fit_epochs // 10),
                min_lr=1e-5,
            ),
            tf.keras.callbacks.LambdaCallback(on_epoch_end=_on_epoch),
        ]
        model.fit(
            x_train,
            y_train,
            epochs=fit_epochs,
            verbose=0,
            callbacks=callbacks,
        )
