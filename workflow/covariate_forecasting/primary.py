"""The primary forecaster: lazy Timestral loading, scaling and prediction."""

from __future__ import annotations

import numpy as np
import polars as pl

#: Forecasts are clipped to this many standard deviations from the mean.
_CLIP_SIGMA = 2.9


class PrimaryForecaster:
    """Lazy wrapper around ``TimestralForecaster``.

    The model is only loaded on first prediction, so constructing the
    pipeline is cheap and the package can be imported without the heavy
    dependencies installed.

    Parameters
    ----------
    model_id : `str`
        Hugging Face identifier of the primary model.
    cache_dir : `str` or `None`
        Directory for the Hugging Face cache; `None` uses the default.
    local_files_only : `bool`, default `True`
        Load model weights from the local cache only.
    device : `str`, default `cpu`
        Torch device for inference.
    """

    def __init__(
        self,
        model_id: str,
        cache_dir: str | None = None,
        local_files_only: bool = True,
        device: str = "cpu",
    ) -> None:
        self.model_id = model_id
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.device = device
        self._model = None

    @property
    def model(self):
        """Load the primary model on first access and return it thereafter."""
        if self._model is None:
            from timestral import TimestralForecaster

            kwargs = dict(device=self.device)
            if self.cache_dir is not None:
                kwargs["cache_dir"] = self.cache_dir
            self._model = TimestralForecaster.from_pretrained(
                self.model_id, local_files_only=self.local_files_only, **kwargs
            )
        return self._model

    def forecast(
        self, frame: pl.DataFrame, target: str, date_col: str, covariates: tuple[str, ...], h: int
    ) -> np.ndarray:
        """Forecast from an extended frame (history + `h` projected rows).

        The last `h` rows of `frame` are the future (their covariates have
        already been projected); the preceding rows are the history used as
        context. Returns `h` predictions in original target units.
        """
        if frame.height < h + 1:
            raise ValueError(f"extended frame has {frame.height} rows; need at least h+1={h + 1}")
        y_hist = frame[target].head(frame.height - h).to_numpy().astype(np.float64)
        cov_ext = np.stack([frame[c].to_numpy().astype(np.float64) for c in covariates], axis=0)
        return self.predict(y_hist, cov_ext, h)

    def predict(self, y_hist: np.ndarray, cov_ext: np.ndarray, h: int, log=None) -> np.ndarray:
        """Forecast the target `h` steps ahead from history and covariates.

        The target is min-max normalized before inference and the result
        is denormalized and clipped to +/- 2.9 standard deviations of the
        historical series.

        Parameters
        ----------
        y_hist : `np.ndarray`
            Historical target values.
        cov_ext : `np.ndarray`
            Extended covariate matrix including the projected future steps.
        h : `int`
            Number of future steps.
        log : callable or `None`
            Called with a progress message before inference.

        Returns
        -------
        `np.ndarray` of shape (h,), in original target units.
        """
        if log is not None:
            log(f"    Timestral: projecting the target {h} step(s)...")
        y_norm, lo, scale = self.min_max(y_hist)
        pred = self._timestral_predict(y_norm, cov_ext, h) * scale + lo
        mu, sigma = float(np.mean(y_hist)), float(np.std(y_hist))
        return np.clip(pred, mu - _CLIP_SIGMA * sigma, mu + _CLIP_SIGMA * sigma)

    def _timestral_predict(self, y_hist: np.ndarray, cov_ext: np.ndarray, h: int) -> np.ndarray:
        """Run the primary model with the whole series as context.

        Returns the median forecast of shape (h,) in the (normalized)
        space of `y_hist`.
        """
        import torch

        context_batch = y_hist[None, np.newaxis, :].astype(np.float32)
        covariate_batch = cov_ext[:, -(len(y_hist) + h) :][None, :, :].astype(np.float32)
        with torch.no_grad():
            forecast = self.model.forecast(context_batch, h, known_covariates=covariate_batch)
        return forecast.median[0, 0, :].detach().cpu().numpy().astype(np.float64)

    @staticmethod
    def min_max(series: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Normalize a series to [0, 1] and return the inverse-transform params.

        Returns ``(normalized, lo, scale)`` where ``scale`` is the range
        (1.0 for a degenerate constant series).
        """
        lo, hi = float(series.min()), float(series.max())
        scale = hi - lo
        if scale == 0.0:
            return np.zeros_like(series), lo, 1.0
        return (series - lo) / scale, lo, scale
