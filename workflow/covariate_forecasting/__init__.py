"""Essential building blocks for covariate-augmented time series forecasting.

The pipeline splits the problem in two stages:

1. A **secondary model** projects the covariate features into the future
   (IS_WEEKEND is derived from the calendar instead): a per-covariate
   SimpleNetGRU (`secondary_method="gru"`, default) or FourierRegression
   (`secondary_method="fourier"`).
2. A **primary model** (Timestral) forecasts the target using the projected
   covariates as known_covariates.
"""

from .cache import prepare_cache_dir, setup_hf_env
from .covariates import build_covariates
from .pipeline import CovariateForecastPipeline
from .plots import plot_evaluation

__all__ = [
    "CovariateForecastPipeline",
    "build_covariates",
    "plot_evaluation",
    "prepare_cache_dir",
    "setup_hf_env",
]
