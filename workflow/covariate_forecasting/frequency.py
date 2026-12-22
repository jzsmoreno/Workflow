"""Sampling-frequency inference and future-date generation.

Pure date logic extracted from the pipeline: given historical dates, infer
the sampling interval (daily, weekly, monthly, quarterly or yearly) and
build the corresponding future date range.
"""

from __future__ import annotations

import numpy as np
import polars as pl

#: pandas-style frequency alias -> polars `every=` interval.
_FREQ_ALIASES = {
    "D": "1d",
    "W": "1w",
    "M": "1mo",
    "MS": "1mo",
    "ME": "1mo",
    "Q": "3mo",
    "QS": "3mo",
    "Y": "1y",
    "A": "1y",
}

#: Intervals this module can generate (pandas aliases map onto these).
KNOWN_FREQS = ("1d", "1w", "1mo", "3mo", "1y")

#: (polars interval, max median gap in days) candidates for frequency inference.
_FREQ_CANDIDATES = (("1d", 1), ("1w", 7), ("1mo", 31), ("3mo", 92), ("1y", 366))

#: polars interval -> (offset suffix, steps per interval).
_FREQ_OFFSET = {
    "1d": ("d", 1),
    "1w": ("w", 1),
    "1mo": ("mo", 1),
    "3mo": ("mo", 3),
    "1y": ("y", 1),
}


def normalize_freq(freq: str | None) -> str | None:
    """Normalize a pandas-style frequency alias to a polars interval.

    Parameters
    ----------
    freq : `str` or `None`
        Alias such as ``"MS"``, ``"W"`` or ``"1mo"``; `None` stays `None`
        (meaning "infer from the data").

    Returns
    -------
    `str` or `None`
        One of :data:`KNOWN_FREQS`, or `None`.

    Raises
    ------
    ValueError
        If the alias is not recognized.
    """
    if freq is None:
        return None
    normalized = _FREQ_ALIASES.get(freq, freq)
    if normalized not in KNOWN_FREQS:
        raise ValueError(
            f"unknown freq {freq!r}; expected one of {sorted(_FREQ_ALIASES)} "
            f"or {list(KNOWN_FREQS)}"
        )
    return normalized


class FrequencyResolver:
    """Resolve the effective sampling frequency and build future dates.

    When no explicit frequency is given, the first call that needs it infers
    the interval from the median gap between consecutive dates and caches
    the result for the lifetime of the resolver.
    """

    def __init__(self, freq: str | None = None) -> None:
        self.freq = normalize_freq(freq)
        self._resolved: str | None = None

    def resolve(self, dates: pl.Series) -> str:
        """Return the effective frequency, inferring it from `dates` on first use."""
        if self.freq is not None:
            return self.freq
        if self._resolved is None:
            self._resolved = self.infer(dates)
        return self._resolved

    @staticmethod
    def infer(dates: pl.Series) -> str:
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

    def future_dates(self, dates: pl.Series, h: int) -> pl.Series:
        """Build the future date series: `h` dates strictly after the last one."""
        if h < 1:
            raise ValueError(f"h must be >= 1, got {h!r}")
        if dates.len() == 0:
            raise ValueError("cannot build future dates from an empty series")
        freq = self.resolve(dates)
        last_date = dates.sort()[-1]
        suffix, mult = _FREQ_OFFSET[freq]
        end = pl.Series([last_date]).dt.offset_by(f"{h * mult}{suffix}")[0]
        return pl.select(pl.date_range(last_date, end, freq, closed="right")).to_series()
