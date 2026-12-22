"""Covariate builders derived from the target series and the calendar (polars)."""

from __future__ import annotations

import polars as pl

#: Covariate names understood by :func:`build_covariates`.
DEFAULT_COVARIATES = ("IS_WEEKEND", "MEAN_7D", "DERIVATIVE")


def build_covariate_expr(
    name: str, target_col: str, date_col: str = "FECHA", group_by: str | None = None
) -> pl.Expr:
    """Build the expression of a single covariate column."""
    if name == "IS_WEEKEND":
        return (pl.col(date_col).dt.weekday() >= 6).cast(pl.Float64)
    if name == "MEAN_7D":
        expr = pl.col(target_col).rolling_mean(7, min_samples=1)
        if group_by:
            expr = expr.over(pl.col(group_by))
        return expr
    if name == "DERIVATIVE":
        expr = pl.col(target_col).diff()
        if group_by:
            expr = expr.over(pl.col(group_by))
        return expr.fill_null(0.0)
    raise KeyError(f"unknown covariate: {name!r}")


def build_covariates(
    df: pl.DataFrame,
    target_col: str,
    names=DEFAULT_COVARIATES,
    date_col: str = "FECHA",
    group_by: str | None = None,
) -> pl.DataFrame:
    """Add every requested covariate column to a polars table.

    Parameters
    ----------
    df : `pl.DataFrame`
        Table with the date column and the target column.
    target_col : `str`
        Name of the target column.
    names : sequence of `str`, default `DEFAULT_COVARIATES`
        Covariate names to build (see :data:`DEFAULT_COVARIATES`).
    date_col : `str`, default `FECHA`
        Name of the date column.
    group_by : `str` or `None`, default `None`
        Group column; rolling covariates are computed per group instead of
        leaking values across groups.

    Returns
    -------
    pl.DataFrame
        Table with the covariate columns added.
    """
    return df.with_columns(
        [
            build_covariate_expr(name, target_col, date_col, group_by=group_by).alias(name)
            for name in names
        ]
    )
