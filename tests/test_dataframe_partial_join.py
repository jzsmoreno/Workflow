"""Tests for the dataframe partial-join utilities."""

import numpy as np
import pandas as pd

from workflow.dataframe_partial_join.main import (
    cat_key,
    get_all_keys,
    get_cat_key,
    get_key,
    get_keys,
    like_filter,
    make_match,
    partial_merge,
    rename_cols,
    return_df,
)


def test_get_key():
    """Join keys join the string representation of values with a separator."""
    assert get_key((1, "a", 2.5)) == "1\x1fa\x1f2.5"
    # Ambiguous under plain concatenation: ("1", "a") vs ("12", "").
    assert get_key(("1", "a")) != get_key(("12", ""))


def test_cat_key():
    """NaN values are mapped to an empty string."""
    assert cat_key(10) == "10"
    assert cat_key(np.nan) == ""


def test_get_cat_key():
    """Each row is converted to a string array."""
    df = pd.DataFrame({"a": [1, np.nan], "b": ["x", "y"]})
    # each column is converted independently; NaN becomes "" and ints become floats
    assert get_cat_key(df).tolist() == [["1.0", "x"], ["", "y"]]


def test_get_all_keys_and_get_keys():
    """Keys are built from the selected subset of columns."""
    df = pd.DataFrame({"k1": [1, 2], "k2": ["a", "b"], "v": [0, 1]})
    assert get_all_keys(df, ["k1", "k2"]) == ["1\x1fa", "2\x1fb"]
    assert get_keys(df, ["k1", "k2"]) == ["1\x1fa", "2\x1fb"]


def test_rename_cols():
    """_x/_y column pairs are merged into a single column."""
    df = pd.DataFrame({"val_x": [1, np.nan], "val_y": [np.nan, 2]})
    out = rename_cols(df)
    assert list(out.columns) == ["val"]
    assert out["val"].tolist() == [1, 2]
    # The input frame is left untouched.
    assert list(df.columns) == ["val_x", "val_y"]


def test_like_filter():
    """Only columns whose names contain any of the filters are returned."""
    df = pd.DataFrame({"price_eur": [1], "price_usd": [2], "name": ["x"]})
    assert like_filter(df, ["price"]) == ["price_eur", "price_usd"]


def test_make_match():
    """Rows of df2 fill the matching rows of df1 on the key."""
    df1 = pd.DataFrame({"key": ["a", "b"], "fill": [np.nan, np.nan]})
    df2 = pd.DataFrame({"key": ["a", "b", "c"], "fill": [10, 20, 30]})
    out = make_match(df1, df2, None, ["key"], ["fill"])
    # unmatched key "c" keeps its own values from df2
    assert out["fill"].tolist() == [10, 20, 30]
    assert out["key"].tolist() == ["a", "b", "c"]


def test_return_df():
    """Dataframes are concatenated ignoring the original index."""
    df1 = pd.DataFrame({"a": [1]})
    df2 = pd.DataFrame({"a": [2, 3]})
    out = return_df([df1, df2])
    assert out["a"].tolist() == [1, 2, 3]
    assert out.index.tolist() == [0, 1, 2]


def test_partial_merge_single_key():
    """Values are propagated through the join key and the key column is dropped."""
    df1 = pd.DataFrame({"k1": [1, 2, 3], "val": [np.nan, np.nan, np.nan]})
    df2 = pd.DataFrame({"k1": [1, 2, 3], "val": [10, 20, 30]})
    out = partial_merge(df1, df2, keys_to=[["k1"]], dropna_filters=["val"])
    assert "key" not in out.columns
    assert out["val"].tolist() == [10, 20, 30]


def test_partial_merge_multiple_keys():
    """Composite keys are matched across several column subsets."""
    df1 = pd.DataFrame({"k1": [1, 1, 2], "k2": ["a", "b", "a"], "val": [np.nan] * 3})
    df2 = pd.DataFrame({"k1": [1, 1, 2], "k2": ["a", "b", "a"], "val": [10, 20, 30]})
    out = partial_merge(df1, df2, keys_to=[["k1", "k2"]], dropna_filters=["val"])
    assert out["val"].tolist() == [10, 20, 30]
    # The temporary "key" column does not leak into the caller's frames.
    assert "key" not in df1.columns and "key" not in df2.columns
