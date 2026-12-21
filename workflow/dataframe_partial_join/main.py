"""Optimized partial merge utilities for large dataframes."""

import os

import numpy as np
import pandas as pd
from IPython.display import clear_output


def get_key(key):
    """
    Build a join key by concatenating the string representation of its values.

    Parameters
    ----------
    - key: tuple or list of values, values to concatenate

    Returns
    -------
    - str: concatenated string key
    """
    return "".join(map(str, key))


def cat_key(x):
    """
    Convert a value to string, mapping missing values to an empty string.

    Parameters
    ----------
    - x: any value, value to convert

    Returns
    -------
    - str: string representation of x, or "" if x is NaN
    """
    return "" if pd.isna(x) else str(x)


def get_cat_key(df):
    """
    Apply the categorical key conversion to each column of a dataframe.

    Parameters
    ----------
    - df: pandas.DataFrame, dataframe to convert

    Returns
    -------
    - ndarray: array of string representations of each row
    """
    return df.apply(lambda col: col.map(cat_key)).values


def get_all_keys(df, _list):
    """
    Return the concatenated join keys for the given subset of columns.

    Parameters
    ----------
    - df: pandas.DataFrame, dataframe to extract keys from
    - _list: list of str, columns used to build the key

    Returns
    -------
    - list of str: one join key per row
    """
    keys_ = get_cat_key(df[_list])
    return ["".join(map(str, row)) for row in keys_]


def get_keys(df, _list):
    """
    Return the join keys for the given subset of columns.

    Parameters
    ----------
    - df: pandas.DataFrame, dataframe to extract keys from
    - _list: list of str, columns used to build the key

    Returns
    -------
    - list of str: one join key per row
    """
    return get_all_keys(df, _list)


def clear_console():
    """Clear the notebook output and the terminal console."""
    clear_output(wait=True)
    os.system("cls" if os.name in ("nt", "dos") else "clear")


def rename_cols(df):
    """
    Merge _x/_y column pairs into a single column after matching.

    Parameters
    ----------
    - df: pandas.DataFrame, dataframe with _x/_y column pairs

    Returns
    -------
    - pandas.DataFrame: dataframe with the merged columns
    """
    for col in df.columns:
        if col.endswith("_x"):
            base_col = col[:-2]
            if base_col + "_y" in df.columns:
                df[base_col] = df[col].fillna(df[base_col + "_y"])
                df.drop([col, base_col + "_y"], axis=1, inplace=True)
    return df


####################################################################################


def like_filter(df, filters):
    """
    Return the columns of a dataframe whose names contain any of the filters.

    Parameters
    ----------
    - df: pandas.DataFrame, dataframe to search
    - filters: list of str, substrings to look for in column names

    Returns
    -------
    - list of str: matching column names
    """
    matches = []
    for f in filters:
        for col in df.filter(like=f).columns:
            if col not in matches:
                matches.append(col)
    return matches


def make_match(df1, df2, subset, key, dropna_filters):
    """
    Left-merge two dataframes on the key, filling NaN-filtered rows first.

    Parameters
    ----------
    - df1: pandas.DataFrame, dataframe to merge into
    - df2: pandas.DataFrame, dataframe with the values to fill
    - subset: list of str or None, columns used to drop duplicated rows
    - key: list of str, join key column
    - dropna_filters: list of str, columns checked for NaN values

    Returns
    -------
    - pandas.DataFrame: merged and deduplicated dataframe
    """
    df1 = df1.drop_duplicates(subset=key)
    df3 = df2[df2[dropna_filters].isnull().any(axis=1)].merge(df1, how="left", on=key)
    df3 = rename_cols(df3)

    if len(df3) == len(df2):
        df2 = df2.combine_first(df3)
    else:
        df2 = df2.merge(df1, how="left", on=key)
        df2 = rename_cols(df2)

    if subset:
        df2 = df2.drop_duplicates(subset=subset)
    else:
        df2 = df2.drop_duplicates()

    return df2


def return_df(list_df_):
    """
    Return the concatenation of a list of dataframes.

    Parameters
    ----------
    - list_df_: list of pandas.DataFrame, dataframes to concatenate

    Returns
    -------
    - pandas.DataFrame: concatenated dataframe
    """
    return pd.concat(list_df_, ignore_index=True)


def partial_merge(df1, df2, keys_to, n=None, dropna_filters=None, subset=None):
    """
    Merge df1 and df2 progressively on the given key columns.

    Parameters
    ----------
    - df1: pandas.DataFrame, dataframe to be filled
    - df2: pandas.DataFrame, dataframe with the values to fill
    - keys_to: list of column lists, subsets of columns used to build the join key
    - n: int or None, size of the chunks used when merging progressively
    - dropna_filters: list of str, columns checked for NaN values
    - subset: list of str or None, columns used to drop duplicated rows

    Returns
    -------
    - pandas.DataFrame: merged dataframe without the temporary key column
    """
    if dropna_filters is None:
        dropna_filters = []
    if n:
        list_df_ = [df1.iloc[i : i + n].copy() for i in range(0, df1.shape[0], n)]
        count = 0
        for j in keys_to:
            progress = 0
            for k, df in enumerate(list_df_):
                df["key"] = get_keys(df, j)
                df2["key"] = get_keys(df2, j)
                print("Progress : ", "{:.2%}".format(count / len(keys_to)))
                print("aggregation : ", "{:,}".format(count))
                print(
                    "Total Size df1: ",
                    "{:,}".format(len(df1)),
                    "| Total Size df2: ",
                    "{:,}".format(len(df2)),
                )
                print("Partial Progress : ", "{:.2%}".format(progress / len(list_df_)))
                list_df_[k] = make_match(df2, df, subset, ["key"], dropna_filters)
                clear_console()
                progress += 1
            count += 1
            df1 = return_df(list_df_)
    else:
        count = 0
        for j in keys_to:
            df1["key"] = get_keys(df1, j)
            df2["key"] = get_keys(df2, j)
            print("Progress : ", "{:.2%}".format(count / len(keys_to)))
            print("aggregation : ", "{:,}".format(count))
            print(
                "Total Size df1: ",
                "{:,}".format(len(df1)),
                "| Total Size df2: ",
                "{:,}".format(len(df2)),
            )
            df1 = make_match(df2, df1, subset, ["key"], dropna_filters)
            clear_console()
            count += 1
    df1 = df1.drop(columns=["key"])
    return df1


####################################################################################
