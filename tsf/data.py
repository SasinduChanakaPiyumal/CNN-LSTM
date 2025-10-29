"""
Data utilities for time series forecasting.

This module contains helpers to:
- Convert a multivariate time series DataFrame into a supervised learning
  representation with configurable window and forecast horizon (lag).
- Prepare the specific supervised series used in the notebook from a raw
  train DataFrame by grouping, shifting, and cleaning columns.
- Split features/labels into train/validation sets.

The functions are intentionally light-weight to keep parity with the
original notebook behavior.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class SupervisedSpec:
    window: int
    lag: int


def series_to_supervised(data: pd.DataFrame, window: int = 1, lag: int = 1, dropnan: bool = True) -> pd.DataFrame:
    """Convert a DataFrame into a supervised learning dataset.

    Parameters
    ----------
    data: pd.DataFrame
        Input time-ordered data. Each column will be shifted.
    window: int
        Number of past steps to include (t-1 .. t-window).
    lag: int
        Forecast horizon (t+lag) that becomes the target.
    dropnan: bool
        Whether to drop rows with any NaNs introduced by shifting.

    Returns
    -------
    pd.DataFrame
        Concatenated DataFrame with columns named like `col(t-1)`, `col(t)`, `col(t+lag)`.
    """
    cols, names = list(), list()
    # Past timesteps (t-window .. t-1)
    for i in range(window, 0, -1):
        cols.append(data.shift(i))
        names += [f"{col}(t-{i})" for col in data.columns]
    # Current timestep (t)
    cols.append(data)
    names += [f"{col}(t)" for col in data.columns]
    # Target timestep (t+lag)
    cols.append(data.shift(-lag))
    names += [f"{col}(t+{lag})" for col in data.columns]

    agg = pd.concat(cols, axis=1)
    agg.columns = names
    if dropnan:
        agg.dropna(inplace=True)
    return agg


def prepare_supervised_series(train_df: pd.DataFrame, spec: SupervisedSpec) -> pd.DataFrame:
    """Prepare the supervised series from the raw `train` DataFrame.

    Steps mirror the original notebook logic:
    - Sort and group by item, store, date, aggregating mean sales.
    - Create supervised representation with `series_to_supervised`.
    - Filter rows where shifted item/store match current values.
    - Drop item/store columns from past and target, keep only sales target.
    """
    # Aggregate per item, store, date
    gp = train_df.sort_values('date').groupby(['item', 'store', 'date'], as_index=False)
    gp = gp.agg({'sales': ['mean']})
    gp.columns = ['item', 'store', 'date', 'sales']

    # Create supervised
    series = series_to_supervised(gp.drop('date', axis=1), window=spec.window, lag=spec.lag)

    # Keep consistent entity rows
    last_item = f"item(t-{spec.window})"
    last_store = f"store(t-{spec.window})"
    series = series[(series['store(t)'] == series[last_store])]
    series = series[(series['item(t)'] == series[last_item])]

    # Drop entity columns across shifts and target
    columns_to_drop = [f"{col}(t+{spec.lag})" for col in ['item', 'store']]
    for i in range(spec.window, 0, -1):
        columns_to_drop += [f"{col}(t-{i})" for col in ['item', 'store']]
    series = series.drop(columns_to_drop, axis=1)
    series = series.drop(['item(t)', 'store(t)'], axis=1)
    return series


def train_valid_split(series: pd.DataFrame, lag: int, test_size: float = 0.4, random_state: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Split supervised series into train/validation features and labels.

    Parameters mirror original code. Label column is `sales(t+lag)`.
    """
    labels_col = f"sales(t+{lag})"
    labels = series[labels_col]
    features = series.drop(labels_col, axis=1)
    X_train, X_valid, Y_train, Y_valid = train_test_split(features, labels.values, test_size=test_size, random_state=random_state)
    return X_train, X_valid, Y_train, Y_valid
