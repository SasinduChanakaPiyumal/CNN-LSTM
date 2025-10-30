"""Data Processing Module

This module contains functions for loading and preprocessing time series data
for deep learning forecasting models.
"""

import pandas as pd
import numpy as np


def load_data(train_path, test_path):
    """
    Load training and test datasets.
    
    Args:
        train_path (str): Path to training CSV file
        test_path (str): Path to test CSV file
        
    Returns:
        tuple: (train_df, test_df) pandas DataFrames
    """
    train = pd.read_csv(train_path, parse_dates=['date'])
    test = pd.read_csv(test_path, parse_dates=['date'])
    return train, test


def calculate_lag_size(train, test):
    """
    Calculate the forecast lag size (number of days to forecast).
    
    Args:
        train (pd.DataFrame): Training dataset
        test (pd.DataFrame): Test dataset
        
    Returns:
        int: Number of days between last train date and last test date
    """
    lag_size = (test['date'].max().date() - train['date'].max().date()).days
    return lag_size


def aggregate_sales(train):
    """
    Aggregate sales data by different dimensions.
    
    Args:
        train (pd.DataFrame): Training dataset
        
    Returns:
        tuple: (daily_sales, store_daily_sales, item_daily_sales) DataFrames
    """
    daily_sales = train.groupby('date', as_index=False)['sales'].sum()
    store_daily_sales = train.groupby(['store', 'date'], as_index=False)['sales'].sum()
    item_daily_sales = train.groupby(['item', 'date'], as_index=False)['sales'].sum()
    return daily_sales, store_daily_sales, item_daily_sales


def filter_by_date(train, start_date='2017-01-01'):
    """
    Filter training data to keep only records after a specific date.
    
    Args:
        train (pd.DataFrame): Training dataset
        start_date (str): Start date for filtering (default: '2017-01-01')
        
    Returns:
        pd.DataFrame: Filtered training dataset
    """
    return train[train['date'] >= start_date].copy()


def prepare_grouped_data(train):
    """
    Rearrange dataset by sorting and grouping for time series transformation.
    
    Args:
        train (pd.DataFrame): Training dataset
        
    Returns:
        pd.DataFrame: Prepared grouped dataset
    """
    train_gp = train.sort_values('date').groupby(['item', 'store', 'date'], as_index=False)
    train_gp = train_gp.agg({'sales': ['mean']})
    train_gp.columns = ['item', 'store', 'date', 'sales']
    return train_gp


def series_to_supervised(data, window=1, lag=1, dropnan=True):
    """
    Transform time series data into supervised learning format.
    
    Creates lagged features for time series forecasting by shifting the data
    to create input features (past observations) and target variables (future observations).
    
    Args:
        data (pd.DataFrame): Input time series data
        window (int): Number of past time steps to use as features
        lag (int): Number of time steps ahead to forecast
        dropnan (bool): Whether to drop rows with NaN values
        
    Returns:
        pd.DataFrame: Transformed dataset with lagged features and targets
    """
    cols, names = list(), list()
    
    # Input sequence (t-n, ... t-1)
    for i in range(window, 0, -1):
        cols.append(data.shift(i))
        names += [('%s(t-%d)' % (col, i)) for col in data.columns]
    
    # Current timestep (t=0)
    cols.append(data)
    names += [('%s(t)' % (col)) for col in data.columns]
    
    # Target timestep (t=lag)
    cols.append(data.shift(-lag))
    names += [('%s(t+%d)' % (col, lag)) for col in data.columns]
    
    # Put it all together
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    
    # Drop rows with NaN values
    if dropnan:
        agg.dropna(inplace=True)
    
    return agg


def clean_series_data(series, window, lag):
    """
    Clean the supervised series data by removing inconsistent rows and unwanted columns.
    
    Args:
        series (pd.DataFrame): Supervised learning dataset
        window (int): Window size used in series_to_supervised
        lag (int): Lag size used in series_to_supervised
        
    Returns:
        pd.DataFrame: Cleaned dataset
    """
    # Drop rows with different item or store values than the shifted columns
    last_item = 'item(t-%d)' % window
    last_store = 'store(t-%d)' % window
    series = series[(series['store(t)'] == series[last_store])]
    series = series[(series['item(t)'] == series[last_item])]
    
    # Remove unwanted columns
    columns_to_drop = [('%s(t+%d)' % (col, lag)) for col in ['item', 'store']]
    for i in range(window, 0, -1):
        columns_to_drop += [('%s(t-%d)' % (col, i)) for col in ['item', 'store']]
    series.drop(columns_to_drop, axis=1, inplace=True)
    series.drop(['item(t)', 'store(t)'], axis=1, inplace=True)
    
    return series


def prepare_train_test_split(series, lag_size, test_size=0.4, random_state=0):
    """
    Split the series data into training and validation sets.
    
    Args:
        series (pd.DataFrame): Prepared series dataset
        lag_size (int): Forecast lag size
        test_size (float): Proportion of data to use for validation
        random_state (int): Random seed for reproducibility
        
    Returns:
        tuple: (X_train, X_valid, Y_train, Y_valid)
    """
    from sklearn.model_selection import train_test_split
    
    # Extract labels
    labels_col = 'sales(t+%d)' % lag_size
    labels = series[labels_col]
    features = series.drop(labels_col, axis=1)
    
    X_train, X_valid, Y_train, Y_valid = train_test_split(
        features, labels.values, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_valid, Y_train, Y_valid


def reshape_for_cnn_lstm(X_train, X_valid):
    """
    Reshape data for CNN and LSTM models.
    
    Reshapes from [samples, timesteps] to [samples, timesteps, features].
    
    Args:
        X_train (np.ndarray or pd.DataFrame): Training features
        X_valid (np.ndarray or pd.DataFrame): Validation features
        
    Returns:
        tuple: (X_train_series, X_valid_series) reshaped arrays
    """
    if hasattr(X_train, 'values'):
        X_train = X_train.values
    if hasattr(X_valid, 'values'):
        X_valid = X_valid.values
        
    X_train_series = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_valid_series = X_valid.reshape((X_valid.shape[0], X_valid.shape[1], 1))
    
    return X_train_series, X_valid_series


def reshape_for_cnn_lstm_hybrid(X_train_series, X_valid_series, subsequences=2):
    """
    Reshape data for CNN-LSTM hybrid model.
    
    Reshapes from [samples, timesteps, features] to [samples, subsequences, timesteps, features].
    
    Args:
        X_train_series (np.ndarray): Training features (3D)
        X_valid_series (np.ndarray): Validation features (3D)
        subsequences (int): Number of subsequences to split data into
        
    Returns:
        tuple: (X_train_series_sub, X_valid_series_sub) reshaped arrays
    """
    timesteps = X_train_series.shape[1] // subsequences
    X_train_series_sub = X_train_series.reshape(
        (X_train_series.shape[0], subsequences, timesteps, 1)
    )
    X_valid_series_sub = X_valid_series.reshape(
        (X_valid_series.shape[0], subsequences, timesteps, 1)
    )
    
    return X_train_series_sub, X_valid_series_sub
