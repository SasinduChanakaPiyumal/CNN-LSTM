#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Deep Learning for Time Series Forecasting - Main Script

This script orchestrates the entire time series forecasting workflow including:
- Data loading and preprocessing
- Exploratory data analysis and visualization
- Training multiple deep learning models (MLP, CNN, LSTM, CNN-LSTM)
- Model evaluation and comparison

The goal is to develop and compare different approaches to time-series problems.

Content:
* Time series visualization with plotly
* Transform time series dataset into supervised learning problem
* Multilayer Perceptron model for univariate time series forecasting
* Convolutional Neural Network model for univariate time series forecasting
* Long Short-Term Memory network model for univariate time series forecasting
* Hybrid CNN-LSTM model for univariate time series forecasting

Inspired by: How to Get Started with Deep Learning for Time Series Forecasting
https://machinelearningmastery.com/how-to-get-started-with-deep-learning-for-time-series-forecasting-7-day-mini-course/
"""

import warnings
import numpy as np
from tensorflow import set_random_seed
from numpy.random import seed
from plotly.offline import init_notebook_mode

# Import custom modules
from data_processing import (
    load_data, calculate_lag_size, aggregate_sales, filter_by_date,
    prepare_grouped_data, series_to_supervised, clean_series_data,
    prepare_train_test_split, reshape_for_cnn_lstm, reshape_for_cnn_lstm_hybrid
)
from models import (
    build_mlp_model, build_cnn_model, build_lstm_model, build_cnn_lstm_model,
    train_model
)
from visualization import (
    plot_daily_sales, plot_store_daily_sales, plot_item_daily_sales,
    compare_model_histories
)
from evaluation import evaluate_model, compare_all_models


# Configuration
warnings.filterwarnings("ignore")
init_notebook_mode(connected=True)

# Set seeds for reproducibility
set_random_seed(1)
seed(1)

# Hyperparameters
WINDOW = 29  # Number of past timesteps to use as features
EPOCHS = 40
BATCH_SIZE = 256
LEARNING_RATE = 0.0003
TEST_SIZE = 0.4
RANDOM_STATE = 0
SUBSEQUENCES = 2  # For CNN-LSTM hybrid model


def main():
    """Main execution function."""
    
    print("="*60)
    print("DEEP LEARNING FOR TIME SERIES FORECASTING")
    print("="*60)
    
    # ========================================================================
    # 1. DATA LOADING
    # ========================================================================
    print("\n[1/7] Loading data...")
    train, test = load_data(
        '../input/demand-forecasting-kernels-only/train.csv',
        '../input/demand-forecasting-kernels-only/test.csv'
    )
    
    print(f"Train set date range: {train['date'].min().date()} to {train['date'].max().date()}")
    print(f"Test set date range: {test['date'].min().date()} to {test['date'].max().date()}")
    
    # Calculate forecast lag
    lag_size = calculate_lag_size(train, test)
    print(f"Forecast lag size: {lag_size} days")
    
    # ========================================================================
    # 2. EXPLORATORY DATA ANALYSIS
    # ========================================================================
    print("\n[2/7] Performing exploratory data analysis...")
    daily_sales, store_daily_sales, item_daily_sales = aggregate_sales(train)
    
    # Visualize sales patterns (optional - uncomment to display)
    # plot_daily_sales(daily_sales)
    # plot_store_daily_sales(store_daily_sales)
    # plot_item_daily_sales(item_daily_sales)
    
    print(f"Total sales records: {len(train)}")
    print(f"Number of stores: {train['store'].nunique()}")
    print(f"Number of items: {train['item'].nunique()}")
    
    # ========================================================================
    # 3. DATA PREPROCESSING
    # ========================================================================
    print("\n[3/7] Preprocessing data...")
    
    # Subsample to reduce training time (last year of data)
    train = filter_by_date(train, start_date='2017-01-01')
    print(f"Filtered train set size: {len(train)} records")
    
    # Prepare grouped data
    train_gp = prepare_grouped_data(train)
    
    # Transform to supervised learning problem
    series = series_to_supervised(
        train_gp.drop('date', axis=1), 
        window=WINDOW, 
        lag=lag_size
    )
    print(f"Series shape after transformation: {series.shape}")
    
    # Clean series data
    series = clean_series_data(series, WINDOW, lag_size)
    print(f"Series shape after cleaning: {series.shape}")
    
    # Train/validation split
    X_train, X_valid, Y_train, Y_valid = prepare_train_test_split(
        series, lag_size, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train set shape: {X_train.shape}")
    print(f"Validation set shape: {X_valid.shape}")
    
    # Reshape for different model types
    X_train_series, X_valid_series = reshape_for_cnn_lstm(X_train, X_valid)
    X_train_series_sub, X_valid_series_sub = reshape_for_cnn_lstm_hybrid(
        X_train_series, X_valid_series, subsequences=SUBSEQUENCES
    )
    
    # ========================================================================
    # 4. BUILD AND TRAIN MLP MODEL
    # ========================================================================
    print("\n[4/7] Training MLP model...")
    model_mlp = build_mlp_model(input_dim=X_train.shape[1], lr=LEARNING_RATE)
    model_mlp.summary()
    
    mlp_history = train_model(
        model_mlp, X_train.values, Y_train, X_valid.values, Y_valid,
        epochs=EPOCHS, batch_size=BATCH_SIZE
    )
    
    # ========================================================================
    # 5. BUILD AND TRAIN CNN MODEL
    # ========================================================================
    print("\n[5/7] Training CNN model...")
    model_cnn = build_cnn_model(
        timesteps=X_train_series.shape[1],
        features=X_train_series.shape[2],
        lr=LEARNING_RATE
    )
    model_cnn.summary()
    
    cnn_history = train_model(
        model_cnn, X_train_series, Y_train, X_valid_series, Y_valid,
        epochs=EPOCHS, batch_size=BATCH_SIZE
    )
    
    # ========================================================================
    # 6. BUILD AND TRAIN LSTM MODEL
    # ========================================================================
    print("\n[6/7] Training LSTM model...")
    model_lstm = build_lstm_model(
        timesteps=X_train_series.shape[1],
        features=X_train_series.shape[2],
        lr=LEARNING_RATE
    )
    model_lstm.summary()
    
    lstm_history = train_model(
        model_lstm, X_train_series, Y_train, X_valid_series, Y_valid,
        epochs=EPOCHS, batch_size=BATCH_SIZE
    )
    
    # ========================================================================
    # 7. BUILD AND TRAIN CNN-LSTM HYBRID MODEL
    # ========================================================================
    print("\n[7/7] Training CNN-LSTM hybrid model...")
    model_cnn_lstm = build_cnn_lstm_model(
        subsequences_timesteps=X_train_series_sub.shape[2],
        features=X_train_series_sub.shape[3],
        lr=LEARNING_RATE
    )
    model_cnn_lstm.summary()
    
    cnn_lstm_history = train_model(
        model_cnn_lstm, X_train_series_sub, Y_train, X_valid_series_sub, Y_valid,
        epochs=EPOCHS, batch_size=BATCH_SIZE
    )
    
    # ========================================================================
    # 8. VISUALIZE TRAINING HISTORIES
    # ========================================================================
    print("\nGenerating training history comparison plots...")
    compare_model_histories(mlp_history, cnn_history, lstm_history, cnn_lstm_history)
    
    # ========================================================================
    # 9. EVALUATE ALL MODELS
    # ========================================================================
    print("\nEvaluating all models...")
    
    # Prepare data dictionary for comparison
    data_dict = {
        'X_train_mlp': X_train.values,
        'X_valid_mlp': X_valid.values,
        'X_train_cnn': X_train_series,
        'X_valid_cnn': X_valid_series,
        'X_train_lstm': X_train_series,
        'X_valid_lstm': X_valid_series,
        'X_train_cnn_lstm': X_train_series_sub,
        'X_valid_cnn_lstm': X_valid_series_sub,
        'Y_train': Y_train,
        'Y_valid': Y_valid
    }
    
    models_dict = {
        'mlp': model_mlp,
        'cnn': model_cnn,
        'lstm': model_lstm,
        'cnn_lstm': model_cnn_lstm
    }
    
    results = compare_all_models(models_dict, data_dict)
    
    # ========================================================================
    # CONCLUSION
    # ========================================================================
    print("\n" + "="*60)
    print("CONCLUSION")
    print("="*60)
    print("""
This script demonstrates different approaches to time series forecasting:

1. MLP: Treats input as independent features (no sequence awareness)
2. CNN: Uses convolutional layers to identify patterns between timesteps
3. LSTM: Designed for sequential data, captures long-term dependencies
4. CNN-LSTM: Combines CNN feature extraction with LSTM sequence processing

For better results, consider tuning:
- Window size (number of historical timesteps)
- Network topology (layers, units, activation functions)
- Learning rate and optimization parameters
- Training epochs and batch size

References:
- Machine Learning Mastery: Deep Learning for Time Series Forecasting
  https://machinelearningmastery.com/how-to-get-started-with-deep-learning-for-time-series-forecasting-7-day-mini-course/
    """)
    
    return models_dict, results


if __name__ == "__main__":
    models, results = main()
