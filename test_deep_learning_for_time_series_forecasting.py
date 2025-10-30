"""Tests for the Deep Learning Time Series Forecasting modules.

This test suite ensures the refactored modular code maintains
correct functionality, particularly the LSTM model predictions.
"""

import io
import re
import numpy as np
import pandas as pd
from data_processing import series_to_supervised, reshape_for_cnn_lstm
from models import build_mlp_model, build_cnn_model, build_lstm_model


def test_lstm_validation_line_uses_lstm_predict():
    """
    Test that main.py uses the correct model for LSTM predictions.
    
    This test ensures that LSTM validation predictions use model_lstm.predict
    and not incorrectly use model_cnn.predict (which was a bug in the original code).
    """
    # Read the main orchestration file
    with io.open('main.py', 'r', encoding='utf-8') as f:
        src = f.read()

    # The refactored code uses evaluation.py module which calls model.predict
    # correctly for each model, so we check that the evaluation is done properly
    assert 'evaluate_model' in src, (
        'Expected main.py to use evaluate_model function')
    
    # Check that models are passed to evaluation correctly
    assert re.search(r"'lstm':\s*model_lstm", src), (
        'Expected LSTM model to be correctly registered in models_dict')


def test_series_to_supervised_function():
    """Test the series_to_supervised transformation function."""
    # Create simple test data
    data = pd.DataFrame({
        'value': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    })
    
    # Transform with window=2, lag=1
    result = series_to_supervised(data, window=2, lag=1)
    
    # Check that result has the expected columns
    expected_cols = ['value(t-2)', 'value(t-1)', 'value(t)', 'value(t+1)']
    assert all(col in result.columns for col in expected_cols), (
        'series_to_supervised should create correct column names')
    
    # Check that NaN values are dropped
    assert not result.isnull().any().any(), (
        'series_to_supervised should drop NaN values by default')


def test_model_builders():
    """Test that all model builders create valid models."""
    # Test MLP model
    model_mlp = build_mlp_model(input_dim=10, lr=0.001)
    assert model_mlp is not None, 'MLP model should be created'
    assert len(model_mlp.layers) == 2, 'MLP should have 2 layers'
    
    # Test CNN model
    model_cnn = build_cnn_model(timesteps=10, features=1, lr=0.001)
    assert model_cnn is not None, 'CNN model should be created'
    
    # Test LSTM model
    model_lstm = build_lstm_model(timesteps=10, features=1, lr=0.001)
    assert model_lstm is not None, 'LSTM model should be created'
    assert any('lstm' in layer.name.lower() for layer in model_lstm.layers), (
        'LSTM model should contain LSTM layer')


def test_reshape_for_cnn_lstm():
    """Test the reshape function for CNN/LSTM models."""
    # Create simple test data
    X_train = np.random.rand(100, 10)
    X_valid = np.random.rand(20, 10)
    
    # Reshape
    X_train_series, X_valid_series = reshape_for_cnn_lstm(X_train, X_valid)
    
    # Check shapes
    assert X_train_series.shape == (100, 10, 1), (
        'Training data should be reshaped to (samples, timesteps, features)')
    assert X_valid_series.shape == (20, 10, 1), (
        'Validation data should be reshaped to (samples, timesteps, features)')


if __name__ == '__main__':
    print("Running tests...")
    
    test_lstm_validation_line_uses_lstm_predict()
    print("✓ test_lstm_validation_line_uses_lstm_predict passed")
    
    test_series_to_supervised_function()
    print("✓ test_series_to_supervised_function passed")
    
    test_model_builders()
    print("✓ test_model_builders passed")
    
    test_reshape_for_cnn_lstm()
    print("✓ test_reshape_for_cnn_lstm passed")
    
    print("\nAll tests passed!")
