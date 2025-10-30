import io
import re


def test_lstm_validation_line_uses_lstm_predict():
    """Test that LSTM validation predictions use the correct LSTM model, not CNN model."""
    # Read the source file
    with io.open('deep_learning_for_time_series_forecasting.py', 'r', encoding='utf-8') as f:
        src = f.read()

    # Find the LSTM evaluation section
    # Ensure that the validation prediction line uses model_lstm.predict
    assert re.search(r"lstm_valid_pred\s*=\s*model_lstm\.predict\(", src), (
        'Expected LSTM validation prediction to use model_lstm.predict(...)')

    # And ensure it does not incorrectly use the CNN model
    assert not re.search(r"lstm_valid_pred\s*=\s*model_cnn\.predict\(", src), (
        'LSTM validation prediction incorrectly uses model_cnn.predict(...)')


def test_all_models_use_correct_predict_methods():
    """Test that all model predictions use their corresponding models."""
    # Read the source file
    with io.open('deep_learning_for_time_series_forecasting.py', 'r', encoding='utf-8') as f:
        src = f.read()
    
    # Test MLP model predictions
    assert re.search(r"mlp_train_pred\s*=\s*model_mlp\.predict\(", src), (
        'Expected MLP train prediction to use model_mlp.predict(...)')
    assert re.search(r"mlp_valid_pred\s*=\s*model_mlp\.predict\(", src), (
        'Expected MLP validation prediction to use model_mlp.predict(...)')
    
    # Test CNN model predictions
    assert re.search(r"cnn_train_pred\s*=\s*model_cnn\.predict\(", src), (
        'Expected CNN train prediction to use model_cnn.predict(...)')
    assert re.search(r"cnn_valid_pred\s*=\s*model_cnn\.predict\(", src), (
        'Expected CNN validation prediction to use model_cnn.predict(...)')
    
    # Test LSTM model predictions
    assert re.search(r"lstm_train_pred\s*=\s*model_lstm\.predict\(", src), (
        'Expected LSTM train prediction to use model_lstm.predict(...)')
    assert re.search(r"lstm_valid_pred\s*=\s*model_lstm\.predict\(", src), (
        'Expected LSTM validation prediction to use model_lstm.predict(...)')
    
    # Test CNN-LSTM model predictions
    assert re.search(r"cnn_lstm_train_pred\s*=\s*model_cnn_lstm\.predict\(", src), (
        'Expected CNN-LSTM train prediction to use model_cnn_lstm.predict(...)')
    assert re.search(r"cnn_lstm_valid_pred\s*=\s*model_cnn_lstm\.predict\(", src), (
        'Expected CNN-LSTM validation prediction to use model_cnn_lstm.predict(...)')
    
    # Ensure no cross-contamination between models
    assert not re.search(r"lstm_valid_pred\s*=\s*model_cnn\.predict\(", src), (
        'LSTM validation prediction should NOT use model_cnn.predict(...)')
    assert not re.search(r"cnn_valid_pred\s*=\s*model_lstm\.predict\(", src), (
        'CNN validation prediction should NOT use model_lstm.predict(...)')
