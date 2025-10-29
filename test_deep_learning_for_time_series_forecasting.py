import io
import re


def test_lstm_validation_line_uses_lstm_predict():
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
