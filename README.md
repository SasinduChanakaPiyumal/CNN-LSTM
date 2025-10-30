# Deep Learning for Time Series Forecasting

This project demonstrates different deep learning approaches to time series forecasting, including MLP, CNN, LSTM, and CNN-LSTM hybrid models.

## Project Structure

The codebase has been refactored from a monolithic script into well-organized, modular components:

```
.
├── main.py                          # Main orchestration script
├── data_processing.py               # Data loading and preprocessing
├── models.py                        # Neural network model definitions
├── visualization.py                 # Plotting and visualization functions
├── evaluation.py                    # Model evaluation and comparison
├── test_deep_learning_for_time_series_forecasting.py  # Unit tests
└── README.md                        # This file
```

## Module Descriptions

### 📊 data_processing.py
Contains all data loading and preprocessing functions:
- `load_data()` - Load training and test datasets
- `calculate_lag_size()` - Calculate forecast horizon
- `aggregate_sales()` - Aggregate sales by different dimensions
- `series_to_supervised()` - Transform time series to supervised learning format
- `reshape_for_cnn_lstm()` - Reshape data for sequential models
- And more preprocessing utilities

### 🧠 models.py
Neural network model builders:
- `build_mlp_model()` - Multilayer Perceptron (treats input independently)
- `build_cnn_model()` - Convolutional Neural Network (pattern recognition)
- `build_lstm_model()` - Long Short-Term Memory (sequence learning)
- `build_cnn_lstm_model()` - Hybrid CNN-LSTM (combines both approaches)
- `train_model()` - Universal training function

### 📈 visualization.py
Visualization functions for EDA and results:
- `plot_daily_sales()` - Overall daily sales trends
- `plot_store_daily_sales()` - Sales by store
- `plot_item_daily_sales()` - Sales by item
- `compare_model_histories()` - Training history comparison

### 📏 evaluation.py
Model evaluation and comparison:
- `evaluate_model()` - Calculate RMSE for train/validation sets
- `compare_all_models()` - Compare performance across all models

### 🎯 main.py
Main orchestration script that:
1. Loads and explores data
2. Preprocesses and transforms data
3. Builds and trains all four models
4. Compares and evaluates results

## Usage

Run the main script to execute the entire pipeline:

```bash
python main.py
```

Run tests to verify functionality:

```bash
python test_deep_learning_for_time_series_forecasting.py
```

## Model Approaches

### 1. MLP (Multilayer Perceptron)
- **Input shape**: `[samples, timesteps]`
- **Characteristics**: Treats features independently, no sequence awareness
- **Use case**: Baseline model

### 2. CNN (Convolutional Neural Network)
- **Input shape**: `[samples, timesteps, features]`
- **Characteristics**: Uses convolutions to identify patterns between timesteps
- **Use case**: Pattern recognition in time series

### 3. LSTM (Long Short-Term Memory)
- **Input shape**: `[samples, timesteps, features]`
- **Characteristics**: Designed for sequential data, captures long-term dependencies
- **Use case**: When temporal order and long-term patterns matter

### 4. CNN-LSTM Hybrid
- **Input shape**: `[samples, subsequences, timesteps, features]`
- **Characteristics**: CNN extracts features from subsequences, LSTM processes sequence
- **Use case**: Very long input sequences that benefit from hierarchical processing

## Benefits of Refactoring

### ✅ Improved Readability
- Each module has a single, clear responsibility
- Functions are well-documented with docstrings
- Logical separation of concerns

### ✅ Enhanced Maintainability
- Changes to one component don't affect others
- Easier to debug and update individual modules
- Clear interfaces between modules

### ✅ Better Testability
- Individual functions can be unit tested
- Mock data can be easily created for testing
- Regression testing is straightforward

### ✅ Increased Reusability
- Model builders can be imported into other projects
- Data preprocessing functions are reusable
- Evaluation functions work with any Keras model

### ✅ Cleaner Organization
- ~346 lines of monolithic code → 5 focused modules
- Each file is <200 lines
- Easy to navigate and understand

## Configuration

Key hyperparameters in `main.py`:
- `WINDOW = 29` - Number of historical timesteps
- `EPOCHS = 40` - Training epochs
- `BATCH_SIZE = 256` - Batch size
- `LEARNING_RATE = 0.0003` - Adam optimizer learning rate
- `TEST_SIZE = 0.4` - Validation split ratio

## References

This project is inspired by:
- [How to Get Started with Deep Learning for Time Series Forecasting](https://machinelearningmastery.com/how-to-get-started-with-deep-learning-for-time-series-forecasting-7-day-mini-course/)

## Requirements

- Python 3.x
- TensorFlow/Keras
- NumPy
- Pandas
- Matplotlib
- Plotly
- scikit-learn

## License

This is an educational project demonstrating code refactoring and deep learning for time series.
