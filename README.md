# Deep Learning for Time Series Forecasting

[![Python](https://img.shields.io/badge/Python-3.6%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-2.x-red.svg)](https://keras.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A comprehensive comparison of deep learning architectures for time series forecasting, implementing and evaluating four different neural network approaches: MLP, CNN, LSTM, and hybrid CNN-LSTM models.

![Time Series Forecasting](https://raw.githubusercontent.com/dimitreOliveira/MachineLearning/master/Kaggle/Store%20Item%20Demand%20Forecasting%20Challenge/time-series%20graph.png)

## 📋 Table of Contents

- [Purpose](#purpose)
- [Features](#features)
- [Architecture Overview](#architecture-overview)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Usage](#usage)
  - [Running the Full Pipeline](#running-the-full-pipeline)
  - [Running in Jupyter Notebook](#running-in-jupyter-notebook)
  - [Data Requirements](#data-requirements)
- [Model Descriptions](#model-descriptions)
- [Project Structure](#project-structure)
- [Results](#results)
- [Contributing](#contributing)
- [Acknowledgments](#acknowledgments)
- [License](#license)

## 🎯 Purpose

This project demonstrates how to apply various deep learning techniques to time series forecasting problems. It serves as:

- **Educational Resource**: Learn how to transform time series data into supervised learning problems
- **Model Comparison**: Compare the performance of different neural network architectures on the same dataset
- **Practical Implementation**: See working implementations of MLP, CNN, LSTM, and hybrid models for forecasting
- **Reproducible Research**: All code is provided with reproducible results using fixed random seeds

The project uses the Kaggle Store Item Demand Forecasting dataset to predict future sales based on historical data.

## ✨ Features

- **Time Series Visualization**: Interactive visualizations using Plotly for exploring temporal patterns
- **Data Transformation**: Convert time series data into supervised learning format with configurable window sizes
- **Multiple Model Architectures**:
  - Multilayer Perceptron (MLP)
  - 1D Convolutional Neural Network (CNN)
  - Long Short-Term Memory (LSTM)
  - Hybrid CNN-LSTM
- **Comprehensive Evaluation**: Compare models using MSE and RMSE metrics
- **Reproducible Results**: Fixed random seeds for consistent experiments

## 🏗️ Architecture Overview

The project implements a complete machine learning pipeline from data ingestion to model evaluation. For detailed architecture diagrams and component explanations, see [ARCHITECTURE.md](ARCHITECTURE.md).

**High-Level Pipeline**:
1. Data Loading → 2. EDA & Visualization → 3. Feature Engineering → 4. Model Training → 5. Evaluation & Comparison

## 🚀 Getting Started

### Prerequisites

- Python 3.6 or higher
- pip package manager
- (Optional) Jupyter Notebook for interactive exploration
- (Optional) GPU support for faster training

### Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd deep-learning-time-series-forecasting
```

2. **Create a virtual environment** (recommended):
```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n timeseries python=3.8
conda activate timeseries
```

3. **Install required dependencies**:
```bash
pip install -r requirements.txt
```

If `requirements.txt` doesn't exist, install manually:
```bash
pip install numpy pandas matplotlib scikit-learn
pip install tensorflow>=2.0.0  # or tensorflow-gpu for GPU support
pip install keras
pip install plotly
pip install jupyter  # Optional, for notebook support
```

4. **Download the dataset**:

The project expects the Kaggle Store Item Demand Forecasting dataset:
- Download from: [Kaggle Demand Forecasting Competition](https://www.kaggle.com/c/demand-forecasting-kernels-only/data)
- Place the files in: `../input/demand-forecasting-kernels-only/`
  - `train.csv`
  - `test.csv`

Alternatively, modify the data paths in the script to match your local setup.

## 📖 Usage

### Running the Full Pipeline

Execute the main Python script to run the complete pipeline:

```bash
python deep_learning_for_time_series_forecasting.py
```

**Note**: The script expects data files at `../input/demand-forecasting-kernels-only/`. Update the paths in lines 56-57 if your data is located elsewhere:

```python
train = pd.read_csv('path/to/your/train.csv', parse_dates=['date'])
test = pd.read_csv('path/to/your/test.csv', parse_dates=['date'])
```

### Running in Jupyter Notebook

For interactive exploration and step-by-step execution:

```bash
jupyter notebook Deep_Learning_for_Time_Series_Forecasting.ipynb
```

This allows you to:
- Run cells individually to understand each step
- Visualize intermediate results
- Modify parameters and re-run experiments
- View interactive Plotly charts

### Data Requirements

The input data should have the following structure:

**train.csv**:
| date | store | item | sales |
|------|-------|------|-------|
| 2013-01-01 | 1 | 1 | 13 |
| 2013-01-01 | 1 | 2 | 11 |
| ... | ... | ... | ... |

**Columns**:
- `date`: Date of the observation (YYYY-MM-DD format)
- `store`: Store identifier (integer)
- `item`: Item identifier (integer)
- `sales`: Number of items sold (integer)

### Configuration

Key parameters you can modify in the script:

```python
# Time window configuration
window = 29        # Number of past timesteps to use as features
lag = 90          # Number of days ahead to forecast

# Model training parameters
epochs = 40       # Number of training epochs
batch = 256       # Batch size
lr = 0.0003       # Learning rate

# Data subsetting
train = train[(train['date'] >= '2017-01-01')]  # Use last year only
```

## 🧠 Model Descriptions

### 1. Multilayer Perceptron (MLP)
- **Architecture**: Simple feedforward neural network
- **Input Shape**: `[samples, timesteps]`
- **Characteristics**: Treats input as flat features without sequence awareness
- **Use Case**: Baseline model, fast training

### 2. Convolutional Neural Network (CNN)
- **Architecture**: 1D convolutions + max pooling + dense layers
- **Input Shape**: `[samples, timesteps, features]`
- **Characteristics**: Learns local patterns in the time series
- **Use Case**: Good for detecting short-term patterns and trends

### 3. Long Short-Term Memory (LSTM)
- **Architecture**: LSTM layer + dense output
- **Input Shape**: `[samples, timesteps, features]`
- **Characteristics**: Captures long-term dependencies in sequences
- **Use Case**: Best for learning complex temporal patterns

### 4. CNN-LSTM Hybrid
- **Architecture**: CNN layers wrapped in TimeDistributed + LSTM + dense
- **Input Shape**: `[samples, subsequences, timesteps, features]`
- **Characteristics**: CNN extracts features from subsequences, LSTM combines them
- **Use Case**: Optimal for very long sequences with both local and global patterns

## 📁 Project Structure

```
.
├── README.md                                           # This file
├── ARCHITECTURE.md                                     # Detailed architecture documentation
├── CONTRIBUTING.md                                     # Contribution guidelines
├── Deep_Learning_for_Time_Series_Forecasting.ipynb   # Jupyter notebook
├── deep_learning_for_time_series_forecasting.py      # Main Python script
├── requirements.txt                                    # Python dependencies (create this)
└── input/
    └── demand-forecasting-kernels-only/
        ├── train.csv                                   # Training data
        └── test.csv                                    # Test data
```

## 📊 Results

The project evaluates all models using:
- **Training Loss**: Mean Squared Error (MSE) during training
- **Validation Loss**: MSE on held-out validation set
- **RMSE**: Root Mean Squared Error for interpretability

Example output:
```
MLP Model:
Train rmse: XX.XX
Validation rmse: XX.XX

CNN Model:
Train rmse: XX.XX
Validation rmse: XX.XX

LSTM Model:
Train rmse: XX.XX
Validation rmse: XX.XX

CNN-LSTM Model:
Train rmse: XX.XX
Validation rmse: XX.XX
```

The script also generates comparative plots showing training and validation loss curves for all models.

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines on:
- How to submit issues
- How to propose new features
- Code style and standards
- Pull request process

## 🙏 Acknowledgments

This project was inspired by the excellent tutorial at [Machine Learning Mastery](https://machinelearningmastery.com/how-to-get-started-with-deep-learning-for-time-series-forecasting-7-day-mini-course/).

- Dataset: [Kaggle Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only)
- Original concepts from Machine Learning Mastery's 7-Day Mini-Course

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Contact & Support

- **Issues**: Please use the GitHub issue tracker for bug reports and feature requests
- **Questions**: For questions about usage, please create a discussion thread

---

**Happy Forecasting! 📈**
