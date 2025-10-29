# Architecture Documentation

This document provides a detailed overview of the Deep Learning for Time Series Forecasting project architecture, including system components, data flow, and model architectures.

## 📋 Table of Contents

- [System Overview](#system-overview)
- [High-Level Architecture](#high-level-architecture)
- [Data Pipeline](#data-pipeline)
- [Data Transformation](#data-transformation)
- [Model Architectures](#model-architectures)
  - [MLP Architecture](#mlp-architecture)
  - [CNN Architecture](#cnn-architecture)
  - [LSTM Architecture](#lstm-architecture)
  - [CNN-LSTM Architecture](#cnn-lstm-architecture)
- [Evaluation Pipeline](#evaluation-pipeline)
- [Component Details](#component-details)

## 🏗️ System Overview

The system implements a complete machine learning pipeline for time series forecasting, from raw data ingestion to model comparison. It follows a modular design where each component has a specific responsibility.

**Key Design Principles**:
- **Modularity**: Each stage (loading, preprocessing, modeling, evaluation) is independent
- **Reproducibility**: Fixed random seeds ensure consistent results
- **Comparability**: All models use the same data preprocessing and evaluation metrics
- **Extensibility**: Easy to add new models or preprocessing steps

## 📊 High-Level Architecture

```mermaid
graph TB
    subgraph "Data Layer"
        A[train.csv] --> B[Data Loading]
        A1[test.csv] --> B
        B --> C[Raw DataFrame]
    end
    
    subgraph "Exploration Layer"
        C --> D[EDA & Visualization]
        D --> E[Daily Sales Analysis]
        D --> F[Store-wise Analysis]
        D --> G[Item-wise Analysis]
    end
    
    subgraph "Preprocessing Layer"
        C --> H[Data Sorting & Grouping]
        H --> I[Time Series Transform]
        I --> J[Feature Matrix]
        J --> K[Train/Valid Split]
    end
    
    subgraph "Model Layer"
        K --> L1[MLP Model]
        K --> L2[CNN Model]
        K --> L3[LSTM Model]
        K --> L4[CNN-LSTM Model]
    end
    
    subgraph "Evaluation Layer"
        L1 --> M[Predictions]
        L2 --> M
        L3 --> M
        L4 --> M
        M --> N[RMSE Calculation]
        M --> O[Loss Visualization]
        N --> P[Model Comparison]
        O --> P
    end
    
    style B fill:#e1f5ff
    style I fill:#fff4e1
    style L1 fill:#ffe1e1
    style L2 fill:#ffe1e1
    style L3 fill:#ffe1e1
    style L4 fill:#ffe1e1
    style P fill:#e1ffe1
```

## 🔄 Data Pipeline

The data pipeline transforms raw time series data into a format suitable for supervised learning.

```mermaid
flowchart LR
    A[Raw CSV Files] --> B[Load with Pandas]
    B --> C{Data Validation}
    C -->|Valid| D[Parse Dates]
    C -->|Invalid| E[Error Handler]
    D --> F[Group by Store/Item/Date]
    F --> G[Aggregate Sales]
    G --> H[Sort by Date]
    H --> I[Feature Engineering]
    I --> J[Ready for Modeling]
    
    style A fill:#e3f2fd
    style J fill:#c8e6c9
    style E fill:#ffcdd2
```

### Data Flow Stages

1. **Data Loading**: Read CSV files with date parsing
2. **Data Validation**: Check for missing values and data types
3. **Aggregation**: Group sales by time period and entity
4. **Sorting**: Ensure chronological order
5. **Feature Engineering**: Create lag features and targets

## 🔀 Data Transformation

The core transformation converts time series into supervised learning format using a sliding window approach.

```mermaid
graph TD
    A[Original Time Series] --> B[Define Window Size: 29]
    B --> C[Define Forecast Horizon: 90]
    C --> D[Apply Sliding Window]
    D --> E[Create Feature Matrix]
    
    subgraph "Sliding Window Process"
        E --> F[t-29 ... t-1, t]
        F --> G[Features: Past 30 days]
        G --> H[Target: t+90]
    end
    
    H --> I[Filter Same Store/Item]
    I --> J[Remove Invalid Rows]
    J --> K[Drop Redundant Columns]
    K --> L[Final Feature Matrix]
    
    style A fill:#fff3e0
    style L fill:#c8e6c9
```

### Transformation Formula

For each sample at time `t`:
- **Features**: `[sales(t-29), sales(t-28), ..., sales(t-1), sales(t)]`
- **Target**: `sales(t+90)`

This creates a supervised learning problem where the model learns to predict 90 days ahead based on the last 30 days.

## 🧠 Model Architectures

### MLP Architecture

**Multilayer Perceptron** - A simple feedforward neural network.

```mermaid
graph TD
    A[Input: 30 timesteps] --> B[Flatten Input]
    B --> C[Dense Layer: 100 units]
    C --> D[ReLU Activation]
    D --> E[Dense Layer: 1 unit]
    E --> F[Output: Forecast]
    
    style A fill:#e3f2fd
    style F fill:#c8e6c9
    style C fill:#fff9c4
    style E fill:#fff9c4
```

**Characteristics**:
- **Input Shape**: `(batch_size, 30)` - Flattened time series
- **Architecture**: Input → Dense(100, relu) → Dense(1)
- **Parameters**: ~3,000
- **Training Time**: Fastest
- **Limitation**: No sequence awareness

**Code Structure**:
```python
Sequential([
    Dense(100, activation='relu', input_dim=30),
    Dense(1)
])
```

### CNN Architecture

**Convolutional Neural Network** - Learns local patterns through 1D convolutions.

```mermaid
graph TD
    A[Input: 30 x 1] --> B[Conv1D: 64 filters, kernel=2]
    B --> C[ReLU Activation]
    C --> D[MaxPooling1D: pool=2]
    D --> E[Flatten]
    E --> F[Dense: 50 units]
    F --> G[ReLU Activation]
    G --> H[Dense: 1 unit]
    H --> I[Output: Forecast]
    
    style A fill:#e3f2fd
    style I fill:#c8e6c9
    style B fill:#fff9c4
    style F fill:#fff9c4
```

**Characteristics**:
- **Input Shape**: `(batch_size, 30, 1)` - 3D tensor
- **Architecture**: Input → Conv1D(64, 2) → MaxPool(2) → Flatten → Dense(50) → Dense(1)
- **Parameters**: ~4,000
- **Training Time**: Fast
- **Strength**: Detects local patterns and trends

**Convolutional Operation**:
```
Window: [s(t-2), s(t-1), s(t)] → Feature Map → Pooling → Abstraction
```

### LSTM Architecture

**Long Short-Term Memory** - Captures long-term dependencies in sequences.

```mermaid
graph TD
    A[Input: 30 x 1] --> B[LSTM: 50 units]
    B --> C[Hidden State Processing]
    C --> D[Memory Cell Updates]
    D --> E[Output Hidden State]
    E --> F[Dense: 1 unit]
    F --> G[Output: Forecast]
    
    subgraph "LSTM Cell Operations"
        C --> H[Forget Gate]
        C --> I[Input Gate]
        C --> J[Output Gate]
        H --> D
        I --> D
        J --> E
    end
    
    style A fill:#e3f2fd
    style G fill:#c8e6c9
    style B fill:#fff9c4
    style F fill:#fff9c4
```

**Characteristics**:
- **Input Shape**: `(batch_size, 30, 1)` - 3D tensor
- **Architecture**: Input → LSTM(50) → Dense(1)
- **Parameters**: ~10,000
- **Training Time**: Slower
- **Strength**: Long-term dependency learning

**LSTM Advantages**:
- Handles vanishing gradient problem
- Remembers important information over long sequences
- Forgets irrelevant information through gating mechanisms

### CNN-LSTM Architecture

**Hybrid Model** - Combines CNN feature extraction with LSTM sequence processing.

```mermaid
graph TD
    A[Input: 2 x 15 x 1] --> B[Subsequence 1: 15 x 1]
    A --> C[Subsequence 2: 15 x 1]
    
    subgraph "CNN Feature Extraction - TimeDistributed"
        B --> D1[Conv1D: 64 filters]
        C --> D2[Conv1D: 64 filters]
        D1 --> E1[MaxPooling1D]
        D2 --> E2[MaxPooling1D]
        E1 --> F1[Flatten]
        E2 --> F2[Flatten]
    end
    
    F1 --> G[Sequence of Features]
    F2 --> G
    
    subgraph "LSTM Sequence Processing"
        G --> H[LSTM: 50 units]
        H --> I[Hidden State]
    end
    
    I --> J[Dense: 1 unit]
    J --> K[Output: Forecast]
    
    style A fill:#e3f2fd
    style K fill:#c8e6c9
    style D1 fill:#fff9c4
    style D2 fill:#fff9c4
    style H fill:#ffe0b2
    style J fill:#fff9c4
```

**Characteristics**:
- **Input Shape**: `(batch_size, 2, 15, 1)` - 4D tensor (subsequences)
- **Architecture**: TimeDistributed(Conv1D → MaxPool → Flatten) → LSTM(50) → Dense(1)
- **Parameters**: ~15,000
- **Training Time**: Slowest
- **Strength**: Best for very long sequences

**Processing Flow**:
1. **Divide**: Split 30 timesteps into 2 subsequences of 15 steps each
2. **Extract**: CNN processes each subsequence independently
3. **Combine**: LSTM combines CNN features across subsequences
4. **Predict**: Dense layer produces final forecast

## 📈 Evaluation Pipeline

```mermaid
flowchart TD
    A[Trained Models] --> B{For Each Model}
    B --> C[Generate Train Predictions]
    B --> D[Generate Valid Predictions]
    
    C --> E[Calculate Train RMSE]
    D --> F[Calculate Valid RMSE]
    
    E --> G[Collect Metrics]
    F --> G
    
    B --> H[Extract Training History]
    H --> I[Plot Loss Curves]
    
    G --> J[Compare Models]
    I --> J
    
    J --> K[Best Model Selection]
    K --> L[Final Report]
    
    style A fill:#e3f2fd
    style L fill:#c8e6c9
    style J fill:#fff9c4
```

### Evaluation Metrics

**Root Mean Squared Error (RMSE)**:
```
RMSE = sqrt(mean((y_true - y_pred)²))
```

- **Lower is better**
- **Interpretable**: Same units as target variable (sales)
- **Sensitive to outliers**: Large errors are penalized more

**Mean Squared Error (MSE)**:
```
MSE = mean((y_true - y_pred)²)
```

- Used as loss function during training
- Squared errors emphasize larger mistakes

## 🔧 Component Details

### 1. Data Loading Module

```python
Responsibilities:
├── Read CSV files from disk
├── Parse date columns
├── Validate data structure
└── Return pandas DataFrames
```

**Key Functions**:
- `pd.read_csv()` with date parsing
- Data type validation
- Missing value checks

### 2. EDA Module

```python
Visualizations:
├── Overall daily sales (time series plot)
├── Store-wise sales comparison
├── Item-wise sales comparison
└── Trend and seasonality analysis
```

**Technologies**: Plotly for interactive charts

### 3. Preprocessing Module

```python
Transformations:
├── series_to_supervised() - Core transformation
├── Data filtering (same store/item)
├── Column selection
├── Train/validation split (60/40)
└── Reshaping for different model inputs
```

**Key Parameters**:
- `window`: Number of historical timesteps (default: 29)
- `lag`: Forecast horizon (default: 90)
- `test_size`: Validation split ratio (default: 0.4)

### 4. Model Training Module

```python
For Each Model:
├── Define architecture
├── Compile with optimizer and loss
├── Fit on training data
├── Validate during training
└── Store training history
```

**Hyperparameters**:
- Epochs: 40
- Batch size: 256
- Learning rate: 0.0003
- Optimizer: Adam

### 5. Evaluation Module

```python
Evaluation Steps:
├── Generate predictions
├── Calculate RMSE on train set
├── Calculate RMSE on validation set
├── Plot learning curves
└── Compare all models
```

## 🔄 Data Flow Diagram

Complete end-to-end data flow with shapes:

```mermaid
graph LR
    subgraph Input
        A[(train.csv<br/>913,000 rows)]
        B[(test.csv<br/>45,000 rows)]
    end
    
    subgraph Processing
        C[Grouped Data<br/>3,650 rows]
        D[Windowed Features<br/>30 columns]
        E[Train Set<br/>60%]
        F[Valid Set<br/>40%]
    end
    
    subgraph Models
        G[MLP<br/>3K params]
        H[CNN<br/>4K params]
        I[LSTM<br/>10K params]
        J[CNN-LSTM<br/>15K params]
    end
    
    subgraph Output
        K[Predictions<br/>& Metrics]
        L[Comparison<br/>Report]
    end
    
    A --> C
    B --> C
    C --> D
    D --> E
    D --> F
    E --> G
    E --> H
    E --> I
    E --> J
    G --> K
    H --> K
    I --> K
    J --> K
    K --> L
    
    style A fill:#e3f2fd
    style B fill:#e3f2fd
    style L fill:#c8e6c9
```

## 📦 Module Dependencies

```mermaid
graph TD
    A[Main Script] --> B[pandas]
    A --> C[numpy]
    A --> D[keras/tensorflow]
    A --> E[sklearn]
    A --> F[plotly]
    A --> G[matplotlib]
    
    D --> D1[Sequential]
    D --> D2[Dense/LSTM/Conv1D]
    D --> D3[Optimizers]
    
    E --> E1[train_test_split]
    E --> E2[mean_squared_error]
    
    F --> F1[plotly.graph_objs]
    F --> F2[offline]
    
    style A fill:#fff3e0
    style B fill:#e1f5ff
    style C fill:#e1f5ff
    style D fill:#ffe1e1
    style E fill:#e1ffe1
    style F fill:#f3e5f5
    style G fill:#f3e5f5
```

## 🎯 Design Decisions

### Why This Architecture?

1. **Modular Design**: Each component can be modified independently
2. **Progressive Complexity**: Models increase in complexity (MLP → CNN → LSTM → CNN-LSTM)
3. **Fair Comparison**: Same preprocessing ensures valid comparisons
4. **Extensibility**: Easy to add new models or preprocessing steps
5. **Reproducibility**: Fixed seeds and deterministic operations

### Trade-offs

| Aspect | Decision | Trade-off |
|--------|----------|-----------|
| Window Size | 30 days | Shorter = less context; Longer = more computation |
| Forecast Horizon | 90 days | Longer = more difficult to predict |
| Validation Split | 40% | More validation data = less training data |
| Batch Size | 256 | Larger = faster but less frequent updates |
| Model Complexity | 4 different models | More variety = longer training time |

## 🚀 Performance Characteristics

| Model | Training Speed | Memory Usage | Prediction Speed | Typical RMSE |
|-------|---------------|--------------|------------------|--------------|
| MLP | Fast (1-2 min) | Low (~50MB) | Very Fast | Baseline |
| CNN | Fast (2-3 min) | Medium (~100MB) | Fast | Better than MLP |
| LSTM | Slow (5-7 min) | High (~200MB) | Moderate | Best for sequences |
| CNN-LSTM | Very Slow (7-10 min) | Very High (~300MB) | Slow | Best overall (often) |

*Times are approximate for 40 epochs on CPU*

## 📚 Further Reading

- **Time Series Forecasting**: [Machine Learning Mastery Guide](https://machinelearningmastery.com/time-series-forecasting/)
- **LSTM Networks**: [Understanding LSTM Networks](http://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- **CNN for Time Series**: [Deep Learning for Time Series Forecasting](https://machinelearningmastery.com/cnn-models-for-human-activity-recognition-time-series-classification/)
- **Hybrid Models**: [CNN-LSTM for Sequence Prediction](https://machinelearningmastery.com/cnn-long-short-term-memory-networks/)

---

**Last Updated**: 2024
**Version**: 1.0
