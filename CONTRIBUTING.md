# Contributing to Deep Learning for Time Series Forecasting

Thank you for your interest in contributing to this project! We welcome contributions from the community and are grateful for your support.

## 📋 Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How Can I Contribute?](#how-can-i-contribute)
  - [Reporting Bugs](#reporting-bugs)
  - [Suggesting Enhancements](#suggesting-enhancements)
  - [Adding New Models](#adding-new-models)
  - [Improving Documentation](#improving-documentation)
- [Development Process](#development-process)
  - [Setting Up Development Environment](#setting-up-development-environment)
  - [Making Changes](#making-changes)
  - [Testing](#testing)
- [Style Guidelines](#style-guidelines)
  - [Python Code Style](#python-code-style)
  - [Commit Messages](#commit-messages)
  - [Documentation Style](#documentation-style)
- [Pull Request Process](#pull-request-process)
- [Community](#community)

## 🤝 Code of Conduct

This project adheres to a Code of Conduct that all contributors are expected to follow:

- **Be respectful**: Treat everyone with respect and consideration
- **Be collaborative**: Work together and help each other
- **Be inclusive**: Welcome newcomers and different perspectives
- **Be professional**: Focus on constructive feedback and improvements

## 🎯 How Can I Contribute?

### Reporting Bugs

Before submitting a bug report:
1. **Check existing issues** to avoid duplicates
2. **Test with the latest version** to ensure the bug still exists
3. **Gather information** about your environment

When submitting a bug report, include:

```markdown
**Description**: Clear description of the bug

**To Reproduce**:
1. Steps to reproduce the behavior
2. Include code snippets if applicable
3. Mention specific parameters used

**Expected Behavior**: What you expected to happen

**Actual Behavior**: What actually happened

**Environment**:
- OS: [e.g., Ubuntu 20.04, Windows 10, macOS 12]
- Python version: [e.g., 3.8.10]
- TensorFlow/Keras version: [e.g., 2.8.0]
- Other relevant dependencies

**Additional Context**:
- Error messages or stack traces
- Screenshots if applicable
- Sample data (if possible and not confidential)
```

### Suggesting Enhancements

We welcome enhancement suggestions! Please include:

1. **Clear use case**: Describe the problem or limitation
2. **Proposed solution**: How would you solve it?
3. **Alternatives considered**: What other approaches did you think about?
4. **Impact**: Who would benefit from this enhancement?

**Example enhancement request**:
```markdown
**Feature Request**: Add support for multivariate time series

**Use Case**: Current implementation only handles univariate series. 
Many real-world scenarios involve multiple related time series that 
should be forecasted together.

**Proposed Implementation**:
- Modify data preprocessing to handle multiple features
- Update model architectures to accept multi-dimensional inputs
- Add example with multivariate dataset

**Benefits**: Enables forecasting of more complex real-world scenarios
```

### Adding New Models

We encourage adding new model architectures! Follow these guidelines:

1. **Create a dedicated section** in the main script
2. **Follow naming conventions**: `model_<architecture_name>`
3. **Include documentation**: Add docstrings and comments
4. **Maintain consistency**: Use the same data preprocessing and evaluation metrics
5. **Add to comparison**: Include in the final model comparison section

**Template for new models**:

```python
"""### <Model Name> for Time Series Forecasting

<Brief description of the model architecture>

* <Key characteristic 1>
* <Key characteristic 2>
* Input shape **[samples, ...]**.
"""

# Data preprocessing (if needed)
# ...

# Model definition
model_<name> = Sequential()
model_<name>.add(...)  # Add layers
model_<name>.compile(loss='mse', optimizer=adam)
model_<name>.summary()

# Training
<name>_history = model_<name>.fit(
    X_train_processed, Y_train, 
    validation_data=(X_valid_processed, Y_valid), 
    epochs=epochs, 
    verbose=2
)

# Evaluation
<name>_train_pred = model_<name>.predict(X_train_processed)
<name>_valid_pred = model_<name>.predict(X_valid_processed)
print('Train rmse:', np.sqrt(mean_squared_error(Y_train, <name>_train_pred)))
print('Validation rmse:', np.sqrt(mean_squared_error(Y_valid, <name>_valid_pred)))
```

### Improving Documentation

Documentation improvements are always welcome:

- **Fix typos or unclear explanations**
- **Add examples or use cases**
- **Improve code comments**
- **Create tutorials or guides**
- **Translate documentation** (if applicable)
- **Update architecture diagrams**

## 🔧 Development Process

### Setting Up Development Environment

1. **Fork the repository** on GitHub

2. **Clone your fork**:
```bash
git clone https://github.com/YOUR-USERNAME/deep-learning-time-series-forecasting.git
cd deep-learning-time-series-forecasting
```

3. **Create a development branch**:
```bash
git checkout -b feature/your-feature-name
# or
git checkout -b bugfix/issue-number-description
```

4. **Set up virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

5. **Install development dependencies** (if applicable):
```bash
pip install pytest black flake8 pylint jupyter
```

### Making Changes

1. **Keep changes focused**: One feature or fix per pull request
2. **Write clear code**: Use meaningful variable names and add comments
3. **Test your changes**: Ensure code runs without errors
4. **Update documentation**: Reflect your changes in README.md or other docs
5. **Add examples**: If adding new features, provide usage examples

### Testing

Before submitting your changes:

1. **Run the script end-to-end**:
```bash
python deep_learning_for_time_series_forecasting.py
```

2. **Test with different parameters**:
   - Different window sizes
   - Different epochs
   - Different data subsets

3. **Verify notebook compatibility**:
```bash
jupyter notebook Deep_Learning_for_Time_Series_Forecasting.ipynb
# Run all cells
```

4. **Check for common issues**:
   - Import errors
   - Shape mismatches
   - Division by zero
   - Memory issues with large datasets

5. **Validate results**:
   - Models should converge
   - Metrics should be reasonable
   - Plots should display correctly

## 📝 Style Guidelines

### Python Code Style

Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) guidelines:

- **Indentation**: 4 spaces (no tabs)
- **Line length**: Maximum 100 characters (120 acceptable for complex lines)
- **Naming conventions**:
  - `snake_case` for functions and variables
  - `PascalCase` for classes
  - `UPPER_CASE` for constants

**Code formatting example**:
```python
# Good
def transform_time_series(data, window_size=10, forecast_horizon=1):
    """Transform time series into supervised learning format.
    
    Args:
        data: Input time series data
        window_size: Number of past timesteps to use
        forecast_horizon: Steps ahead to predict
    
    Returns:
        Transformed dataframe with features and targets
    """
    # Implementation here
    pass

# Avoid
def TransformTS(d,w=10,f=1):
    pass
```

**Use type hints** when possible:
```python
from typing import Tuple
import pandas as pd

def split_data(df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataframe into train and test sets."""
    # Implementation
    pass
```

### Commit Messages

Write clear, descriptive commit messages:

**Format**:
```
<type>: <subject>

<body (optional)>

<footer (optional)>
```

**Types**:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style/formatting changes
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

**Examples**:
```
feat: Add Transformer model for time series forecasting

Implement Transformer architecture with positional encoding
and multi-head attention for sequence-to-sequence prediction.

Closes #45
```

```
fix: Correct LSTM validation prediction in line 327

Changed model_cnn.predict to model_lstm.predict for
accurate LSTM validation evaluation.

Fixes #23
```

```
docs: Update README with GPU installation instructions

Add section on installing CUDA and cuDNN for GPU acceleration.
Include troubleshooting tips for common GPU setup issues.
```

### Documentation Style

- **Use clear, concise language**
- **Include code examples** where appropriate
- **Add section headers** for easy navigation
- **Use formatting**: Bold for emphasis, code blocks for code, lists for steps
- **Keep diagrams updated**: Modify ARCHITECTURE.md if changing system design

## 🔄 Pull Request Process

1. **Update documentation** to reflect any changes
2. **Ensure code quality**:
   - No syntax errors
   - Follows style guidelines
   - Includes comments where needed

3. **Create pull request** with clear description:
```markdown
**Description**
Brief summary of changes

**Type of Change**
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Code refactoring

**Testing**
- [ ] Tested with full pipeline
- [ ] Tested with notebook
- [ ] Verified outputs are correct

**Related Issues**
Closes #<issue_number>

**Screenshots** (if applicable)
Add screenshots of plots or results
```

4. **Respond to feedback**: Address reviewer comments promptly
5. **Squash commits** if requested before merging
6. **Celebrate**: Your contribution is merged! 🎉

## 👥 Community

### Getting Help

- **Questions**: Open a GitHub Discussion
- **Issues**: Use the issue tracker for bugs
- **Ideas**: Start a discussion for brainstorming

### Recognition

Contributors will be acknowledged in:
- README.md contributors section
- Release notes for significant contributions
- Project documentation

### Stay Updated

- Watch the repository for updates
- Star the project if you find it useful
- Share with others who might benefit

---

Thank you for contributing to Deep Learning for Time Series Forecasting! Your efforts help make this project better for everyone. 🚀

**Questions?** Feel free to reach out by opening an issue or discussion.
