"""
Model constructors for time series forecasting models used in the notebook.

Each builder returns a compiled Keras model with MSE loss and the provided
optimizer. Shapes match the original code.
"""
from __future__ import annotations

from typing import Tuple

from keras import optimizers
from keras.models import Sequential
from keras.layers import Dense, LSTM, TimeDistributed, Flatten
from keras.layers.convolutional import Conv1D, MaxPooling1D


def build_mlp(input_dim: int, optimizer) -> Sequential:
    model = Sequential()
    model.add(Dense(100, activation='relu', input_dim=input_dim))
    model.add(Dense(1))
    model.compile(loss='mse', optimizer=optimizer)
    return model


def build_cnn(input_shape: Tuple[int, int], optimizer) -> Sequential:
    # input_shape = (timesteps, features)
    model = Sequential()
    model.add(Conv1D(filters=64, kernel_size=2, activation='relu', input_shape=input_shape))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(50, activation='relu'))
    model.add(Dense(1))
    model.compile(loss='mse', optimizer=optimizer)
    return model


def build_lstm(input_shape: Tuple[int, int], optimizer) -> Sequential:
    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=input_shape))
    model.add(Dense(1))
    model.compile(loss='mse', optimizer=optimizer)
    return model


def build_cnn_lstm(sub_input_shape: Tuple[int, int, int], optimizer) -> Sequential:
    """Builds the hybrid CNN-LSTM model.

    sub_input_shape: (subsequences, timesteps, features)
    """
    model = Sequential()
    model.add(TimeDistributed(Conv1D(filters=64, kernel_size=1, activation='relu'), input_shape=(None, sub_input_shape[1], sub_input_shape[2])))
    model.add(TimeDistributed(MaxPooling1D(pool_size=2)))
    model.add(TimeDistributed(Flatten()))
    model.add(LSTM(50, activation='relu'))
    model.add(Dense(1))
    model.compile(loss='mse', optimizer=optimizer)
    return model
