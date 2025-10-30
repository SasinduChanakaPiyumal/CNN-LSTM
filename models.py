"""Neural Network Models Module

This module contains functions to build different deep learning architectures
for time series forecasting including MLP, CNN, LSTM, and CNN-LSTM hybrid models.
"""

from keras import optimizers
from keras.models import Sequential
from keras.layers.convolutional import Conv1D, MaxPooling1D
from keras.layers import Dense, LSTM, TimeDistributed, Flatten


def build_mlp_model(input_dim, lr=0.0003):
    """
    Build a Multilayer Perceptron (MLP) model for time series forecasting.
    
    MLP treats input features independently without considering sequence patterns.
    Input shape: [samples, timesteps]
    
    Args:
        input_dim (int): Number of input features
        lr (float): Learning rate for Adam optimizer
        
    Returns:
        keras.Model: Compiled MLP model
    """
    adam = optimizers.Adam(lr)
    
    model = Sequential()
    model.add(Dense(100, activation='relu', input_dim=input_dim))
    model.add(Dense(1))
    model.compile(loss='mse', optimizer=adam)
    
    return model


def build_cnn_model(timesteps, features, lr=0.0003):
    """
    Build a Convolutional Neural Network (CNN) model for time series forecasting.
    
    CNN uses convolutional layers to identify patterns between timesteps.
    Input shape: [samples, timesteps, features]
    
    Args:
        timesteps (int): Number of time steps in input sequence
        features (int): Number of features per timestep
        lr (float): Learning rate for Adam optimizer
        
    Returns:
        keras.Model: Compiled CNN model
    """
    adam = optimizers.Adam(lr)
    
    model = Sequential()
    model.add(Conv1D(filters=64, kernel_size=2, activation='relu', 
                     input_shape=(timesteps, features)))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(50, activation='relu'))
    model.add(Dense(1))
    model.compile(loss='mse', optimizer=adam)
    
    return model


def build_lstm_model(timesteps, features, lr=0.0003):
    """
    Build a Long Short-Term Memory (LSTM) model for time series forecasting.
    
    LSTM is designed to learn patterns from sequential data and can capture
    long-term dependencies.
    Input shape: [samples, timesteps, features]
    
    Args:
        timesteps (int): Number of time steps in input sequence
        features (int): Number of features per timestep
        lr (float): Learning rate for Adam optimizer
        
    Returns:
        keras.Model: Compiled LSTM model
    """
    adam = optimizers.Adam(lr)
    
    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=(timesteps, features)))
    model.add(Dense(1))
    model.compile(loss='mse', optimizer=adam)
    
    return model


def build_cnn_lstm_model(subsequences_timesteps, features, lr=0.0003):
    """
    Build a hybrid CNN-LSTM model for time series forecasting.
    
    This model combines CNN and LSTM architectures. The CNN processes subsequences
    to extract features, and the LSTM interprets the sequence of these features.
    This allows the model to handle very long input sequences by breaking them
    into manageable subsequences.
    
    Input shape: [samples, subsequences, timesteps, features]
    
    Args:
        subsequences_timesteps (int): Number of timesteps per subsequence
        features (int): Number of features per timestep
        lr (float): Learning rate for Adam optimizer
        
    Returns:
        keras.Model: Compiled CNN-LSTM hybrid model
    """
    adam = optimizers.Adam(lr)
    
    model = Sequential()
    model.add(TimeDistributed(
        Conv1D(filters=64, kernel_size=1, activation='relu'),
        input_shape=(None, subsequences_timesteps, features)
    ))
    model.add(TimeDistributed(MaxPooling1D(pool_size=2)))
    model.add(TimeDistributed(Flatten()))
    model.add(LSTM(50, activation='relu'))
    model.add(Dense(1))
    model.compile(loss='mse', optimizer=adam)
    
    return model


def train_model(model, X_train, Y_train, X_valid, Y_valid, epochs=40, batch_size=256, verbose=2):
    """
    Train a Keras model with given data.
    
    Args:
        model (keras.Model): Compiled Keras model
        X_train: Training features
        Y_train: Training labels
        X_valid: Validation features
        Y_valid: Validation labels
        epochs (int): Number of training epochs
        batch_size (int): Batch size for training
        verbose (int): Verbosity mode (0=silent, 1=progress bar, 2=one line per epoch)
        
    Returns:
        keras.callbacks.History: Training history object
    """
    history = model.fit(
        X_train, Y_train,
        validation_data=(X_valid, Y_valid),
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose
    )
    
    return history
