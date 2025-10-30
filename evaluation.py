"""Model Evaluation Module

This module contains functions for evaluating and comparing model performance.
"""

import numpy as np
from sklearn.metrics import mean_squared_error


def evaluate_model(model, X_train, Y_train, X_valid, Y_valid, model_name="Model"):
    """
    Evaluate a trained model on training and validation sets.
    
    Computes predictions and calculates RMSE (Root Mean Squared Error) for both sets.
    
    Args:
        model: Trained Keras model
        X_train: Training features
        Y_train: Training labels
        X_valid: Validation features
        Y_valid: Validation labels
        model_name (str): Name of the model for display purposes
        
    Returns:
        tuple: (train_pred, valid_pred, train_rmse, valid_rmse)
    """
    # Make predictions
    train_pred = model.predict(X_train)
    valid_pred = model.predict(X_valid)
    
    # Calculate RMSE
    train_rmse = np.sqrt(mean_squared_error(Y_train, train_pred))
    valid_rmse = np.sqrt(mean_squared_error(Y_valid, valid_pred))
    
    # Print results
    print(f'\n{model_name} Evaluation:')
    print(f'Train RMSE: {train_rmse:.4f}')
    print(f'Validation RMSE: {valid_rmse:.4f}')
    
    return train_pred, valid_pred, train_rmse, valid_rmse


def compare_all_models(models_dict, data_dict):
    """
    Compare performance of all models and print summary.
    
    Args:
        models_dict (dict): Dictionary of model names to trained models
        data_dict (dict): Dictionary containing training and validation data
                         Expected keys: 'X_train', 'Y_train', 'X_valid', 'Y_valid'
                         For each model type (mlp, cnn, lstm, cnn_lstm)
    
    Returns:
        dict: Dictionary of model names to their evaluation metrics
    """
    results = {}
    
    print("\n" + "="*60)
    print("MODEL COMPARISON SUMMARY")
    print("="*60)
    
    for model_name, model in models_dict.items():
        # Get appropriate data for this model
        X_train = data_dict[f'X_train_{model_name}']
        X_valid = data_dict[f'X_valid_{model_name}']
        Y_train = data_dict['Y_train']
        Y_valid = data_dict['Y_valid']
        
        # Evaluate
        _, _, train_rmse, valid_rmse = evaluate_model(
            model, X_train, Y_train, X_valid, Y_valid, 
            model_name=model_name.upper()
        )
        
        results[model_name] = {
            'train_rmse': train_rmse,
            'valid_rmse': valid_rmse
        }
    
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"{'Model':<15} {'Train RMSE':<15} {'Valid RMSE':<15}")
    print("-"*60)
    
    for model_name, metrics in results.items():
        print(f"{model_name.upper():<15} {metrics['train_rmse']:<15.4f} {metrics['valid_rmse']:<15.4f}")
    
    print("="*60)
    
    return results
