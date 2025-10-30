"""Visualization Module

This module contains functions for visualizing time series data and model training results.
"""

import matplotlib.pyplot as plt
import plotly.graph_objs as go
from plotly.offline import iplot


def plot_daily_sales(daily_sales):
    """
    Plot overall daily sales using Plotly.
    
    Args:
        daily_sales (pd.DataFrame): DataFrame with 'date' and 'sales' columns
    """
    daily_sales_sc = go.Scatter(x=daily_sales['date'], y=daily_sales['sales'])
    layout = go.Layout(
        title='Daily sales',
        xaxis=dict(title='Date'),
        yaxis=dict(title='Sales')
    )
    fig = go.Figure(data=[daily_sales_sc], layout=layout)
    iplot(fig)


def plot_store_daily_sales(store_daily_sales):
    """
    Plot daily sales by store using Plotly.
    
    Args:
        store_daily_sales (pd.DataFrame): DataFrame with 'store', 'date', and 'sales' columns
    """
    store_daily_sales_sc = []
    for store in store_daily_sales['store'].unique():
        current_store_daily_sales = store_daily_sales[
            (store_daily_sales['store'] == store)
        ]
        store_daily_sales_sc.append(
            go.Scatter(
                x=current_store_daily_sales['date'],
                y=current_store_daily_sales['sales'],
                name=('Store %s' % store)
            )
        )
    
    layout = go.Layout(
        title='Store daily sales',
        xaxis=dict(title='Date'),
        yaxis=dict(title='Sales')
    )
    fig = go.Figure(data=store_daily_sales_sc, layout=layout)
    iplot(fig)


def plot_item_daily_sales(item_daily_sales):
    """
    Plot daily sales by item using Plotly.
    
    Args:
        item_daily_sales (pd.DataFrame): DataFrame with 'item', 'date', and 'sales' columns
    """
    item_daily_sales_sc = []
    for item in item_daily_sales['item'].unique():
        current_item_daily_sales = item_daily_sales[
            (item_daily_sales['item'] == item)
        ]
        item_daily_sales_sc.append(
            go.Scatter(
                x=current_item_daily_sales['date'],
                y=current_item_daily_sales['sales'],
                name=('Item %s' % item)
            )
        )
    
    layout = go.Layout(
        title='Item daily sales',
        xaxis=dict(title='Date'),
        yaxis=dict(title='Sales')
    )
    fig = go.Figure(data=item_daily_sales_sc, layout=layout)
    iplot(fig)


def compare_model_histories(mlp_history, cnn_history, lstm_history, cnn_lstm_history):
    """
    Compare training histories of all four models side by side.
    
    Creates a 2x2 subplot grid showing training and validation loss for each model.
    
    Args:
        mlp_history: MLP training history
        cnn_history: CNN training history
        lstm_history: LSTM training history
        cnn_lstm_history: CNN-LSTM training history
    """
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(22, 12))
    ax1, ax2 = axes[0]
    ax3, ax4 = axes[1]
    
    # MLP
    ax1.plot(mlp_history.history['loss'], label='Train loss')
    ax1.plot(mlp_history.history['val_loss'], label='Validation loss')
    ax1.legend(loc='best')
    ax1.set_title('MLP')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('MSE')
    
    # CNN
    ax2.plot(cnn_history.history['loss'], label='Train loss')
    ax2.plot(cnn_history.history['val_loss'], label='Validation loss')
    ax2.legend(loc='best')
    ax2.set_title('CNN')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('MSE')
    
    # LSTM
    ax3.plot(lstm_history.history['loss'], label='Train loss')
    ax3.plot(lstm_history.history['val_loss'], label='Validation loss')
    ax3.legend(loc='best')
    ax3.set_title('LSTM')
    ax3.set_xlabel('Epochs')
    ax3.set_ylabel('MSE')
    
    # CNN-LSTM
    ax4.plot(cnn_lstm_history.history['loss'], label='Train loss')
    ax4.plot(cnn_lstm_history.history['val_loss'], label='Validation loss')
    ax4.legend(loc='best')
    ax4.set_title('CNN-LSTM')
    ax4.set_xlabel('Epochs')
    ax4.set_ylabel('MSE')
    
    plt.show()
