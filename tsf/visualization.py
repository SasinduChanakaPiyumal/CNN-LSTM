"""
Visualization helpers for training histories.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


def plot_histories(histories: Dict[str, any]):
    """Plot train/validation loss histories in a 2x2 grid like the notebook.

    histories expects a mapping of title -> Keras History objects.
    """
    titles = list(histories.keys())
    n = len(titles)
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(22, 12))
    axs = [axes[0][0], axes[0][1], axes[1][0], axes[1][1]]
    for idx, title in enumerate(titles[:4]):
        ax = axs[idx]
        h = histories[title]
        ax.plot(h.history.get('loss', []), label='Train loss')
        ax.plot(h.history.get('val_loss', []), label='Validation loss')
        ax.legend(loc='best')
        ax.set_title(title)
        ax.set_xlabel('Epochs')
        ax.set_ylabel('MSE')
    plt.show()
