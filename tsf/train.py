"""
Training helpers for Keras models.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


def fit(model, X, y, X_val=None, y_val=None, epochs: int = 40, verbose: int = 2, batch_size: Optional[int] = None):
    """Thin wrapper around model.fit to unify signature across scripts."""
    if X_val is not None and y_val is not None:
        history = model.fit(X, y, validation_data=(X_val, y_val), epochs=epochs, verbose=verbose, batch_size=batch_size)
    else:
        history = model.fit(X, y, epochs=epochs, verbose=verbose, batch_size=batch_size)
    return history
