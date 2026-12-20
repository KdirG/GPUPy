"""GPU-accelerated helper functions with automatic CPU fallback."""

import warnings
import numpy as np
from .utils import cp, CUPY_AVAILABLE


def gradient_gpu(data, dx=1.0):
    """GPU-accelerated gradient computation with automatic CPU fallback."""
    if not CUPY_AVAILABLE:
        warnings.warn(
            "CuPy is not available. Falling back to NumPy gradient on CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.gradient(np.asarray(data, dtype=float), dx)

    data_gpu = cp.asarray(data, dtype=cp.float64)
    result_gpu = cp.gradient(data_gpu, dx)
    return cp.asnumpy(result_gpu)
