"""Numerical differentiation methods with optional GPU acceleration."""

import numpy as np
from .gpu_support import gradient_gpu


def compute_derivative(data, dx=1.0, method="auto", use_gpu=False):
    """
    Compute the numerical derivative of input data.

    Parameters:
        data: array-like (at least 2 elements)
        dx: step size (default: 1.0)
        method: 'auto', 'forward', 'backward', or 'central'
        use_gpu: True to use GPU-accelerated gradient when available

    Returns:
        numpy.ndarray: Approximate derivative
    """
    arr = np.asarray(data, dtype=float)
    if arr.size < 2:
        raise ValueError("Input data must contain at least 2 elements.")

    if use_gpu:
        return gradient_gpu(arr, dx)

    if method == "auto":
        return np.gradient(arr, dx)
    if method == "forward":
        return forward_diff(arr, dx)
    if method == "backward":
        return backward_diff(arr, dx)
    if method == "central":
        return central_diff(arr, dx)

    raise ValueError("Invalid method. Choose 'auto', 'forward', 'backward', or 'central'.")


def forward_diff(data, dx=1.0):
    """Forward difference approximation for 1D array data."""
    arr = np.asarray(data, dtype=float)
    result = np.zeros_like(arr, dtype=float)
    result[:-1] = (arr[1:] - arr[:-1]) / dx
    result[-1] = result[-2]
    return result


def backward_diff(data, dx=1.0):
    """Backward difference approximation for 1D array data."""
    arr = np.asarray(data, dtype=float)
    result = np.zeros_like(arr, dtype=float)
    result[1:] = (arr[1:] - arr[:-1]) / dx
    result[0] = result[1]
    return result


def central_diff(data, dx=1.0):
    """Central difference approximation for 1D array data."""
    arr = np.asarray(data, dtype=float)
    result = np.zeros_like(arr, dtype=float)
    result[1:-1] = (arr[2:] - arr[:-2]) / (2.0 * dx)
    result[0] = (arr[1] - arr[0]) / dx
    result[-1] = (arr[-1] - arr[-2]) / dx
    return result
