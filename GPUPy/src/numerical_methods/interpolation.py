"""Interpolation methods (linear and cubic spline) with optional GPU acceleration."""

import warnings
import numpy as np
from scipy.interpolate import CubicSpline, interp1d
from .interpolation_gpu import gpu_linear_interpolation, gpu_cubic_spline_interpolation


def linear_interpolation(x, y, x_new, use_gpu=False):
    """
    Perform linear interpolation using CPU (SciPy) or GPU (CuPy).

    Both CPU and GPU paths extrapolate linearly outside [x[0], x[-1]]
    so results remain consistent across backends.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    x_new_arr = np.asarray(x_new, dtype=float)

    if use_gpu:
        try:
            return gpu_linear_interpolation(x_arr, y_arr, x_new_arr)
        except Exception as exc:
            warnings.warn(
                f"GPU linear interpolation failed ({exc}). Falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )

    interp_func = interp1d(x_arr, y_arr, kind="linear", fill_value="extrapolate")
    return np.asarray(interp_func(x_new_arr), dtype=float)


def spline_interpolation(x, y, x_new, bc_type="natural", use_gpu=False):
    """
    Perform cubic spline interpolation using CPU (SciPy) or GPU (CuPy).

    Args:
        x (array-like): Known x values (strictly increasing).
        y (array-like): Known y values.
        x_new (array-like): Query x values.
        bc_type (str): Boundary condition ('natural', 'clamped', 'not-a-knot').
        use_gpu (bool): Whether to use GPU evaluation when CuPy is available.

    Returns:
        numpy.ndarray: Interpolated y values.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    x_new_arr = np.asarray(x_new, dtype=float)

    if use_gpu:
        try:
            return gpu_cubic_spline_interpolation(x_arr, y_arr, x_new_arr, bc_type=bc_type)
        except Exception as exc:
            warnings.warn(
                f"GPU cubic spline interpolation failed ({exc}). Falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )

    cs = CubicSpline(x_arr, y_arr, bc_type=bc_type)
    return np.asarray(cs(x_new_arr), dtype=float)
