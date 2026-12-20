"""Numerical integration methods with optional GPU acceleration."""

import warnings
import numpy as np
from scipy.integrate import trapezoid, quad
from .utils import choose_backend, cp, CUPY_AVAILABLE


def trapezoidal_integral(x, y, use_gpu=None):
    """
    Compute the definite integral using the composite trapezoidal rule.

    Parameters:
        x (array-like): Monotonically increasing x values.
        y (array-like): Corresponding y values.
        use_gpu (bool or None): Whether to use GPU calculation if available.

    Returns:
        float: Approximate integral value.
    """
    xp = choose_backend(use_gpu)

    if xp.__name__ == "cupy":
        x_arr = xp.asarray(x, dtype=xp.float64)
        y_arr = xp.asarray(y, dtype=xp.float64)
        dx = x_arr[1:] - x_arr[:-1]
        y_sum = y_arr[:-1] + y_arr[1:]
        integral = xp.sum(dx * y_sum) / 2.0
        return float(integral.get())

    x_np = np.asarray(x, dtype=float)
    y_np = np.asarray(y, dtype=float)
    return float(trapezoid(y_np, x_np))


def analytical_integral(func, a, b, use_gpu=False, num_points=1000):
    """
    Compute the definite integral of a callable function over [a, b].

    On CPU, uses SciPy's adaptive quadrature (`scipy.integrate.quad`).
    On GPU (when CuPy is available), evaluates `func` on a dense GPU grid and
    integrates via the GPU trapezoidal rule without redundant CPU-GPU transfers.

    Returns:
        tuple[float, float]: (integral_value, error_estimate)
    """
    if use_gpu:
        if not CUPY_AVAILABLE:
            warnings.warn(
                "CuPy not available. Falling back to CPU for integration.",
                RuntimeWarning,
                stacklevel=2,
            )
            return quad(func, a, b)

        try:
            x_gpu = cp.linspace(a, b, num_points, dtype=cp.float64)
            y_gpu = func(x_gpu)
            integral_val = trapezoidal_integral(x_gpu, y_gpu, use_gpu=True)
            error_estimate = abs(integral_val) * ((b - a) / num_points) ** 2 / 12.0
            return integral_val, float(error_estimate)
        except Exception as exc:
            warnings.warn(
                f"Error during CuPy integration ({exc}). Falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            return quad(func, a, b)

    return quad(func, a, b)
