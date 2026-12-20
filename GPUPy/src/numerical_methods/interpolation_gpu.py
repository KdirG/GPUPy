"""GPU-accelerated interpolation implementations backed by CuPy."""

import numpy as np
from scipy.interpolate import CubicSpline
from .utils import cp, CUPY_AVAILABLE


def gpu_linear_interpolation(x, y, x_new):
    """
    Vectorized linear interpolation on GPU using CuPy.

    Points outside [x[0], x[-1]] are linearly extrapolated using the boundary
    interval to match SciPy's `interp1d(..., fill_value='extrapolate')`.
    """
    if not CUPY_AVAILABLE:
        raise ImportError("CuPy is not installed; GPU linear interpolation is unavailable.")

    x_gpu = cp.asarray(x, dtype=cp.float64)
    y_gpu = cp.asarray(y, dtype=cp.float64)
    x_new_gpu = cp.asarray(x_new, dtype=cp.float64)

    indices = cp.searchsorted(x_gpu, x_new_gpu, side="right") - 1
    indices = cp.clip(indices, 0, len(x_gpu) - 2)

    i0 = indices
    i1 = indices + 1

    x0 = x_gpu[i0]
    x1 = x_gpu[i1]
    y0 = y_gpu[i0]
    y1 = y_gpu[i1]

    y_new_gpu = y0 + (x_new_gpu - x0) * (y1 - y0) / (x1 - x0)
    return cp.asnumpy(y_new_gpu)


def gpu_cubic_spline_interpolation(x, y, x_new, bc_type="natural"):
    """
    Cubic spline interpolation with SciPy coefficient construction and
    vectorized Horner evaluation on GPU via CuPy.
    """
    if not CUPY_AVAILABLE:
        raise ImportError("CuPy is not installed; GPU cubic spline interpolation is unavailable.")

    x_cpu = np.asarray(x, dtype=float)
    y_cpu = np.asarray(y, dtype=float)
    cs = CubicSpline(x_cpu, y_cpu, bc_type=bc_type)

    c3_gpu = cp.asarray(cs.c[0], dtype=cp.float64)
    c2_gpu = cp.asarray(cs.c[1], dtype=cp.float64)
    c1_gpu = cp.asarray(cs.c[2], dtype=cp.float64)
    c0_gpu = cp.asarray(cs.c[3], dtype=cp.float64)
    knots_gpu = cp.asarray(cs.x, dtype=cp.float64)
    x_new_gpu = cp.asarray(x_new, dtype=cp.float64)

    indices = cp.searchsorted(knots_gpu, x_new_gpu, side="right") - 1
    indices = cp.clip(indices, 0, len(knots_gpu) - 2)

    dx_gpu = x_new_gpu - knots_gpu[indices]
    y_new_gpu = c0_gpu[indices] + dx_gpu * (
        c1_gpu[indices] + dx_gpu * (c2_gpu[indices] + dx_gpu * c3_gpu[indices])
    )
    return cp.asnumpy(y_new_gpu)
