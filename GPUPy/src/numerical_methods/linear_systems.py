"""Linear system solvers (direct and LU decomposition) with optional GPU backend."""

import warnings
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from .utils import choose_backend, to_cpu_array, cp, CUPY_AVAILABLE

try:
    import cupyx.scipy.linalg as cpx_linalg
except ImportError:
    cpx_linalg = None


def solve_linear_system(A, b, use_gpu=None):
    """
    Solve a linear system Ax = b.

    Args:
        A: Coefficient matrix (n x n).
        b: Right-hand side vector/matrix.
        use_gpu: Boolean flag to use GPU (CuPy) if available.

    Returns:
        numpy.ndarray: Solution vector x.
    """
    xp = choose_backend(use_gpu)
    A_arr = xp.asarray(A, dtype=xp.float64)
    b_arr = xp.asarray(b, dtype=xp.float64)
    x_arr = xp.linalg.solve(A_arr, b_arr)
    return to_cpu_array(x_arr)


def solve_linear_system_lu(A, b, use_gpu=None):
    """
    Solve a linear system Ax = b using LU decomposition.

    Args:
        A: Coefficient matrix (n x n).
        b: Right-hand side vector/matrix.
        use_gpu: Boolean flag to use GPU (cupyx.scipy.linalg) if available.

    Returns:
        numpy.ndarray: Solution vector x.
    """
    if use_gpu:
        if CUPY_AVAILABLE and cpx_linalg is not None:
            A_gpu = cp.asarray(A, dtype=cp.float64)
            b_gpu = cp.asarray(b, dtype=cp.float64)
            lu, piv = cpx_linalg.lu_factor(A_gpu)
            x_gpu = cpx_linalg.lu_solve((lu, piv), b_gpu)
            return cp.asnumpy(x_gpu)
        warnings.warn(
            "CuPy/cupyx is not available. Falling back to SciPy LU solver on CPU.",
            RuntimeWarning,
            stacklevel=2,
        )

    A_cpu = np.asarray(A, dtype=float)
    b_cpu = np.asarray(b, dtype=float)
    lu, piv = lu_factor(A_cpu)
    return lu_solve((lu, piv), b_cpu)
