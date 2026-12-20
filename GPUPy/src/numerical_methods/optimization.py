"""Optimization wrappers around SciPy with optional GPU objective evaluation."""

import warnings
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from .utils import cp, CUPY_AVAILABLE


def minimize_scalar_wrapper(func, use_gpu=None, method="brent", bounds=None, options=None):
    """
    Minimize a scalar function with optional GPU-backed objective evaluation.

    Args:
        func: Callable to minimize.
        use_gpu: Whether to evaluate the objective on GPU via CuPy if available.
        method: SciPy scalar optimization method ('brent', 'bounded', 'golden', ...).
        bounds: Optional bounds for bounded methods.
        options: Optional dict of solver options.

    Returns:
        scipy.optimize.OptimizeResult
    """
    if use_gpu:
        if CUPY_AVAILABLE:
            def gpu_func(x):
                x_gpu = cp.asarray(x, dtype=cp.float64)
                result_gpu = func(x_gpu)
                return float(cp.asnumpy(result_gpu))

            return minimize_scalar(gpu_func, method=method, bounds=bounds, options=options)

        warnings.warn(
            "CuPy is not available. Falling back to CPU for scalar optimization.",
            RuntimeWarning,
            stacklevel=2,
        )

    return minimize_scalar(func, method=method, bounds=bounds, options=options)


def minimize_wrapper(
    func,
    x0,
    use_gpu=None,
    method="BFGS",
    jac=None,
    bounds=None,
    constraints=None,
    options=None,
):
    """
    Minimize a multivariate function with optional GPU-backed objective/gradient evaluation.

    Args:
        func: Objective function f(x).
        x0: Initial guess.
        use_gpu: Whether to evaluate objective/gradient on GPU via CuPy if available.
        method: SciPy optimization method ('BFGS', 'L-BFGS-B', 'SLSQP', ...).
        jac: Optional Jacobian/gradient callable.
        bounds: Optional variable bounds.
        constraints: Optional constraints.
        options: Optional dict of solver options.

    Returns:
        scipy.optimize.OptimizeResult
    """
    x0_arr = np.asarray(x0, dtype=np.float64)

    if use_gpu:
        if CUPY_AVAILABLE:
            def gpu_func(x):
                x_gpu = cp.asarray(x, dtype=cp.float64)
                return float(cp.asnumpy(func(x_gpu)))

            gpu_jac = None
            if jac is not None:
                def gpu_jac(x):
                    x_gpu = cp.asarray(x, dtype=cp.float64)
                    return cp.asnumpy(jac(x_gpu))

            return minimize(
                gpu_func,
                x0_arr,
                method=method,
                jac=gpu_jac,
                bounds=bounds,
                constraints=constraints,
                options=options,
            )

        warnings.warn(
            "CuPy is not available. Falling back to CPU for multivariate optimization.",
            RuntimeWarning,
            stacklevel=2,
        )

    return minimize(
        func,
        x0_arr,
        method=method,
        jac=jac,
        bounds=bounds,
        constraints=constraints,
        options=options,
    )
