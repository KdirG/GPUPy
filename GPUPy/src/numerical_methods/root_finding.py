"""Root-finding algorithms (Bisection and Newton-Raphson) with optional GPU backend."""

import warnings
from .utils import choose_backend, has_converged, to_cpu_array


def bisection(func, a, b, tolerance=1e-6, max_iterations=100, use_gpu=None):
    """
    Find a root of a continuous function using the bisection method.

    Args:
        func: Callable f(x).
        a: Lower bound of the initial interval.
        b: Upper bound of the initial interval.
        tolerance: Convergence tolerance.
        max_iterations: Maximum number of iterations.
        use_gpu: Whether to use GPU backend (CuPy) if available.

    Returns:
        float: Approximate root.
    """
    xp = choose_backend(use_gpu)

    a_val = xp.array(a, dtype=xp.float64)
    b_val = xp.array(b, dtype=xp.float64)

    fa = func(a_val)
    fb = func(b_val)
    if float(to_cpu_array(fa * fb)) >= 0:
        raise ValueError("Function values at interval endpoints must have opposite signs.")

    iteration_count = 0
    while float(to_cpu_array((b_val - a_val) / 2.0)) > tolerance and iteration_count < max_iterations:
        c = (a_val + b_val) / 2.0
        fc = func(c)

        if float(to_cpu_array(xp.abs(fc))) < tolerance:
            return float(to_cpu_array(c))
        if float(to_cpu_array(fa * fc)) < 0:
            b_val = c
            fb = fc
        else:
            a_val = c
            fa = fc

        iteration_count += 1

    if iteration_count == max_iterations:
        warnings.warn(
            f"Bisection method reached maximum iterations ({max_iterations}). "
            "Convergence may not be achieved within tolerance.",
            RuntimeWarning,
            stacklevel=2,
        )

    result = (a_val + b_val) / 2.0
    return float(to_cpu_array(result))


def newton_raphson(f, df, x0, tol=1e-6, max_iter=100, use_gpu=None):
    """
    Find a root of a function using the Newton-Raphson method.

    Args:
        f: Function f(x).
        df: Derivative f'(x).
        x0: Initial guess.
        tol: Convergence tolerance.
        max_iter: Maximum number of iterations.
        use_gpu: Whether to use GPU backend (CuPy) if available.

    Returns:
        float: Approximate root.
    """
    xp = choose_backend(use_gpu)
    x = xp.array(x0, dtype=xp.float64)

    for _ in range(max_iter):
        fx = f(x)
        dfx = df(x)

        if float(to_cpu_array(xp.abs(dfx))) < 1e-12:
            raise ValueError("Derivative too close to zero; division by zero risk.")

        x_new = x - fx / dfx

        if has_converged(x, x_new, tol):
            return float(to_cpu_array(x_new))

        x = x_new

    raise ValueError(f"Newton-Raphson did not converge after {max_iter} iterations.")
