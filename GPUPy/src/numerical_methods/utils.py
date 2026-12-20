"""Utility functions, backend management, and safe expression helpers for GPUPy."""

import ast
import time
import warnings
import numpy as np

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False


def is_gpu_available():
    """Return True if CuPy is installed and a CUDA device is accessible."""
    if not CUPY_AVAILABLE:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def choose_backend(use_gpu=None):
    """
    Choose the array backend for computation (NumPy for CPU or CuPy for GPU).

    Args:
        use_gpu (bool or None): True to use CuPy if available, False/None for NumPy.

    Returns:
        module: NumPy or CuPy module.
    """
    if use_gpu:
        if CUPY_AVAILABLE:
            return cp
        warnings.warn(
            "CuPy is not available. Falling back to NumPy (CPU).",
            RuntimeWarning,
            stacklevel=2,
        )
    return np


def timeit(func):
    """Decorator to measure and print execution time of a function."""
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"{func.__name__} took {end - start:.6f}s")
        return result
    return wrapper


def relative_error(approx, exact):
    """Calculate relative error |approx - exact| / |exact|."""
    try:
        if exact == 0:
            return float("inf")
        return abs((approx - exact) / exact)
    except ZeroDivisionError:
        return float("inf")


def absolute_error(approx, exact):
    """Calculate absolute error |approx - exact|."""
    return abs(approx - exact)


def has_converged(old_val, new_val, tol=1e-6):
    """Check whether |new_val - old_val| < tol on either CPU or GPU."""
    if CUPY_AVAILABLE and (isinstance(old_val, cp.ndarray) or isinstance(new_val, cp.ndarray)):
        return float(cp.max(cp.abs(new_val - old_val))) < tol
    return float(np.max(np.abs(np.asarray(new_val) - np.asarray(old_val)))) < tol


def benchmark(method_func, *args, repeats=5, **kwargs):
    """
    Benchmark a numerical method over multiple repetitions.

    Args:
        method_func (callable): Function to benchmark.
        *args: Positional arguments forwarded to method_func.
        repeats (int): Number of timed repetitions.
        **kwargs: Keyword arguments forwarded to method_func.

    Returns:
        float: Average execution time in seconds.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")

    # Warm-up / validation call (not timed)
    method_func(*args, **kwargs)
    if CUPY_AVAILABLE and kwargs.get("use_gpu"):
        cp.cuda.Stream.null.synchronize()

    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        method_func(*args, **kwargs)
        if CUPY_AVAILABLE and kwargs.get("use_gpu"):
            cp.cuda.Stream.null.synchronize()
        durations.append(time.perf_counter() - start)

    return sum(durations) / repeats


def custom_benchmark(method, func, a, b, repeats=5, **kwargs):
    """Benchmark a bracketing root-finding method after verifying sign change."""
    fa = func(a)
    fb = func(b)
    if fa * fb >= 0:
        raise ValueError("Function values at interval endpoints must have opposite signs.")
    return benchmark(method, func, a, b, repeats=repeats, **kwargs)


def to_gpu_array(arr):
    """Convert an array to a CuPy GPU array if CuPy is available, otherwise return as NumPy array."""
    if CUPY_AVAILABLE:
        return cp.asarray(arr)
    return np.asarray(arr)


def to_cpu_array(arr):
    """Convert a CuPy array to a NumPy array; pass through CPU arrays unchanged."""
    if CUPY_AVAILABLE and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return arr


# --- Safe mathematical expression parsing (AST-validated) ---

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Subscript,
    ast.Slice,
    ast.Index,
    ast.List,
    ast.Tuple,
    ast.Attribute,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
)

_ALLOWED_MATH_FUNCS = {
    "sin", "cos", "tan", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "exp", "log", "log10", "log2",
    "sqrt", "abs", "power", "sum", "mean", "min", "max",
    "pi", "e", "array", "asarray", "zeros", "ones",
}


def _validate_math_ast(expr, allowed_vars):
    """Validate that an expression AST contains only safe mathematical operations."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Expression must be a non-empty string.")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid syntax in expression '{expr}': {exc}") from exc

    allowed_names = set(allowed_vars) | _ALLOWED_MATH_FUNCS | {"np", "cp", "xp", "math"}

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed syntax element in expression: {type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id not in allowed_names:
                raise ValueError(f"Disallowed identifier in expression: '{node.id}'")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in _ALLOWED_MATH_FUNCS:
                raise ValueError(f"Disallowed attribute access in expression: '.{node.attr}'")

    return compile(tree, "<math_expr>", "eval")


def _build_math_namespace(xp):
    """Build a restricted evaluation namespace backed by NumPy or CuPy."""
    ns = {
        "__builtins__": {},
        "np": xp,
        "xp": xp,
        "math": xp,
        "sin": xp.sin,
        "cos": xp.cos,
        "tan": xp.tan,
        "arcsin": xp.arcsin,
        "arccos": xp.arccos,
        "arctan": xp.arctan,
        "sinh": xp.sinh,
        "cosh": xp.cosh,
        "tanh": xp.tanh,
        "exp": xp.exp,
        "log": xp.log,
        "log10": xp.log10,
        "log2": xp.log2,
        "sqrt": xp.sqrt,
        "abs": xp.abs,
        "power": xp.power,
        "sum": xp.sum,
        "mean": xp.mean,
        "min": xp.min,
        "max": xp.max,
        "pi": float(np.pi),
        "e": float(np.e),
        "array": xp.array,
        "asarray": xp.asarray,
        "zeros": xp.zeros,
        "ones": xp.ones,
    }
    if CUPY_AVAILABLE:
        ns["cp"] = cp
    return ns


def compile_function_from_string(func_str, var="x"):
    """
    Safely compile a mathematical expression string into a callable f(x).

    Automatically selects NumPy or CuPy math functions based on the input type.
    """
    code = _validate_math_ast(func_str, allowed_vars={var})

    def _compiled(x):
        xp = cp if (CUPY_AVAILABLE and isinstance(x, cp.ndarray)) else np
        ns = _build_math_namespace(xp)
        ns[var] = x
        return eval(code, ns)

    return _compiled


def create_ode_func_from_string(func_str, use_gpu_for_func_creation=False):
    """
    Safely compile an ODE expression string f(y, t) into a callable.

    Args:
        func_str (str): Expression in terms of `y` and `t` (e.g. "-y[0] + sin(t)").
        use_gpu_for_func_creation (bool): Use CuPy backend when available.

    Returns:
        callable: Function with signature (y, t) -> array/scalar.
    """
    code = _validate_math_ast(func_str, allowed_vars={"y", "t"})
    default_xp = cp if (CUPY_AVAILABLE and use_gpu_for_func_creation) else np

    def wrapped_ode_function(y_val, t_val, *args):
        if CUPY_AVAILABLE and isinstance(y_val, cp.ndarray):
            xp = cp
        else:
            xp = default_xp
        ns = _build_math_namespace(xp)
        ns["y"] = y_val
        ns["t"] = t_val
        return eval(code, ns)

    return wrapped_ode_function
