import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import GPUPy
from GPUPy.src.numerical_methods.core import matrix_multiply
from GPUPy.src.numerical_methods.plot import interpolate_and_plot
from GPUPy.src.numerical_methods.utils import (
    benchmark,
    relative_error,
    absolute_error,
    compile_function_from_string,
    create_ode_func_from_string,
)


def test_package_import_and_version():
    assert hasattr(GPUPy, "__version__")
    assert callable(GPUPy.bisection)
    assert callable(GPUPy.newton_raphson)


def test_matrix_multiply():
    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]
    result = matrix_multiply(A, B, use_gpu=False)
    assert np.allclose(result, [[19, 22], [43, 50]])

    with pytest.raises(ValueError):
        matrix_multiply([[1, 2]], [[1, 2]])


def test_error_helpers():
    assert np.isclose(relative_error(2.1, 2.0), 0.05)
    assert relative_error(1.0, 0.0) == float("inf")
    assert np.isclose(absolute_error(2.5, 2.0), 0.5)


def test_benchmark_helper():
    avg = benchmark(matrix_multiply, [[1, 2], [3, 4]], [[5, 6], [7, 8]], repeats=2)
    assert isinstance(avg, float)
    assert avg >= 0.0


def test_safe_function_compilation():
    f = compile_function_from_string("x**2 + np.sin(x)")
    assert np.isclose(f(0.0), 0.0)
    assert np.isclose(f(np.pi / 2), (np.pi / 2) ** 2 + 1.0)

    ode_f = create_ode_func_from_string("-y[0] + sin(t)")
    assert np.isclose(ode_f(np.array([2.0]), 0.0), -2.0)


@pytest.mark.parametrize(
    "malicious_expr",
    [
        "__import__('os').system('echo hi')",
        "open('secret.txt').read()",
        "(lambda: 1)()",
        "x.__class__.__mro__",
    ],
)
def test_rejects_unsafe_expressions(malicious_expr):
    with pytest.raises(ValueError):
        compile_function_from_string(malicious_expr)


def test_interpolate_and_plot_headless():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.0, 1.0, 4.0, 9.0])
    x_new = np.linspace(0, 3, 10)
    y_new, fig = interpolate_and_plot(x, y, x_new, method="spline", show=False)
    assert len(y_new) == 10
    plt.close(fig)
