import numpy as np
import pytest
from GPUPy.src.numerical_methods.interpolation import linear_interpolation, spline_interpolation
from GPUPy.src.numerical_methods.interpolation_gpu import (
    gpu_linear_interpolation,
    gpu_cubic_spline_interpolation,
)
from GPUPy.src.numerical_methods.utils import CUPY_AVAILABLE

# Sample quadratic data y = x^2
x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y = np.array([0.0, 1.0, 4.0, 9.0, 16.0])
x_new = np.array([1.5, 2.5, 3.5])

# Exact piecewise-linear values at midpoints of y = x^2
expected_linear = np.array([2.5, 6.5, 12.5])
# Exact quadratic values (reproduced exactly by not-a-knot cubic spline)
expected_quadratic = np.array([2.25, 6.25, 12.25])


def test_linear_interpolation_cpu():
    result = linear_interpolation(x, y, x_new, use_gpu=False)
    assert np.allclose(result, expected_linear, atol=1e-6)


def test_spline_interpolation_cpu():
    result = spline_interpolation(x, y, x_new, bc_type="not-a-knot", use_gpu=False)
    assert np.allclose(result, expected_quadratic, atol=1e-6)


@pytest.mark.skipif(not CUPY_AVAILABLE, reason="CuPy not available")
def test_linear_interpolation_gpu():
    result = linear_interpolation(x, y, x_new, use_gpu=True)
    assert np.allclose(result, expected_linear, atol=1e-6)


@pytest.mark.skipif(not CUPY_AVAILABLE, reason="CuPy not available")
def test_spline_interpolation_gpu():
    result_cpu = spline_interpolation(x, y, x_new, bc_type="natural", use_gpu=False)
    result_gpu = spline_interpolation(x, y, x_new, bc_type="natural", use_gpu=True)
    assert np.allclose(result_gpu, result_cpu, atol=1e-6)


@pytest.mark.skipif(not CUPY_AVAILABLE, reason="CuPy not available")
def test_gpu_direct_functions():
    lin = gpu_linear_interpolation(x, y, x_new)
    spl = gpu_cubic_spline_interpolation(x, y, x_new, bc_type="not-a-knot")
    assert np.allclose(lin, expected_linear, atol=1e-6)
    assert np.allclose(spl, expected_quadratic, atol=1e-6)
