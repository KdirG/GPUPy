import pytest
import numpy as np
from GPUPy.src.numerical_methods.ode_solver import odeint_wrapper
from GPUPy.src.numerical_methods.utils import CUPY_AVAILABLE


def simple_ode(y, t):
    return -y


def test_odeint_wrapper_simple_ode():
    y0 = [1.0]
    t = np.linspace(0, 5, 100)
    result = odeint_wrapper(simple_ode, y0, t, use_gpu=False)
    assert result.shape == (len(t), len(y0))
    assert result[-1] < result[0]


def test_odeint_wrapper_accuracy():
    y0 = [1.0]
    t = np.linspace(0, 5, 100)
    analytical_solution = np.exp(-t)
    result = odeint_wrapper(simple_ode, y0, t, use_gpu=False)
    assert np.allclose(result[:, 0], analytical_solution, atol=1e-4)


def test_odeint_wrapper_response():
    y0 = [2.0]
    t = np.linspace(0, 5, 100)
    expected_response = np.exp(-t) * 2.0
    result = odeint_wrapper(simple_ode, y0, t, use_gpu=False)
    assert np.allclose(result[:, 0], expected_response, atol=1e-4)


@pytest.mark.parametrize("use_gpu", [False, True])
def test_odeint_wrapper_backend_fallback_or_gpu(use_gpu):
    y0 = [1.0]
    t = np.linspace(0, 5, 100)
    result = odeint_wrapper(simple_ode, y0, t, use_gpu=use_gpu, method="RK4")
    assert result.shape == (len(t), len(y0))
    assert np.allclose(result[:, 0], np.exp(-t), atol=1e-3)


@pytest.mark.skipif(not CUPY_AVAILABLE, reason="CuPy not available")
def test_odeint_wrapper_gpu_bdf():
    y0 = [1.0]
    t = np.linspace(0, 2, 200)
    result, info = odeint_wrapper(simple_ode, y0, t, use_gpu=True, method="BDF", full_output=True)
    assert result.shape == (len(t), 1)
    assert info["success"] is True
    assert np.allclose(result[:, 0], np.exp(-t), atol=5e-2)
