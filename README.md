# GPUPy

[![CI](https://github.com/KdirG/GPUPy/actions/workflows/ci.yml/badge.svg)](https://github.com/KdirG/GPUPy/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**GPUPy** is a Python library for numerical methods offering seamless CPU (**NumPy / SciPy**) and optional GPU (**CuPy / cuSOLVER**) execution with automatic fallback to CPU when CuPy or a CUDA GPU is unavailable.

---

## Features

- **Automatic CPU/GPU Backend Switching:** Uses CuPy when `use_gpu=True` and CuPy is installed, and falls back gracefully to NumPy/SciPy otherwise.
- **Root Finding:** Bisection and Newton-Raphson methods (`bisection`, `newton_raphson`).
- **Numerical Differentiation:** Forward, backward, central differences, and GPU-accelerated gradient (`compute_derivative`, `forward_diff`, `backward_diff`, `central_diff`).
- **Numerical Integration:** Composite trapezoidal rule and adaptive quadrature / dense GPU grid integration (`trapezoidal_integral`, `analytical_integral`).
- **Interpolation:** Linear and Cubic Spline interpolation with vectorized GPU Horner evaluation (`linear_interpolation`, `spline_interpolation`).
- **Linear Systems:** Direct solver and LU decomposition with `cupyx.scipy.linalg` GPU support (`solve_linear_system`, `solve_linear_system_lu`).
- **ODE Solvers:** SciPy `odeint` on CPU and cuSOLVER-backed BDF1 / RK4 on GPU (`odeint_wrapper`).
- **Optimization:** Scalar and multivariate minimization wrappers (`minimize_scalar_wrapper`, `minimize_wrapper`).
- **Benchmarking & Plotting:** Timing utilities (`benchmark`, `timeit`) and interpolation visualization (`interpolate_and_plot`).
- **Interactive Web UI:** Built-in Gradio app (`app.py`) to test methods and compare CPU vs. GPU runtime live.

---

## Installation

Clone the repository and install in editable mode:

```bash
git clone https://github.com/KdirG/GPUPy.git
cd GPUPy
pip install -e .
```

Optional extras:

```bash
# For GPU acceleration (install the CuPy wheel matching your CUDA toolkit, e.g. cupy-cuda12x)
pip install -e ".[gpu]"

# For the interactive Gradio web interface
pip install -e ".[app]"

# For running tests
pip install -e ".[dev]"
```

Or install everything via `requirements.txt`:

```bash
pip install -r requirements.txt
```

---

## Quick Start

```python
import numpy as np
import GPUPy as gp

# 1. Root Finding
f = lambda x: x**2 - 4
df = lambda x: 2 * x

root_cpu = gp.newton_raphson(f, df, x0=3.0, use_gpu=False)
root_gpu = gp.newton_raphson(f, df, x0=3.0, use_gpu=True)  # Falls back to CPU if CuPy is missing
print(f"Root (CPU): {root_cpu:.6f} | Root (GPU): {root_gpu:.6f}")

# 2. Linear System (Ax = b)
A = np.array([[3.0, 2.0], [1.0, 4.0]])
b = np.array([5.0, 6.0])
x = gp.solve_linear_system(A, b, use_gpu=False)
print("Solution x:", x)

# 3. Benchmarking
cpu_time = gp.benchmark(gp.bisection, f, 0.0, 5.0, repeats=5, use_gpu=False)
print(f"Average bisection time (CPU): {cpu_time:.6f}s")
```

---

## Running the Gradio Web App

```bash
python app.py
```

Then open `http://127.0.0.1:7860` in your browser.

---

## Running Tests

```bash
pytest -v
```

GPU-specific tests are automatically skipped when CuPy is not installed.

---

## Benchmark Visualizations

| Integration Benchmark | ODE Solver Benchmark |
| :---: | :---: |
| ![Integration Benchmark](GPUPy/benchmarks/integration_benchmark_results.png) | ![ODE Solver Benchmark](GPUPy/benchmarks/ode_solver_benchmark_results.png) |

---

## Project Structure

```text
GPUPy/
├── .github/workflows/ci.yml      # Automated pytest CI pipeline
├── app.py                        # Interactive Gradio demo
├── pyproject.toml                # Package metadata & dependencies
├── requirements.txt              # Convenience dependency list
├── LICENSE                       # MIT License
└── GPUPy/
    ├── __init__.py
    ├── src/numerical_methods/    # Core library modules
    ├── tests/                    # Unit test suite (CPU & GPU)
    ├── examples/                 # Runnable usage examples
    ├── benchmarks/               # CPU vs GPU benchmark scripts
    ├── notebooks/                # Jupyter benchmark notebooks
    └── docs/user_manual.md       # Detailed user manual
```

---

## Contributing

Contributions are welcome!

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Run the test suite (`pytest -v`)
4. Commit your changes and open a Pull Request

---

## License

This project is licensed under the [MIT License](LICENSE).
