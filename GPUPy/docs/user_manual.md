# GPUPy User Manual

## Overview

GPUPy provides a unified interface for common numerical methods on CPU (NumPy/SciPy) and GPU (CuPy). Every public function accepts a `use_gpu` flag. When `use_gpu=True` is requested on a machine without CuPy, GPUPy emits a `RuntimeWarning` and automatically falls back to the CPU implementation.

## Modules Reference

### 1. Core (`core.py`)
- `matrix_multiply(A, B, use_gpu=False)`: Matrix multiplication for 2D arrays on CPU or GPU.

### 2. Root Finding (`root_finding.py`)
- `bisection(func, a, b, tolerance=1e-6, max_iterations=100, use_gpu=None)`
- `newton_raphson(f, df, x0, tol=1e-6, max_iter=100, use_gpu=None)`

### 3. Differentiation (`differentiation.py`)
- `compute_derivative(data, dx=1.0, method="auto", use_gpu=False)`
  - Supported methods: `"auto"` (`np.gradient`), `"forward"`, `"backward"`, `"central"`.
- `forward_diff(data, dx=1.0)`, `backward_diff(data, dx=1.0)`, `central_diff(data, dx=1.0)`

### 4. Integration (`integration.py`)
- `trapezoidal_integral(x, y, use_gpu=None)`
- `analytical_integral(func, a, b, use_gpu=False, num_points=1000)`
  - Uses `scipy.integrate.quad` on CPU and dense GPU trapezoidal integration on GPU.

### 5. Interpolation (`interpolation.py` & `interpolation_gpu.py`)
- `linear_interpolation(x, y, x_new, use_gpu=False)`
- `spline_interpolation(x, y, x_new, bc_type="natural", use_gpu=False)`
  - Supported `bc_type`: `"natural"`, `"clamped"`, `"not-a-knot"`.

### 6. Linear Systems (`linear_systems.py`)
- `solve_linear_system(A, b, use_gpu=None)`
- `solve_linear_system_lu(A, b, use_gpu=None)`

### 7. ODE Solvers (`ode_solver.py`)
- `odeint_wrapper(func, y0, t, use_gpu=None, args=(), method="BDF", ...)`
  - CPU path uses `scipy.integrate.odeint`.
  - GPU path supports fixed-step `"BDF"` (Backward Euler with cuSOLVER Newton steps) and `"RK4"` / `"RK45"` (fixed-step 4th-order Runge-Kutta).

### 8. Optimization (`optimization.py`)
- `minimize_scalar_wrapper(func, use_gpu=None, method="brent", bounds=None, options=None)`
- `minimize_wrapper(func, x0, use_gpu=None, method="BFGS", jac=None, bounds=None, constraints=None, options=None)`

### 9. Utilities & Plotting (`utils.py`, `plot.py`)
- `is_gpu_available()`, `choose_backend(use_gpu=None)`, `to_gpu_array(arr)`, `to_cpu_array(arr)`
- `benchmark(method_func, *args, repeats=5, **kwargs)`, `timeit`
- `relative_error(approx, exact)`, `absolute_error(approx, exact)`
- `compile_function_from_string(func_str, var="x")`, `create_ode_func_from_string(func_str)` (AST-validated safe math parser)
- `interpolate_and_plot(x, y, x_new, method="spline", bc_type="natural", show=True)`
