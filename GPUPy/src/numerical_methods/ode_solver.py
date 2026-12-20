"""Ordinary Differential Equation (ODE) solvers with optional GPU acceleration."""

import warnings
import numpy as np
from scipy.integrate import odeint
from .utils import cp, CUPY_AVAILABLE


def odeint_wrapper(
    func,
    y0,
    t,
    use_gpu=None,
    args=(),
    method="BDF",
    atol=1e-6,
    rtol=1e-6,
    mxstep=500,
    h0=0.1,
    full_output=False,
    jacobian=None,
    **kwargs,
):
    """
    Solve an ODE system dy/dt = func(y, t, *args) on CPU or GPU.

    CPU path uses `scipy.integrate.odeint`.
    GPU path (when CuPy is available) supports:
      - 'BDF': Fixed-step 1st-order Backward Euler (BDF1) with Newton iterations via cuSOLVER.
      - 'RK4' / 'RK45': Fixed-step 4th-order Runge-Kutta (RK4) on GPU.

    Returns:
        numpy.ndarray (or tuple of (ndarray, dict) if full_output=True).
    """
    if use_gpu and not CUPY_AVAILABLE:
        warnings.warn(
            "CuPy is not available. Falling back to SciPy odeint on CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
        use_gpu = False

    if use_gpu:
        method_upper = method.upper()
        if method_upper not in ("BDF", "RK4", "RK45"):
            raise ValueError(f"Unsupported GPU ODE method '{method}'. Choose 'BDF', 'RK4', or 'RK45'.")

        y0_gpu = cp.asarray(y0, dtype=cp.float64)
        if y0_gpu.ndim == 0:
            y0_gpu = y0_gpu.reshape(1)
        t_gpu = cp.asarray(t, dtype=cp.float64)

        args_gpu = tuple(
            cp.asarray(arg) if isinstance(arg, np.ndarray) else arg
            for arg in args
        )

        def gpu_func(y, t_val, *f_args):
            return cp.asarray(func(y, t_val, *f_args), dtype=cp.float64)

        n_dim = len(y0_gpu)
        y_result = cp.zeros((len(t_gpu), n_dim), dtype=cp.float64)
        y_result[0] = y0_gpu

        if method_upper == "BDF":
            dt = cp.diff(t_gpu)

            if jacobian is not None:
                def gpu_jacobian(y, t_val, *f_args):
                    return cp.asarray(jacobian(y, t_val, *f_args), dtype=cp.float64)
            else:
                def gpu_jacobian(y, t_val, *f_args):
                    eps = 1e-8
                    jac = cp.zeros((n_dim, n_dim), dtype=cp.float64)
                    f0 = gpu_func(y, t_val, *f_args)
                    for col in range(n_dim):
                        y_perturbed = y.copy()
                        y_perturbed[col] += eps
                        f1 = gpu_func(y_perturbed, t_val, *f_args)
                        jac[:, col] = (f1 - f0) / eps
                    return jac

            for i in range(1, len(t_gpu)):
                step = dt[i - 1]
                y_prev = y_result[i - 1]
                y_next = y_prev.copy()

                for _ in range(10):
                    f_next = gpu_func(y_next, t_gpu[i], *args_gpu)
                    residual = y_next - y_prev - step * f_next

                    if float(cp.max(cp.abs(residual))) < atol:
                        break

                    jac = gpu_jacobian(y_next, t_gpu[i], *args_gpu)
                    jac_system = cp.eye(n_dim, dtype=cp.float64) - step * jac
                    delta = cp.linalg.solve(jac_system, residual)
                    y_next = y_next - delta

                y_result[i] = y_next

        else:  # RK4 / RK45
            for i in range(1, len(t_gpu)):
                h = t_gpu[i] - t_gpu[i - 1]
                yi = y_result[i - 1]
                ti = t_gpu[i - 1]

                k1 = gpu_func(yi, ti, *args_gpu)
                k2 = gpu_func(yi + (h / 2.0) * k1, ti + h / 2.0, *args_gpu)
                k3 = gpu_func(yi + (h / 2.0) * k2, ti + h / 2.0, *args_gpu)
                k4 = gpu_func(yi + h * k3, ti + h, *args_gpu)

                y_result[i] = yi + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        result = cp.asnumpy(y_result)

        if full_output:
            info_dict = {
                "message": f"GPU-accelerated {method_upper} method",
                "nst": len(t) - 1,
                "nfe": (len(t) - 1) * (4 if method_upper in ("RK4", "RK45") else 10),
                "success": True,
            }
            return result, info_dict
        return result

    return odeint(
        func,
        y0,
        t,
        args=args,
        atol=atol,
        rtol=rtol,
        mxstep=mxstep,
        h0=h0,
        full_output=full_output,
        **kwargs,
    )
