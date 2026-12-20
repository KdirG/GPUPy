"""Example: Numerical integration on CPU and GPU."""

import numpy as np
import GPUPy as gp


def main():
    x = np.linspace(0, np.pi, 1000)
    y = np.sin(x)

    trap_cpu = gp.trapezoidal_integral(x, y, use_gpu=False)
    trap_gpu = gp.trapezoidal_integral(x, y, use_gpu=True)
    quad_val, quad_err = gp.analytical_integral(np.sin, 0, np.pi, use_gpu=False)

    print(f"Trapezoidal (CPU): {trap_cpu:.8f}")
    print(f"Trapezoidal (GPU/fallback): {trap_gpu:.8f}")
    print(f"Adaptive Quad (CPU): {quad_val:.8f} (err={quad_err:.2e})")


if __name__ == "__main__":
    main()
