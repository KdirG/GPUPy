"""Example: Numerical differentiation on CPU and GPU."""

import numpy as np
import GPUPy as gp


def main():
    x = np.linspace(0, 2 * np.pi, 100)
    y = np.sin(x)
    dx = x[1] - x[0]

    dy_central = gp.compute_derivative(y, dx=dx, method="central", use_gpu=False)
    dy_gpu = gp.compute_derivative(y, dx=dx, use_gpu=True)

    print("Max error vs cos(x) [CPU central]:", np.max(np.abs(dy_central - np.cos(x))))
    print("Max error vs cos(x) [GPU/fallback]:", np.max(np.abs(dy_gpu - np.cos(x))))


if __name__ == "__main__":
    main()
