"""Example: Linear and cubic spline interpolation on CPU and GPU."""

import numpy as np
import GPUPy as gp


def main():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = x**2
    x_new = np.array([0.5, 1.5, 2.5, 3.5])

    lin = gp.linear_interpolation(x, y, x_new, use_gpu=False)
    spl = gp.spline_interpolation(x, y, x_new, bc_type="not-a-knot", use_gpu=False)

    print("x_new: ", x_new)
    print("Exact: ", x_new**2)
    print("Linear:", lin)
    print("Spline:", spl)


if __name__ == "__main__":
    main()
