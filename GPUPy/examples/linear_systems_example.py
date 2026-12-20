"""Example: Solving Ax = b with direct and LU solvers."""

import numpy as np
import GPUPy as gp


def main():
    A = np.array([[3.0, 2.0], [1.0, 4.0]])
    b = np.array([5.0, 6.0])

    x_direct = gp.solve_linear_system(A, b, use_gpu=False)
    x_lu = gp.solve_linear_system_lu(A, b, use_gpu=False)

    print("Direct solve:", x_direct)
    print("LU solve:    ", x_lu)


if __name__ == "__main__":
    main()
