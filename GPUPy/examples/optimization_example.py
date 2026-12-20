"""Example: Scalar and multivariate optimization."""

import numpy as np
import GPUPy as gp


def main():
    res_scalar = gp.minimize_scalar_wrapper(lambda x: (x - 3.0) ** 2, use_gpu=False)
    res_multi = gp.minimize_wrapper(
        lambda x: (x[0] - 2.0) ** 2 + (x[1] + 1.0) ** 2,
        x0=np.array([0.0, 0.0]),
        use_gpu=False,
    )

    print(f"Scalar minimum:       x = {res_scalar.x:.6f}, f(x) = {res_scalar.fun:.6e}")
    print(f"Multivariate minimum: x = {res_multi.x}, f(x) = {res_multi.fun:.6e}")


if __name__ == "__main__":
    main()
