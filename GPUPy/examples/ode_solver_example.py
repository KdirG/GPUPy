"""Example: Solving an ODE system dy/dt = -y."""

import numpy as np
import GPUPy as gp


def main():
    t = np.linspace(0, 5, 50)
    y0 = [1.0]

    sol = gp.odeint_wrapper(lambda y, t_val: -y, y0, t, use_gpu=False)
    exact = np.exp(-t)

    print("Max error vs exp(-t):", np.max(np.abs(sol[:, 0] - exact)))


if __name__ == "__main__":
    main()
