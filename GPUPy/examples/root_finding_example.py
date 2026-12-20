"""Example: Root finding with Bisection and Newton-Raphson."""

import GPUPy as gp


def main():
    f = lambda x: x**2 - 4.0
    df = lambda x: 2.0 * x

    root_bis = gp.bisection(f, 0.0, 3.0, tolerance=1e-8, use_gpu=False)
    root_nr = gp.newton_raphson(f, df, x0=3.0, tol=1e-8, use_gpu=False)

    print(f"Bisection root:      {root_bis:.8f}")
    print(f"Newton-Raphson root: {root_nr:.8f}")


if __name__ == "__main__":
    main()
