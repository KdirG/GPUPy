"""Plotting utilities for GPUPy interpolation and numerical methods."""

import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, interp1d


def interpolate_and_plot(
    x,
    y,
    x_new,
    method="spline",
    bc_type="natural",
    title=None,
    save_path=None,
    show=True,
):
    """
    Interpolate using linear or cubic spline method and plot the result.

    Args:
        x (array-like): Known x values (strictly increasing).
        y (array-like): Known y values.
        x_new (array-like): New x values to interpolate.
        method (str): 'linear' or 'spline'.
        bc_type (str): Boundary condition for spline ('natural', 'clamped', 'not-a-knot').
        title (str, optional): Custom plot title.
        save_path (str, optional): Path to save the figure.
        show (bool): Whether to display the plot.

    Returns:
        tuple: (interpolated y values, matplotlib Figure)
    """
    if method == "linear":
        interpolator = interp1d(x, y, kind="linear", fill_value="extrapolate")
        y_new = interpolator(x_new)
        title = title or "Linear Interpolation Results"
    elif method == "spline":
        interpolator = CubicSpline(x, y, bc_type=bc_type)
        y_new = interpolator(x_new)
        title = title or f"Cubic Spline Interpolation ({bc_type})"
    else:
        raise ValueError("Invalid method. Choose 'linear' or 'spline'.")

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_new, y_new, "b-", linewidth=2, alpha=0.9, label=f"{method.capitalize()} interpolation")
    ax.plot(x, y, "ro", markersize=8, label="Original data")
    ax.plot(x_new, y_new, "g.", markersize=5, alpha=0.5, label="Interpolated points")

    ax.set_title(title, fontsize=14, pad=15)
    ax.set_xlabel("x values", fontsize=12)
    ax.set_ylabel("y values", fontsize=12)
    ax.legend(fontsize=10, framealpha=1)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return y_new, fig
