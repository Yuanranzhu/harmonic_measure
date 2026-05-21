"""Solve a harmonic-measure Dirichlet problem on a rectangular tube.

The tube is the rectangle in the complex plane

    2 <= Re(z) <= 100,   -3/5 <= Im(z) <= 3.5.

Boundary values:
    u = 1 on the left and right sides,
    u = 0 on the top and bottom sides.

The script solves Laplace's equation Delta u = 0 with a finite-difference
5-point stencil on a uniform grid.  The solution u(x, y) is the harmonic
measure of the left/right boundary relative to the whole boundary.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def solve_harmonic_measure(
    nx: int = 401,
    ny: int = 101,
    x_min: float = 2.0,
    x_max: float = 100.0,
    y_min: float = -3.0 / 5.0,
    y_max: float = 3.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return x-grid, y-grid, and solution u[y_index, x_index].

    The boundary convention at the four corners is set by the top/bottom
    condition, so corner values are 0.  This choice has negligible effect away
    from the corners and avoids assigning conflicting values at corner points.
    """

    if nx < 3 or ny < 3:
        raise ValueError("nx and ny must both be at least 3.")

    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    hx = (x_max - x_min) / (nx - 1)
    hy = (y_max - y_min) / (ny - 1)

    nxi = nx - 2
    nyi = ny - 2
    n_unknowns = nxi * nyi

    main = np.full(n_unknowns, 2.0 / hx**2 + 2.0 / hy**2)
    east_west = np.full(n_unknowns - 1, -1.0 / hx**2)
    north_south = np.full(n_unknowns - nxi, -1.0 / hy**2)

    # Do not connect the last unknown of one row to the first unknown of next.
    for k in range(1, nyi):
        east_west[k * nxi - 1] = 0.0

    matrix = sparse.diags(
        diagonals=[main, east_west, east_west, north_south, north_south],
        offsets=[0, -1, 1, -nxi, nxi],
        format="csr",
    )

    rhs = np.zeros(n_unknowns)

    # Contributions from the left and right vertical boundaries, where u = 1.
    for j in range(nyi):
        rhs[j * nxi] += 1.0 / hx**2
        rhs[j * nxi + (nxi - 1)] += 1.0 / hx**2

    interior = spsolve(matrix, rhs).reshape((nyi, nxi))

    u = np.zeros((ny, nx))
    u[1:-1, 1:-1] = interior
    u[1:-1, 0] = 1.0
    u[1:-1, -1] = 1.0
    return x, y, u


def plot_solution(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    output_path: Path,
) -> None:
    """Save a contour plot of the solution."""

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3.6), constrained_layout=True)
    contour = ax.contourf(x, y, u, levels=np.linspace(0.0, 1.0, 41), cmap="viridis")
    ax.contour(x, y, u, levels=np.linspace(0.1, 0.9, 9), colors="white", linewidths=0.5)
    ax.set_xlabel("Re z")
    ax.set_ylabel("Im z")
    ax.set_title("Harmonic measure: vertical sides = 1, horizontal sides = 0")
    fig.colorbar(contour, ax=ax, label="u")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=401, help="number of grid points in x")
    parser.add_argument("--ny", type=int, default=101, help="number of grid points in y")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("tube_harmonic_measure.npz"),
        help="path for compressed NumPy output",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path(__file__).with_name("tube_harmonic_measure.png"),
        help="path for plot output; use --no-plot to skip",
    )
    parser.add_argument("--no-plot", action="store_true", help="do not write a plot")
    args = parser.parse_args()

    x, y, u = solve_harmonic_measure(nx=args.nx, ny=args.ny)
    np.savez_compressed(args.output, x=x, y=y, u=u)

    mid_y = np.argmin(np.abs(y - (y[0] + y[-1]) / 2.0))
    mid_x = np.argmin(np.abs(x - (x[0] + x[-1]) / 2.0))
    print(f"saved data to {args.output}")
    print(f"u at rectangle center approx = {u[mid_y, mid_x]:.8g}")
    print(f"solution range = [{u.min():.8g}, {u.max():.8g}]")

    if not args.no_plot:
        plot_solution(x, y, u, args.plot)
        print(f"saved plot to {args.plot}")


if __name__ == "__main__":
    main()
