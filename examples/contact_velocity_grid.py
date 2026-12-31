"""A known release at s=1/2 with a steep approach to contact."""

import numpy as np

import chronopath as cp
from chronopath.grid import refine_velocity_grid
from chronopath.toppra import PolynomialPath
from chronopath.toppra.constraint import JointVelocityConstraintVarying


def limit(s):
    return min(1.25, 0.625 + max(16 * (0.34375 - s), 4 * (s - 0.34375)))


def envelope(a, b):
    low = limit(min(b, max(a, 0.34375)))
    high = max(limit(a), limit(b))
    return [[-high, low]], [[-low, high]]


def main():
    print("Sampled grids can miss narrow dips. Caps can add time or prevent a solve.")
    path = PolynomialPath([0, 1])
    row = JointVelocityConstraintVarying(lambda s: [limit(s)], vlim_interval=envelope)
    options = dict(v_start=1.0, v_end=1.0, safety_margin=0.2)
    baseline = None
    for name in ("uniform", "sample", "interval"):
        rows = [row]
        grid = np.linspace(0, 1, 17)
        label = name
        if name != "uniform":
            refined = refine_velocity_grid(
                path,
                row,
                gridpoints=np.linspace(0, 1, 9),
                events=(0.5,),
                max_points=17,
                max_rounds=8,
                atol=0.01,
                mode=name,
                caps=name == "interval",
            )
            grid = refined.grid
            label = refined.status
            if name == "interval":
                rows.append(refined.cap_constraint(**options))
        result = cp.retime(
            path, rows, gridpoints=grid, mu=0.0, backend="cpu", **options
        )
        if result.status != "Ok":
            raise RuntimeError(result.status)
        report = cp.verify_between_nodes(
            path,
            result.trajectory,
            [row],
            method="enclose",
            strict_enclose=name == "interval",
        )
        duration = result.trajectory.duration
        if baseline is None:
            baseline = duration
        print(
            f"{label} N={len(grid)} original={report.verdict} "
            f"sampled overspeed lower bound={max(0.,-report.worst_sampled_margin):.6g} "
            f"time={duration:.6f}s change={duration/baseline-1:+.2%}"
        )


if __name__ == "__main__":
    main()
