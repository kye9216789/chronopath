"""Replay Neon R1 seed 202601. SciPy HiGHS solves each LP in (x,u,y)."""

import subprocess
import math
import numpy as np
from scipy.optimize import linprog

BIN = "target/debug/examples/cp7_driver"


def run_rust(nodes, fixed, start, rows):
    lines = [
        " ".join(f"{v:.17e}" for v in nodes),
        " ".join("None" if f is None else f"{f:.17e}" for f in fixed),
        f"{start:.17e}",
    ]
    for i, side, a, b, lo, hi in rows:
        lines.append(f"{i} {side} {a:.17e} {b:.17e} {lo:.17e} {hi:.17e}")
    out = (
        subprocess.check_output([BIN], input="\n".join(lines) + "\n", text=True)
        .strip()
        .splitlines()
    )
    idx = 0
    k_status, K = None, None
    s_status, sec, x, u = None, None, None, None
    if out[0].startswith(("GRID_ERR", "ROW_ERR", "ADD_ERR")):
        return out[0], None, out[0], None, None, None
    if out[idx] == "K_OK":
        k_status = "OK"
        idx += 1
        K = []
        for _ in range(len(nodes)):
            lo, hi = map(float, out[idx].split())
            K.append((lo, hi))
            idx += 1
    else:
        k_status = out[idx]
        idx += 1
    if idx < len(out):
        if out[idx].startswith("SOLVE_OK"):
            s_status = "OK"
            sec = float(out[idx].split()[1])
            x = np.array([float(v) for v in out[idx + 1].split()])
            u = np.array([float(v) for v in out[idx + 2].split()])
        else:
            s_status = out[idx]
    return k_status, K, s_status, sec, x, u


def stage_lp(rows, span, current, successor, cost):
    """Use independent variables (x,u,y) and an explicit dynamics equality."""
    matrix, limits = [], []
    for side, a, b, lo, hi in rows:
        coeff = [b, a, 0.0] if side == "L" else [0.0, a, b]
        matrix.extend([coeff, [-v for v in coeff]])
        limits.extend([hi, -lo])
    return linprog(
        cost,
        A_ub=matrix,
        b_ub=limits,
        A_eq=[[1.0, span, -1.0]],
        b_eq=[0.0],
        bounds=[current, (None, None), successor],
        method="highs",
    )


def lp_oracle(nodes, fixed, start, rows):
    spans = 2 * np.diff(nodes)
    stages = [[] for _ in spans]
    for i, *row in rows:
        stages[i].append(row)
    k = [None] * len(nodes)
    k[-1] = (fixed[-1], fixed[-1])
    for i in reversed(range(len(spans))):
        current = (0.0, None) if fixed[i] is None else (fixed[i], fixed[i])
        args = stages[i], spans[i], current, k[i + 1]
        low = stage_lp(*args, [1.0, 0.0, 0.0])
        if low.status == 2:
            return "INFEASIBLE", None, "INFEASIBLE", None, None, None
        high = stage_lp(*args, [-1.0, 0.0, 0.0])
        assert low.success and high.success, (i, low.message, high.message)
        k[i] = (max(0.0, low.fun), -high.fun)
    if not k[0][0] <= start <= k[0][1]:
        return "OK", k, "INFEASIBLE", None, None, None
    x = [start]
    u = []
    for i, span in enumerate(spans):
        result = stage_lp(stages[i], span, (x[-1], x[-1]), k[i + 1], [0.0, -1.0, 0.0])
        assert result.success, (i, result.message)
        _, acceleration, y = result.x
        if x[-1] == 0 and y == 0:
            return "OK", k, "GREEDY_STOP", None, None, None
        x.append(y)
        u.append(acceleration)
    speeds = np.sqrt(x)
    time = sum(spans / (speeds[:-1] + speeds[1:]))
    return "OK", k, "OK", time, np.array(x), np.array(u)


def sample(rng, trial):
    n = int(rng.integers(2, 10))
    # Mix uniform and strongly nonuniform grids
    if trial % 2 == 0:
        h = rng.uniform(0.05, 1.5, n)
    else:
        h = 10.0 ** rng.uniform(-4.0, 0.5, n)
    nodes = np.r_[0.0, np.cumsum(h)]
    fixed = [None] * (n + 1)
    fixed[-1] = float(rng.choice([0.0, 0.25, 1.0, 2.0]))
    if n >= 4 and trial % 5 == 0:
        fixed[n // 2] = float(rng.choice([0.0, 0.5]))
    rows = []
    # Add 1–3 coupled rows to each bounded stage.
    V2 = float(rng.uniform(0.5, 4.0))
    amax = float(rng.uniform(0.5, 5.0))
    for i in range(n):
        rows.append((i, "L", 0.0, 1.0, 0.0, V2))
        rows.append((i, "L", 1.0, 0.0, -amax, amax))
        for _ in range(int(rng.integers(1, 4))):
            side = "L" if rng.random() < 0.7 else "R"
            a = 0.0 if rng.random() < 0.15 else float(rng.uniform(-3.0, 3.0))
            b = float(rng.uniform(-2.0, 2.0))
            # Pick bounds around a nominal feasible point so mix of feasible/infeasible
            mid = b * 0.3 * V2
            span_w = float(rng.uniform(0.5, 5.0))
            lo = mid - span_w * float(rng.uniform(0.2, 1.0))
            hi = mid + span_w * float(rng.uniform(0.2, 1.0))
            if trial % 7 == 0:
                # Force a zero bound on some trials!
                if rng.random() < 0.5:
                    hi = 0.0
                    lo = -abs(span_w) - 1.0
                else:
                    lo = 0.0
                    hi = abs(span_w) + 1.0
            rows.append((i, side, a, b, lo, hi))
    start = float(rng.choice([0.0, 0.2, 0.8]))
    return nodes, fixed, start, rows


def main():
    rng = np.random.default_rng(202601)
    max_k_err = 0.0
    max_x_err = 0.0
    max_u_err = 0.0
    max_t_err = 0.0
    max_dyn_err = 0.0
    max_phys_viol = 0.0
    mismatches = []
    n_ok = 0
    n_inf = 0
    n_cases = 100

    for trial in range(n_cases):
        nodes, fixed, start, rows = sample(rng, trial)
        n = len(nodes) - 1
        rk, rK, rs, rsec, rx, ru = run_rust(nodes, fixed, start, rows)
        lk, lK, ls, lsec, lx, lu = lp_oracle(nodes, fixed, start, rows)

        if rk == "OK" and lk == "OK":
            assert np.isfinite(rK).all() and np.isfinite(lK).all()
            k_err = max(
                abs(rK[i][j] - lK[i][j])
                for i in range(n + 1)
                for j in (0, 1)
                if math.isfinite(rK[i][j]) and math.isfinite(lK[i][j])
            )
            max_k_err = max(max_k_err, k_err)
            if rs == "OK" and ls == "OK":
                assert (
                    np.isfinite(rx).all()
                    and np.isfinite(ru).all()
                    and math.isfinite(rsec)
                    and math.isfinite(lsec)
                )
                n_ok += 1
                x_err = float(np.max(np.abs(rx - lx)))
                u_err = float(np.max(np.abs(ru - lu)))
                t_err = abs(rsec - lsec)
                dyn_err = float(np.max(np.abs(np.diff(rx) - 2.0 * np.diff(nodes) * ru)))
                # Independent physical constraint check from returned (rx, ru)
                p_viol = 0.0
                for i, side, a, b, lo, hi in rows:
                    xv = rx[i] if side == "L" else rx[i + 1]
                    val = a * ru[i] + b * xv
                    p_viol = max(p_viol, max(0.0, val - hi, lo - val))
                max_x_err = max(max_x_err, x_err)
                max_u_err = max(max_u_err, u_err)
                max_t_err = max(max_t_err, t_err)
                max_dyn_err = max(max_dyn_err, dyn_err)
                max_phys_viol = max(max_phys_viol, p_viol)
                if max(k_err, x_err, p_viol) > 1e-8:
                    mismatches.append((trial, "ERR", k_err, x_err, u_err, p_viol))
            elif rs != ls:
                # Check if near boundary
                if not (rs == "SOLVE_ERR Infeasible" and ls == "INFEASIBLE") and not (
                    rs == "SOLVE_ERR GreedyStop" and ls == "GREEDY_STOP"
                ):
                    mismatches.append(
                        (trial, "SOLVE_MISMATCH", rs, ls, k_err, start, rK[0], lK[0])
                    )
        elif rk == "K_ERR Infeasible" and lk == "INFEASIBLE":
            n_inf += 1
        else:
            mismatches.append((trial, "K_MISMATCH", rk, lk, rs, ls))

    print(
        f"100 randomized LP trials: both_OK={n_ok}, both_INF={n_inf}, mismatches={len(mismatches)}"
    )
    print(f"  max |K_rust - K_lp|   = {max_k_err:.3e}")
    print(f"  max |x_rust - x_lp|   = {max_x_err:.3e}")
    print(f"  max |u_rust - u_lp|   = {max_u_err:.3e}")
    print(f"  max |t_rust - t_lp|   = {max_t_err:.3e}")
    print(f"  max |dx - 2hu|        = {max_dyn_err:.3e}")
    print(f"  max phys viol (a*u+bx)= {max_phys_viol:.3e}")
    for m in mismatches[:15]:
        print("  MISMATCH:", m)

    assert not mismatches
    assert (n_ok, n_inf) == (50, 33)
    assert (
        max(max_k_err, max_x_err, max_u_err, max_t_err, max_dyn_err, max_phys_viol)
        < 1e-8
    )


if __name__ == "__main__":
    main()
