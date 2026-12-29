from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache
from typing import Literal, Protocol

import numpy as np
from numpy.polynomial import Polynomial as Poly


class JerkStatus(Enum):
    Ok = "Ok"
    Infeasible = "Infeasible"
    Unresolved = "Unresolved"
    InsufficientAccuracy = "InsufficientAccuracy"


@dataclass(frozen=True)
class Path:
    breaks: tuple
    pieces: tuple

    def jets(self, s, order=3):
        s = np.asarray(s)
        if len(self.pieces) == 1 and all(p.degree() <= 3 for p in self.pieces[0]):
            a, b, c, d = np.stack(
                [
                    p.coef if p.degree() == 3 else np.pad(p.coef, (0, 3 - p.degree()))
                    for p in self.pieces[0]
                ],
                axis=1,
            )
            x = s[..., None]
            return (
                a + x * (b + x * (c + x * d)),
                b + x * (2 * c + 3 * d * x),
                2 * c + 6 * d * x,
                6 * d + 0 * x,
                0 * d + 0 * x,
            )[: order + 1]
        i = np.searchsorted(self.breaks[1:-1], s.real, side="right")
        return tuple(
            np.stack(
                [
                    np.choose(i, [piece[k].deriv(r)(s) for piece in self.pieces])
                    for k in range(len(self.pieces[0]))
                ],
                axis=-1,
            )
            for r in range(order + 1)
        )


def bezier(controls):
    a, b, c, d = controls
    return Path(
        (0, 1),
        (
            tuple(
                Poly(row)
                for row in np.stack(
                    [a, 3 * (b - a), 3 * (c - 2 * b + a), d - 3 * c + 3 * b - a], axis=1
                )
            ),
        ),
    )


@dataclass(frozen=True)
class Trajectory:
    knots_t: np.ndarray
    local_seconds: tuple[Poly, ...]


@dataclass(frozen=True)
class JerkProblem:
    path: Path
    s: np.ndarray
    v_lim: float | np.ndarray
    a_lim: float | np.ndarray
    j_lim: float | np.ndarray
    boundary: tuple = (0.0, 0.0, 0.0, 0.0)
    mode: Literal["sampled", "continuous"] = "sampled"
    mu: float = 0.01
    stops: tuple = ()
    controls: np.ndarray | None = None
    torque_limits: tuple | None = None
    rnea: object | None = None

    @property
    def limits(self):
        return np.stack(
            [
                np.broadcast_to(limit, (len(self.path.pieces[0]),))
                for limit in (self.v_lim, self.a_lim, self.j_lim)
            ]
        )

    def continuous_samples(self, duration):
        half = np.linspace(0, duration / 2, len(self.s) // 2 + 1)
        times = np.r_[half, duration / 2 + half]
        sides = np.full(len(times), "right")
        sides[[len(half) - 1, -1]] = "left"
        return zip(times, sides, strict=True)

    def parameters(self):
        return np.r_[
            self.v_lim,
            self.a_lim,
            self.j_lim,
            self.boundary,
            [] if self.controls is None else self.controls.ravel(),
        ]

    def perturb(self, p):
        i = 0
        limits = []
        for value in (self.v_lim, self.a_lim, self.j_lim):
            end = i + np.size(value)
            limits.append(p[i:end] if np.ndim(value) else p[i])
            i = end
        controls = (
            None if self.controls is None else p[i + 4 :].reshape(self.controls.shape)
        )
        return replace(
            self,
            v_lim=limits[0],
            a_lim=limits[1],
            j_lim=limits[2],
            boundary=tuple(p[i : i + 4]),
            controls=controls,
            path=self.path if controls is None else bezier(controls),
        )


class JerkSensitivities(Protocol):
    def jvp(self, tangent: np.ndarray) -> np.ndarray: ...
    def vjp(self, cotangent: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class DenseSensitivities:
    parameters: np.ndarray
    jacobian: np.ndarray

    def jvp(self, tangent):
        return self.jacobian @ tangent

    def vjp(self, cotangent):
        return self.jacobian.T @ cotangent


@dataclass(frozen=True)
class JerkSolution:
    status: JerkStatus
    duration: float = 0.0
    x: np.ndarray | None = None
    u: np.ndarray | None = None
    j: np.ndarray | None = None
    traj: Trajectory | None = None
    sensitivities: JerkSensitivities | None = None
    sample: np.ndarray | None = None

    @property
    def feasible(self):
        return self.status is JerkStatus.Ok

    def outputs(self):
        if self.x is None or self.u is None or self.j is None or self.sample is None:
            raise ValueError("differentiable outputs require x, u, j and sample")
        return np.r_[self.duration, self.x, self.u, self.j.ravel(), self.sample]


class JerkSolver(Protocol):
    def solve(self, problem: JerkProblem, backward: bool = True) -> JerkSolution: ...
    def batch(self, problems: list[JerkProblem]) -> list[JerkSolution]: ...
    def batch_reduce(
        self, problems: list[JerkProblem], weights: np.ndarray
    ) -> np.ndarray: ...


def roots_in(poly, width):
    return [
        z.real * width
        for z in poly(Poly([0, width])).roots()
        if abs(z.imag) < 1e-8 and 0 < z.real < 1
    ]


class Violation(ValueError):
    def __init__(self, kind, time, excess):
        self.kind, self.time, self.excess = kind, time, excess
        super().__init__(f"{kind} at {time}, excess {excess}")


def verify_continuous_jerk(
    path, traj, v_lim, a_lim, j_lim, tol=1e-6, boundary=(0, 0, 0, 0)
):
    knots = np.asarray(traj.knots_t)
    if (
        not np.all(np.isfinite(np.r_[knots, boundary, v_lim, a_lim, j_lim, tol]))
        or len(knots) < 2
        or knots[0] != 0
        or np.any(np.diff(knots) <= 0)
        or len(traj.local_seconds) != len(knots) - 1
        or tol < 0
    ):
        raise ValueError("invalid time domain")
    previous = None
    worst = None

    def match(actual, expected, time, kind):
        error = np.max(abs(np.asarray(actual) - expected))
        if not np.isfinite(error) or error > tol:
            raise Violation(kind, time, error)

    for start, width, s in zip(
        knots[:-1], np.diff(knots), traj.local_seconds, strict=True
    ):
        if not np.isfinite(s.coef).all() or s.degree() > 5:
            raise ValueError("invalid polynomial")
        cuts = sorted(
            {
                0.0,
                width,
                *(r for k in path.breaks[1:-1] for r in roots_in(s - k, width)),
            }
        )
        for lo, hi in zip(cuts, cuts[1:]):
            index = np.searchsorted(path.breaks[1:-1], s((lo + hi) / 2))
            local = s(Poly([lo, 1]))
            curves = [local, *(p(local) for p in path.pieces[index])]
            left, right = [
                np.array([[p.deriv(i)(t) for i in range(3)] for p in curves])
                for t in (0, hi - lo)
            ]
            if previous is None:
                match(left[0], [0, *boundary[:2]], 0, "initial")
            else:
                match(left, previous, start + lo, "C2")
            previous = right
            for joint, curve in enumerate(curves):
                for order, limit in enumerate((v_lim, a_lim, j_lim), 1):
                    if not joint and order > 1:
                        continue
                    derivative = curve.deriv(order)
                    points = np.r_[
                        np.linspace(0, hi - lo, 65),
                        roots_in(derivative.deriv(), hi - lo),
                    ]
                    values = derivative(points)
                    if not np.all(np.isfinite(values)):
                        raise ValueError("nonfinite derivative")
                    excess = (
                        abs(values)
                        - np.broadcast_to(limit, (len(curves) - 1,))[joint - 1]
                        if joint
                        else -values
                    )
                    i = excess.argmax()
                    if excess[i] > tol and (worst is None or excess[i] > worst.excess):
                        kind = (
                            ("speed", "acceleration", "jerk")[order - 1]
                            if joint
                            else "reversal"
                        )
                        worst = Violation(kind, start + lo + points[i], excess[i])
    match(previous[0], [1, *boundary[2:]], knots[-1], "terminal")
    if worst:
        raise worst


def s_curve(V, A, J):
    ramp = min((0.5 / J) ** (1 / 3), A / J, np.sqrt(V / J))
    if ramp == A / J:
        plateau = min(V / A - ramp, (np.sqrt(ramp**2 + 4 / A) - 3 * ramp) / 2)
    else:
        plateau = 0.0
    peak = J * ramp * (ramp + plateau)
    cruise = max(0.0, 1 / peak - 2 * ramp - plateau)
    if cruise > 1e-12:
        grad = (
            [-1 / V**2 + 1 / A, -V / A**2 + 1 / J, -A / J**2]
            if plateau > 0
            else [-1 / V**2 + ramp / V, 0, -ramp / J]
        )
    elif plateau > 0:
        root = np.sqrt(ramp**2 + 4 / A)
        grad = [
            0,
            (1 + ramp / root) / J - 2 / (A**2 * root),
            -(1 + ramp / root) * ramp / J,
        ]
    else:
        grad = [0, 0, -4 * ramp / (3 * J)]
    knots = [0.0]
    pieces = []
    state = [0.0, 0.0, 0.0]
    for dt, j in zip(
        [ramp, plateau, ramp, cruise, ramp, plateau, ramp], [J, 0, -J, 0, -J, 0, J]
    ):
        if dt > 1e-13:
            p = Poly([state[0], state[1], state[2] / 2, j / 6])
            state = [p.deriv(i)(dt) for i in range(3)]
            knots.append(knots[-1] + dt)
            pieces.append(p)
    return Trajectory(np.array(knots), tuple(pieces)), np.array(grad)


def spatial_mutant(grid, x):
    speed = np.sqrt(x)
    dt = 2 * np.diff(grid) / (speed[1:] + speed[:-1])
    u = np.diff(x) / (2 * np.diff(grid))
    return Trajectory(
        np.r_[0, np.cumsum(dt)],
        tuple(Poly([s, v, a / 2]) for s, v, a in zip(grid, speed, u)),
    ), speed[1:-1] * np.diff(u) * 2 / (grid[2:] - grid[:-2])


def complex_jacobian(fn, p):
    h = 1e-25
    return np.stack([fn(p + 1j * h * d).imag / h for d in np.eye(len(p))], axis=-1)


def tangent(J, x, y):
    return J * (3 - x / y) / (2 * np.sqrt(y))


def newton(system, z, tolerance=2e-12):
    for _ in range(90):
        value, g, H = system(z)
        if np.linalg.norm(g, np.inf) < tolerance:
            return z
        np.linalg.cholesky(H)
        step = np.linalg.solve(H, -g)
        for k in range(55):
            trial = z + step * 2.0**-k
            result = system(trial)
            if result is not None and result[0] <= value + 1e-4 * g @ (
                trial - z
            ) + 32 * np.spacing(abs(value) + 1):
                z = trial
                break
        else:
            raise ArithmeticError("line search")
    raise ArithmeticError("stationarity")


def implicit(H, mixed, outputs, z, p, shift=0.0):
    if not np.isfinite(H).all() or np.linalg.cond(H) > 1e12:
        raise np.linalg.LinAlgError("conditioning")
    dz = np.linalg.solve(H + shift * np.eye(len(z)), -mixed)
    direct = complex_jacobian(lambda a: outputs(z, a), p)
    return DenseSensitivities(
        p, direct + complex_jacobian(lambda y: outputs(y, p), z) @ dz
    )


class Sampled:
    def __init__(self, p, model):
        if any(np.real(p.boundary[1::2])):
            raise NotImplementedError("sampled endpoint accelerations")
        self.p, self.model = p, model
        h = np.diff(p.s)
        eye = np.eye(len(p.s))
        D = np.diff(eye, axis=0) / (2 * h[:, None])
        self.D = D
        self.free = np.delete(np.arange(len(h) + 1), [0, *p.stops, len(h)])
        self.fixed = np.zeros(len(p.s), dtype=p.parameters().dtype)
        self.fixed[[0, -1]] = np.square(p.boundary[::2])
        _, q1, q2, q3 = p.path.jets(p.s)
        b = np.diff(D, axis=0) * 2 / (h[1:] + h[:-1])[:, None]
        avg = (h[1:, None] * D[:-1] + h[:-1, None] * D[1:]) / (h[1:] + h[:-1])[:, None]

        def rows(q, M):
            return q[:, :, None] * M[:, None, :]

        self.L = rows(q1[1:-1], b) + 3 * rows(q2[1:-1], avg) + rows(q3[1:-1], eye[1:-1])
        self.joints = q1.shape[1]
        self.C = np.repeat(eye[self.free], self.joints, axis=0)
        self.R = self.L[self.free - 1].reshape(-1, len(eye))
        V, A, J = p.limits
        self.J = np.tile(J, len(self.free))
        if model == "A":
            ratios = (q1[self.free] / V) ** 2
            peak = ratios[np.arange(len(self.free)), ratios.real.argmax(axis=1)]
            if np.any(peak.real == 0):
                raise ArithmeticError("unbounded speed anchor")
            self.cap = 1 / peak
        velocity = rows(q1**2, eye)
        accel = np.concatenate(
            [
                rows(q1[side], D) + rows(q2[side], eye[side])
                for side in (slice(None, -1), slice(1, None))
            ]
        )
        self.M = np.concatenate(
            [
                -eye[self.free],
                velocity.reshape(-1, len(eye)),
                accel.reshape(-1, len(eye)),
                -accel.reshape(-1, len(eye)),
            ]
        )
        self.bounds = np.r_[
            np.zeros(len(self.free)), np.tile(V**2, len(eye)), np.tile(A, 4 * len(h))
        ]
        self.h = h
        self.W = (eye[1:] + eye[:-1])[:, self.free]

    def profile(self, z):
        x = self.fixed.astype(np.result_type(self.fixed, z))
        x[self.free] = z
        v = np.sqrt(x)
        v[[0, -1]] = self.p.boundary[::2]
        dt = 2 * self.h / (v[1:] + v[:-1])
        u = self.D @ x
        jerk = v[1:-1, None] * np.einsum("ijk,k->ij", self.L, x)
        times = np.r_[0, dt.cumsum()]
        t = 0.37 * dt.sum()
        i = np.searchsorted(times.real, t.real) - 1
        tau = t - times[i]
        s = self.p.s[i] + v[i] * tau + u[i] * tau**2 / 2
        return JerkSolution(
            JerkStatus.Ok, dt.sum(), x, u, jerk, sample=self.p.path.jets(s, 0)[0]
        )

    def system(self, z, anchor=None):
        p = self.p
        mu = p.mu
        x = self.fixed.astype(np.result_type(z, self.fixed))
        x[self.free] = z
        slack = self.bounds - self.M @ x
        if slack.real.min() <= 0:
            return None
        v = np.sqrt(x)
        v[[0, -1]] = p.boundary[::2]
        w = v[:-1] + v[1:]
        dt = 2 * self.h / w
        W = self.W / (2 * v[self.free])
        g = -W.T @ (dt / w)
        H = W.T @ ((2 * dt / w**2)[:, None] * W) - np.diag(g / (2 * z))
        value = dt.sum() - mu * np.log(slack).sum()
        G = self.M[:, self.free] / slack[:, None]
        g += mu * G.sum(axis=0)
        H += mu * G.T @ G
        t, linear = self.C @ x, self.R @ x
        C, R = self.C[:, self.free], self.R[:, self.free]
        if self.model == "A" or anchor is not None:
            y = np.repeat(self.cap if self.model == "A" else anchor, self.joints)
            for sign in (-1, 1):
                d = tangent(self.J, t, y) + sign * linear
                if d.real.min() <= 0:
                    return None
                G = (sign * R - self.J[:, None] * C / (2 * y[:, None] ** 1.5)) / d[
                    :, None
                ]
                value -= mu * np.log(d).sum()
                g -= mu * G.sum(axis=0)
                H += mu * G.T @ G
            if anchor is not None:
                value -= mu * np.log(t).sum()
                g -= mu * C.T @ (1 / t)
                H += mu * (C.T / t**2) @ C
        else:
            d = self.J**2 - t * linear**2
            if d.real.min() <= 0:
                return None
            G = (linear[:, None] ** 2 * C + (2 * t * linear)[:, None] * R) / d[:, None]
            value -= mu * np.log(d).sum()
            g += mu * G.sum(axis=0)
            cross = (C.T * (2 * linear / d)) @ R
            H += mu * (G.T @ G + cross + cross.T + (R.T * (2 * t / d)) @ R)
        return value, g, H

    def solve(self, seed=0.05, backward=True, shift=0.0, frozen=False):
        p = self.p
        indices = [0, *p.stops, len(p.s) - 1]
        fixed = p.s[indices]
        left = np.searchsorted(fixed, p.s[self.free]) - 1
        grid = p.s[self.free]
        z = np.interp(grid, fixed, self.fixed[indices]) + seed * (
            grid - fixed[left]
        ) * (fixed[left + 1] - grid)
        if self.system(z) is None:
            return JerkSolution(JerkStatus.Unresolved)
        tol = 1e-10 if len(z) > 15 else 2e-12
        if self.model == "C->B":
            for _ in range(40):
                old = z
                z = newton(lambda a: self.system(a, old), z, 1e-10)
                if self.system(z) is None:
                    raise ArithmeticError("unsafe substep")
                if np.linalg.norm(self.system(z)[1], np.inf) < 1e-5:
                    break
        z = newton(self.system, z, tol)
        np.linalg.cholesky(self.system(z)[2])
        result = self.profile(z)
        if not backward:
            return result
        H = self.system(z, z if frozen else None)[2]
        params = p.parameters()

        def at(a):
            return Sampled(p.perturb(a), self.model)

        mixed = complex_jacobian(
            lambda a: at(a).system(z, z if frozen else None)[1], params
        )
        return replace(
            result,
            sensitivities=implicit(
                H, mixed, lambda y, a: at(a).profile(y).outputs(), z, params, shift
            ),
        )


_HERMITE = np.linalg.inv(
    np.array(
        [
            [Poly.basis(k).deriv(r)(t) for k in range(6)]
            for t in (0.0, 0.5)
            for r in range(3)
        ]
    )
)
_SHARE = np.eye(4)[[0, 1, 2, 3, 1, 2, 3]]
_JOIN = np.c_[np.zeros(3), np.eye(3), -np.eye(3)]


def basis(t):
    return (
        np.stack(
            [
                np.stack([Poly.basis(k).deriv(r)(t) for k in range(6)], axis=-1)
                for r in range(4)
            ]
        )
        @ _HERMITE
    )


def span_count(p):
    intervals = np.clip(np.ceil(1.2 / np.sqrt(p.mu)), 12, 120)
    return max(len(p.s) // 2, int(intervals))


@lru_cache(maxsize=8)
def collocation(count):
    B = basis(np.linspace(0, 0.5, count + 1))
    mat = np.zeros((4, 2 * (count + 1), 12))
    mat[:, : count + 1, :6] = B
    mat[:, count + 1 :, 6:] = B
    return mat


class Hermite:
    def __init__(self, p, mat=None):
        self.p = p
        if mat is not None:
            self.mat = mat
            return
        self.mat = collocation(span_count(p))

    def states(self, z):
        T = z[0]
        v, a, w, b = self.p.boundary
        return np.r_[0, T * v, T * T * a, z[1:], 1, T * w, T * T * b]

    def system(self, z):
        p = self.p
        T = z[0]
        if T.real <= 0:
            return None
        s, v, a, j = self.mat @ self.states(z)
        if v.real.min() < -1e-10 or s.real.min() < -1e-10 or s.real.max() > 1 + 1e-10:
            return None
        _, q, r, k, fourth = p.path.jets(s, 4)
        v, a, j = [y[:, None] for y in (v, a, j)]
        y = np.stack([q * v, r * v**2 + q * a, k * v**3 + 3 * r * v * a + q * j])
        powers = np.arange(1, 4)[:, None, None]
        y = y / T**powers
        lim = p.limits[:, None, :]
        slack = lim**2 - y**2
        if slack.real.min() <= 0:
            return None
        v0, a0, v1, a1 = p.boundary
        ds, dv, da, dj = np.concatenate(
            [
                (
                    self.mat[:, :, [1, 2, 10, 11]]
                    @ np.array([v0, 2 * T * a0, v1, 2 * T * a1])
                )[:, :, None],
                self.mat[:, :, 3:9],
            ],
            axis=2,
        )[:, :, None, :]
        q, r, k, fourth = [
            w[:, :, None]
            for w in (q, r * v, k * v**2 + r * a, fourth * v**3 + 3 * k * v * a + r * j)
        ]
        dy = (
            np.stack(
                [
                    r * ds + q * dv,
                    k * ds + 2 * r * dv + q * da,
                    fourth * ds + 3 * k * dv + 3 * r * da + q * dj,
                ]
            )
            / T ** powers[..., None]
        )
        dy[..., 0] -= powers * y / T
        grad = 2 * p.mu * np.einsum("ijk,ijkl->l", y / slack, dy)
        grad[0] += 1
        return T - p.mu * np.log(slack).sum(), grad

    def reduced(self, z):
        full = _SHARE @ z
        result = self.system(full)
        if result is None:
            return None
        H = complex_jacobian(lambda y: self.system(y)[1], full)
        return result[0], _SHARE.T @ result[1], _SHARE.T @ H @ _SHARE

    def profile(self, z):
        T = z[0]
        states = self.states(z)
        pieces = tuple(
            Poly(_HERMITE @ y / T ** np.arange(6)) for y in np.split(states, 2)
        )
        traj = Trajectory(np.array([0, T / 2, T]), pieces)
        s, v, a, j = collocation(len(self.p.s) // 2) @ states
        _, q, r, k = self.p.path.jets(s)
        jerk = (q * j[:, None] + 3 * r * (v * a)[:, None] + k * v[:, None] ** 3) / T**3
        sample = self.p.path.jets(pieces[0](0.37 * T), 0)[0]
        return JerkSolution(
            JerkStatus.Ok, T, (v / T) ** 2, a / T**2, jerk, traj, sample=sample
        )

    def solve(self, backward=True, shift=0.0):
        p = self.p
        _, q, r, k = p.path.jets(p.s)
        V, A, J = p.limits
        speed = 1.875 * abs(q)
        peak_acceleration = 10 / np.sqrt(3)
        acceleration = peak_acceleration * abs(q) + 1.875**2 * abs(r)
        jerk = 60 * abs(q) + 3 * 1.875 * peak_acceleration * abs(r) + 1.875**3 * abs(k)
        scale = max(
            np.max(speed / V),
            np.sqrt(np.max(acceleration / A)),
            np.cbrt(np.max(jerk / J)),
        )
        if scale == 0:
            return JerkSolution(JerkStatus.InsufficientAccuracy)
        z = np.array([1.2 * scale, 0.5, 1.875, 0.0])
        if self.system(_SHARE @ z) is None:
            return JerkSolution(JerkStatus.Unresolved)
        full = _SHARE @ newton(self.reduced, z, 1e-10 if p.mu < 0.001 else 2e-12)
        result = self.profile(full)
        if not backward:
            np.linalg.cholesky(self.reduced(full[:4])[2])
            return result
        params = p.parameters()
        H = complex_jacobian(lambda y: self.system(y)[1], full)
        np.linalg.cholesky(_SHARE.T @ H @ _SHARE)
        K = np.block([[H, _JOIN.T], [_JOIN, np.zeros((3, 3))]])

        def at(a):
            return Hermite(p.perturb(a), self.mat)

        mixed = complex_jacobian(
            lambda a: np.r_[at(a).system(full)[1], np.zeros(3)], params
        )
        sens = implicit(
            K,
            mixed,
            lambda y, a: at(a).profile(y[:7]).outputs(),
            np.r_[full, -self.system(full)[1][1:4]],
            params,
            shift,
        )
        return replace(result, sensitivities=sens)


def scalar(J=1.0, mu=0.1, frozen=False, shift=0.0):
    lo, hi = 0.0, (J**2 / 16) ** (1 / 3)
    for _ in range(70):
        x = (lo + hi) / 2
        D = J**2 - 16 * x**3
        if -(x**-1.5) - mu / x + 48 * mu * x**2 / D > 0:
            hi = x
        else:
            lo = x
    H = 1.5 * x**-2.5 + mu / x**2 + mu * (96 * x / D + (48 * x**2 / D) ** 2)
    if frozen:
        H += mu * 1.5 * J**2 / (x**2 * D)
    return x, 96 * mu * J * x**2 / D**2 / (H + shift)


def regular_joins(path):
    return all(
        abs(a.deriv(order)(t) - b.deriv(order)(t)) <= 1e-10
        for t, left, right in zip(path.breaks[1:-1], path.pieces, path.pieces[1:])
        for a, b in zip(left, right, strict=True)
        for order in range(3)
    )


@dataclass(frozen=True)
class DenseSolver:
    model: Literal["A", "B", "C->B", "D"]
    seed: float = 0.05
    shift: float = 0.0
    frozen: bool = False

    def solve(self, problem, backward=True):
        p = problem
        if (
            (p.mode == "continuous") != (self.model == "D")
            or p.rnea is not None
            or p.torque_limits is not None
        ):
            return JerkSolution(JerkStatus.Unresolved)
        if (
            p.mode not in ("continuous", "sampled")
            or self.model not in ("A", "B", "C->B", "D")
            or p.s.ndim != 1
            or len(p.s) < 3
            or not np.isfinite(p.parameters()).all()
            or not np.isfinite(p.mu)
            or p.mu <= 0
            or np.any(p.limits <= 0)
            or not np.isfinite(p.s).all()
            or not np.all(np.diff(p.s) > 0)
            or p.s[0] != 0
            or p.s[-1] != 1
        ):
            raise ValueError("invalid problem")
        v, a, w, b = p.boundary
        if p.stops and (
            tuple(sorted(set(p.stops))) != p.stops
            or p.stops[0] <= 0
            or p.stops[-1] >= len(p.s) - 1
        ):
            raise ValueError("invalid interior stops")
        if p.mode == "sampled" and (
            a
            or b
            or not regular_joins(p.path)
            or np.any(np.diff([0, *p.stops, len(p.s) - 1]) < 2)
        ):
            return JerkSolution(JerkStatus.Unresolved)
        _, q, r, _ = p.path.jets(np.array([0.0, 1.0]))
        speed = q * np.array([[v], [w]])
        accel = q * np.array([[a], [b]]) + r * np.array([[v * v], [w * w]])
        if (
            min(v, w) < 0
            or np.any(abs(speed) > p.v_lim)
            or (p.mode == "continuous" and np.any(abs(accel) > p.a_lim))
        ):
            return JerkSolution(JerkStatus.Infeasible)
        if len(p.path.pieces) == 1:
            for axis, A, J in zip(p.path.pieces[0], *p.limits[1:], strict=True):
                if np.array_equal(axis.coef, [0, 1]) and (
                    abs(v * v - w * w) > 2 * A
                    or (
                        p.mode == "continuous"
                        and any(
                            accel == 0
                            and end == 0
                            and 2 * start * np.sqrt(2 * start / J) / 3 > 1
                            for start, accel, end in ((v, a, w), (w, b, v))
                        )
                    )
                ):
                    return JerkSolution(JerkStatus.Infeasible)
        try:
            if self.model == "D":
                if (
                    p.stops
                    or len(p.s) % 2 == 0
                    or not np.array_equal(p.s, np.linspace(0, 1, len(p.s)))
                ):
                    return JerkSolution(JerkStatus.Unresolved)
                result = Hermite(p).solve(backward, self.shift)
                if result.feasible:
                    verify_continuous_jerk(
                        p.path,
                        result.traj,
                        p.v_lim,
                        p.a_lim,
                        p.j_lim,
                        boundary=p.boundary,
                    )
                return result
            return Sampled(p, self.model).solve(
                self.seed, backward, self.shift, self.frozen
            )
        except Violation:
            return JerkSolution(JerkStatus.Unresolved)
        except (np.linalg.LinAlgError, ArithmeticError):
            return JerkSolution(JerkStatus.InsufficientAccuracy)

    def batch(self, problems):
        return [self.solve(p) for p in problems]

    def batch_reduce(self, problems, weights):
        gradient = np.zeros(len(problems[0].parameters()))
        for lane, weight in zip(self.batch(problems), weights, strict=True):
            if lane.feasible:
                gradient += lane.sensitivities.vjp(weight)
        return gradient


def polynomial_jets(path, s, order=3):
    s = np.asarray(s)
    index = np.searchsorted(path.breaks[1:-1], s.real, side="right")
    jets = np.empty((order + 1, s.size, len(path.pieces[0])))
    for i, piece in enumerate(path.pieces):
        mask = index.ravel() == i
        for joint, axis in enumerate(piece):
            for r in range(order + 1):
                jets[r, mask, joint] = axis.deriv(r)(s.ravel()[mask])
    return jets.reshape((order + 1,) + s.shape + (-1,))


def independent_sampled(p, x, model, geometry=None):
    if any(p.boundary[1::2]):
        raise NotImplementedError("sampled endpoint accelerations")
    v = np.sqrt(x)
    h = np.diff(p.s)
    dt = 2 * h / (v[:-1] + v[1:])
    u = np.diff(x) / (2 * h)
    _, q, r, k = polynomial_jets(p.path, p.s) if geometry is None else geometry
    acc = [
        q[i] * u[:, None] + r[i] * x[i, None] for i in (slice(None, -1), slice(1, None))
    ]
    interior = np.delete(np.arange(1, len(x) - 1), np.array(p.stops, dtype=int) - 1)
    L = (
        q[1:-1] * np.diff(u)[:, None] * 2
        + 3 * r[1:-1] * (h[1:] * u[:-1] + h[:-1] * u[1:])[:, None]
    ) / (h[1:] + h[:-1])[:, None] + k[1:-1] * x[1:-1, None]
    jerk = v[1:-1, None] * L
    rows = [x[interior], (np.square(p.v_lim) - q * q * x[:, None]).ravel()]
    for a in acc:
        rows.extend([(p.a_lim - a).ravel(), (p.a_lim + a).ravel()])
    if model == "A":
        slope = np.max(np.abs(q[interior]) / p.v_lim, axis=1)
        if np.any(slope == 0):
            raise ArithmeticError("unbounded speed anchor")
        bound = p.j_lim * ((1.5 - 0.5 * x[interior] * slope**2) * slope)[:, None]
        rows.extend([(bound + sign * L[interior - 1]).ravel() for sign in (-1, 1)])
    else:
        rows.append((np.square(p.j_lim) - jerk[interior - 1] ** 2).ravel())
    return dt, u, jerk, np.concatenate(rows)


def external_minimum(p, model):
    from scipy.optimize import minimize
    from scipy.interpolate import BPoly, PPoly

    V, A, J = p.limits
    v0, a0, v1, a1 = p.boundary
    if model == "D":
        if p.stops:
            raise NotImplementedError("interior stops require more spans")
        initial = [4.0, 0.5, 1.875, 0.0]
        if p.controls is not None:
            path = BPoly(p.controls[:, None, :], [0, 1])
        else:
            degree = max(axis.degree() for piece in p.path.pieces for axis in piece)
            coefficients = np.zeros((degree + 1, len(p.path.pieces), len(V)))
            for i, piece in enumerate(p.path.pieces):
                for j, axis in enumerate(piece):
                    c = axis(Poly([p.path.breaks[i], 1])).coef
                    coefficients[-len(c) :, i, j] = c[::-1]
            path = PPoly(coefficients, p.path.breaks)

        def clock(z):
            T, s, v, a = z
            return BPoly.from_derivatives(
                [0, T / 2, T], [[0, v0, a0], [s, v / T, a / T**2], [1, v1, a1]]
            )

        def objective(z):
            T = z[0]
            if T <= 0:
                return 1e10
            time = clock(z)
            rows = []
            for i in (0, 1):
                span = BPoly(time.c[:, i : i + 1], time.x[i : i + 2])
                grid = np.linspace(*span.x, span_count(p) + 1)
                x, w, b, c = [span(grid, nu=r)[:, None] for r in range(4)]
                if w.min() < -1e-10 or x.min() < -1e-10 or x.max() > 1 + 1e-10:
                    return 1e10
                q, r, k = [path(x[:, 0], nu=n) for n in (1, 2, 3)]
                rows.extend(
                    [
                        (V**2 - (q * w) ** 2).ravel(),
                        (A**2 - (q * b + r * w * w) ** 2).ravel(),
                        (J**2 - (q * c + 3 * r * w * b + k * w**3) ** 2).ravel(),
                    ]
                )
            slack = np.concatenate(rows)
            return T - p.mu * np.log(slack).sum() if slack.min() > 0 else 1e10

        for _ in range(8):
            if objective(initial) < 1e10:
                break
            initial[0] *= 1.5
    else:
        if a0 or a1 or not regular_joins(p.path):
            raise NotImplementedError("sampled boundary or join")
        h = np.diff(p.s)
        fixed = np.array([0, *p.stops, len(h)])
        free = np.setdiff1d(np.arange(len(p.s)), fixed)
        base = np.zeros_like(p.s, dtype=float)
        base[[0, -1]] = v0**2, v1**2
        knots = p.s[fixed]
        grid = p.s[free]
        right = np.searchsorted(knots, grid)
        initial = np.interp(grid, knots, base[fixed]) + 0.8 * (
            grid - knots[right - 1]
        ) * (knots[right] - grid)
        _, q, r, k = polynomial_jets(p.path, p.s)
        if model == "A":
            envelope = np.min(
                np.divide(
                    V,
                    abs(q[free]),
                    out=np.full_like(q[free], np.inf),
                    where=q[free] != 0,
                ),
                axis=1,
            )
            if not np.isfinite(envelope).all():
                raise ArithmeticError("unbounded speed anchor")

        def profile(z):
            x = base.copy()
            x[free] = z
            return x

        def objective(z):
            if z.min() <= 0:
                return 1e10
            x = profile(z)
            speed = np.sqrt(x)
            u = np.diff(x) / (2 * h)
            rows = [z, (V**2 - (q * speed[:, None]) ** 2).ravel()]
            for offset in (0, 1):
                i = np.arange(len(h)) + offset
                acc = q[i] * u[:, None] + r[i] * x[i, None]
                rows.append((A**2 - acc**2).ravel())
            left = free - 1
            weight = h[left] / (h[left] + h[free])
            avg = u[left] + weight * (u[free] - u[left])
            slope = 2 * (u[free] - u[left]) / (h[left] + h[free])
            linear = (
                q[free] * slope[:, None]
                + 3 * r[free] * avg[:, None]
                + k[free] * z[:, None]
            )
            if model == "A":
                bound = (
                    J
                    * (3 - z[:, None] / envelope[:, None] ** 2)
                    / (2 * envelope[:, None])
                )
                rows.extend([(bound - linear).ravel(), (bound + linear).ravel()])
            else:
                rows.append((J**2 - z[:, None] * linear**2).ravel())
            slack = np.concatenate(rows)
            duration = np.sum(2 * h / (speed[:-1] + speed[1:]))
            return duration - p.mu * np.log(slack).sum() if slack.min() > 0 else 1e10

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        jac="3-point",
        options={"maxiter": 400, "ftol": 1e-13, "finite_diff_rel_step": 1e-6},
    )
    if not result.success or result.fun >= 1e10:
        raise ArithmeticError(result.message)
    if model == "D":
        time = clock(result.x)
        traj = Trajectory(
            time.x, tuple(Poly(c[::-1]) for c in PPoly.from_bernstein_basis(time).c.T)
        )
        verify_continuous_jerk(p.path, traj, V, A, J, boundary=p.boundary)
        return result.x[0]
    dt, _, jerk, slack = independent_sampled(p, profile(result.x), model)
    if slack.min() <= 0 or np.any(abs(jerk) > J):
        raise ArithmeticError("external sampled violation")
    return dt.sum()


def cubic_spline(breaks, controls):
    knots = (breaks[0],) * 3 + breaks + (breaks[-1],) * 3
    s = Poly([0, 1])
    pieces = []
    for i in range(3, len(knots) - 4):
        level = [[Poly([x]) for x in row] for row in controls[i - 3 : i + 1]]
        for r in range(1, 4):
            for j in range(3, r - 1, -1):
                lo, hi = knots[i - 3 + j], knots[i + 1 + j - r]
                alpha = (s - lo) / (hi - lo)
                level[j] = [
                    (1 - alpha) * a + alpha * b
                    for a, b in zip(level[j - 1], level[j], strict=True)
                ]
        pieces.append(tuple(level[3]))
    return Path(breaks, tuple(pieces))


def hard_quintic(V, A, J):
    times = np.array([1.875 / V, np.sqrt(10 / (np.sqrt(3) * A)), np.cbrt(60 / J)])
    T = times.max()
    if np.count_nonzero(T - times <= 16 * np.spacing(T)) > 1:
        return JerkStatus.InsufficientAccuracy, None
    i = times.argmax()
    return JerkStatus.Ok, -np.eye(3)[i] * T / ((i + 1) * [V, A, J][i])


def jump_penalty_mutant(n=12, mu=0.01, weight=1.0):
    grid = np.linspace(0, 1, n + 1)
    inner = np.eye(n + 1)[:, 1:-1]
    D = n * np.diff(inner, axis=0) / 2
    jumps = np.diff(D, axis=0)
    penalty = weight * jumps.T @ jumps

    def system(x):
        u = D @ x
        if x.min() <= 0 or abs(u).max() >= 1:
            return None
        v = np.sqrt(inner @ x)
        sums = v[:-1] + v[1:]
        dt = 2 / (n * sums)
        W = (inner[:-1] + inner[1:]) / (2 * np.sqrt(x))
        g = -W.T @ (dt / sums)
        H = W.T @ ((2 * dt / sums**2)[:, None] * W) - np.diag(g / (2 * x))
        value = (
            dt.sum()
            - mu * (np.log(x).sum() + np.log(1 - u * u).sum())
            + 0.5 * x @ penalty @ x
        )
        g += mu * (D.T @ (2 * u / (1 - u * u)) - 1 / x) + penalty @ x
        H += (
            mu * ((D.T * ((1 - u) ** -2 + (1 + u) ** -2)) @ D + np.diag(x**-2))
            + penalty
        )
        return value, g, H

    return inner @ newton(system, np.minimum(grid, 1 - grid)[1:-1])
