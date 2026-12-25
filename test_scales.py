"""Independent checks for the Helium R1 cases."""
from decimal import Decimal, localcontext
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from barrier_checks import exported_bound

from reference import barrier_details, barrier, continuous, duration, solve


def decimal_root(p, mu, copies):
    # Monotone bisection on the original squared speed, not the float solver.
    with localcontext() as ctx:
        ctx.prec = 85
        p, mu = Decimal(p), Decimal(mu)
        lo, hi = Decimal(0), min(p, Decimal(1))
        for _ in range(240):
            z = (lo + hi)/2
            slope = mu*(copies/(p-z) + 4*z/(1-z*z) - 1/z) - 1/(z*z.sqrt())
            if slope > 0:
                hi = z
            else:
                lo = z
        return z


def decimal_reference(p, mu, copies):
    with localcontext() as ctx:
        ctx.prec = 85
        p = Decimal(p)
        step = min(p, Decimal(1))*Decimal('1e-25')
        z = decimal_root(p, mu, copies)
        dz = (decimal_root(p+step, mu, copies)-decimal_root(p-step, mu, copies))/(2*step)
        return float(z), float(dz)


class ScaleTests(unittest.TestCase):
    def test_scaled_grid(self):
        cases = [(np.linspace(0, 100, 11), a, a) for a in (1e3, 5e3, 1e4, 1e5)]
        cases.extend([(np.linspace(0, 1e-4, 5), 1e-4, 1e-4),
                      (np.linspace(0, 1, 11), 1., .001),
                      (np.array([0, 1e-6, 1, 1+1e-6]), 1., 1.),
                      (np.array([0, 1e-10, 1, 2]), 1., 1.)])
        for grid, a, v in cases:
            with self.subTest(grid=grid, a=a, v=v):
                x, t = solve(grid, a, v)
                expected = np.minimum(v*v, 2*a*np.minimum(grid, grid[-1]-grid))
                speeds = np.sqrt(expected)
                exact = sum(np.diff(grid)/(.5*speeds[:-1]+.5*speeds[1:]))
                print('scaled', grid[-1], min(np.diff(grid)), a, v, t, exact,
                      max(abs(x[1:-1]/expected[1:-1]-1)))
                np.testing.assert_allclose(x, expected, atol=0, rtol=1e-8)
                self.assertAlmostEqual(t/exact, 1., delta=1e-8)

    def test_false_success(self):
        # Feasible, positive, and strictly slower than the attainable optimum.
        fake = SimpleNamespace(success=True, fun=2., x=np.array([.25]), message="ok")
        with patch("reference.minimize", return_value=fake), self.assertRaises(RuntimeError):
            solve([0, .5, 1], 1, 1)

    def test_continuous(self):
        self.assertAlmostEqual(continuous(1e-300, 1e-200, 1e-200)/2e-50, 1.)
        self.assertEqual(continuous(1, 1, 1e200), 2.)

    def test_extreme_barrier(self):
        for p, mu, k in [(1., 1e-17, 1), (1e-12, 1e-10, 1),
                         (1.2, 1e-14, 1), (1., 1e155, 1), (.8, .001, 2)]:
            with self.subTest(p=p, mu=mu):
                expected, derivative = decimal_reference(p, mu, k)
                upper = min(1., p)
                if expected == upper:
                    with self.assertRaises(ValueError):
                        barrier(p, mu, k)
                    continue
                z, dz, r, h, _, scale = barrier_details(p, mu, k)
                print('stress', p, mu, k, abs(z/expected-1), abs(dz/derivative-1), abs(r)/scale)
                self.assertTrue(0 < z < upper and np.isfinite(h))
                self.assertLess(abs(z/expected-1), 1e-13)
                self.assertLess(abs(dz/derivative-1), 1e-9)
                self.assertLess(abs(r)/scale, 1e-10)
                gap, bound, _ = exported_bound(z, p, mu, k)
                self.assertTrue(0 <= gap <= bound)

    def test_invalid(self):
        for func, args in [(solve, ([0, 1], 1, 1, 1e-165, 1)),
                           (solve, ([0, 1], 1, 1e200, 1e200, 1e200)),
                           (solve, ([0, True], 1, 1, 1)), (solve, ([0, 1], 1, 1, True)),
                           (continuous, (True, 1, 1)), (barrier, (1, 1, True)),
                           (duration, ([-1, 1], [1])), (duration, ([1, 1], [0])),
                           (duration, ([1, np.inf], [1])), (duration, ([0, 1], [1, 1])),
                           (duration, ([1, True], [1]))]:
            with self.subTest(func=func, args=args), self.assertRaises(ValueError):
                func(*args)
