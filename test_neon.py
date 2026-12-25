"""Neon R1 regressions, including a direct high-precision objective oracle."""
from decimal import Decimal, localcontext
import unittest

import numpy as np

from barrier_checks import exported_bound

from reference import barrier_details, barrier, continuous, duration, solve
from test_scales import decimal_reference, decimal_root


def minimize_barrier(p, mu, k):
    """Golden-section minimization of B without its stationarity equation."""
    lo, hi = Decimal(0), min(Decimal(1), p)
    ratio = (Decimal(5).sqrt()-1)/2

    def objective(x):
        product = x*(p-x)**k*(1-x*x)**2
        return 2/x.sqrt()-mu*product.ln()

    a, b = hi-ratio*hi, ratio*hi
    fa, fb = objective(a), objective(b)
    for _ in range(145):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi-ratio*(hi-lo)
            fa = objective(a)
        else:
            lo, a, fa = a, b, fb
            b = lo+ratio*(hi-lo)
            fb = objective(b)
    return (lo+hi)/2


class Neon(unittest.TestCase):
    def test_profiles(self):
        cases = [(np.linspace(0, length, 21), a, v, 0.)
                 for length, a, v in [(1, 1, .01), (.01, .01, .008),
                                      (1, .001, 1), (1e4, 1e4, 8e3),
                                      (.1, .1, .05), (1, .01, 1)]]
        cases.extend((np.array([0, .5-e, .5, .5+e, 1]), 1., 1., 0.)
                     for e in (1e-5, 1e-6, 1e-7, 1e-8))
        cases.append((np.linspace(0, 1, 11), 1., 1., 1e-9))
        for grid, a, v, start in cases:
            with self.subTest(a=a, v=v, grid=grid):
                x, t = solve(grid, a, v, start)
                expected = np.minimum(v*v, np.minimum(start**2+2*a*grid, 2*a*(grid[-1]-grid)))
                speeds = np.sqrt(expected)
                exact = sum(np.diff(grid)/((speeds[:-1]+speeds[1:])/2))
                err = max(abs(x[1:-1]/expected[1:-1]-1))
                excess = max(0., max(abs(np.diff(x))/(2*a*np.diff(grid)))-1)
                print('neon', grid[-1], min(np.diff(grid)), a, v, start, t, abs(t-exact), err, excess)
                self.assertEqual(x[0], start**2)
                self.assertEqual(x[-1], 0.)
                self.assertLess(max(err, excess, abs(t/exact-1)), 1e-8)

    def test_both_switches(self):
        for nodes in ([.125, .875], [.125], [.875], []):
            grid = sorted([0, .5, 1, *nodes])
            _, t = solve(grid, 1, .5)
            if len(nodes) == 2:
                self.assertAlmostEqual(t, 2.5, delta=1e-12)
            else:
                self.assertGreater(t, 2.5+1e-6)

    def test_direct_objective(self):
        with localcontext() as ctx:
            ctx.prec = 75
            step = Decimal('1e-13')
            for p in (.8, 1., 1.2):
                for k in (1, 2):
                    mu = .001
                    ref = [minimize_barrier(Decimal(p)+i*step, Decimal(mu), k)
                           for i in (-1, 0, 1)]
                    dz_ref = float((ref[2]-ref[0])/(2*step))
                    dt_ref = float((1/ref[2].sqrt()-1/ref[0].sqrt())/step)
                    z, dz, r, _ = barrier(p, mu, k)
                    dt = -dz/z**1.5
                    errors = abs(z-float(ref[1])), abs(dz-dz_ref), abs(dt-dt_ref)
                    print('objective', p, mu, k, *errors)
                    self.assertLess(max(errors), 1e-11)
                    gap, bound, _ = exported_bound(z, p, mu, k)
                    self.assertTrue(0 <= gap <= bound)

    def test_near_cap(self):
        for p, mu in [(1e-8, 1e-10), (1e-4, 1e-8), (1., 1e-16)]:
            z, dz, r, h, _, norm = barrier_details(p, mu)
            expected, derivative = decimal_reference(p, mu, 1)
            with localcontext() as ctx:
                ctx.prec = 85
                q = decimal_root(p, mu, 1)
                # Second derivative of the combined log(1-z²) term.
                bound = 1/q**2 + 1/(Decimal(p)-q)**2 + 4*(1+q*q)/(1-q*q)**2
                h_ref = Decimal('1.5')/(q*q*q.sqrt()) + Decimal(mu)*bound
                h_error = abs(h/float(h_ref)-1)
            # Evaluate at the exported float, separately from retained slack.
            gap, bound, ratio = exported_bound(z, p, mu)
            self.assertTrue(0 <= gap <= bound)
            rounded = float(ratio)
            print('near', p, mu, abs(z/expected-1), abs(dz/derivative-1),
                  abs(r)/norm, rounded, h_error)
            self.assertLess(abs(z/expected-1), 1e-14)
            self.assertLess(abs(dz/derivative-1), 1e-12)
            self.assertLess(abs(r)/norm, 1e-12)
            self.assertGreater(rounded, 1e-10)
            self.assertLess(h_error, 1e-12)
            self.assertTrue(np.isfinite(h) and h > 0)

    def test_domains(self):
        for p, mu in [(1., 1e-17), (1., 1e308), (1e308, 1e-5), (1e-210, 1e-10),
                      (True, 1), (0, 1), (1, -1), (1, np.nan), (np.inf, 1)]:
            with self.assertRaises(ValueError):
                barrier(p, mu)
        for k in (0, -1, True, .5):
            with self.assertRaises(ValueError):
                barrier(1, .001, k)
        for arg in (0, -1, np.inf, np.nan, True):
            with self.assertRaises(ValueError):
                continuous(1, arg, 1)
        with self.assertRaises(ValueError):
            solve([0, .5, 1], True, True)
        with self.assertRaises(ValueError):
            duration([1, 1], [-1])
        for length, a, v, time in [(1e-250, 1e-200, 1e-200, 2e-25),
                                    (1e250, 1e200, 1e200, 1e50), (1., 1., 1e200, 2.)]:
            self.assertAlmostEqual(continuous(length, a, v)/time, 1., delta=1e-14)
