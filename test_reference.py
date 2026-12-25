import unittest
import numpy as np

from barrier_checks import exported_bound
from reference import solve, continuous, barrier


class Reference(unittest.TestCase):
    def test_grid(self):
        for speed in (.8, .999, 1., 1.001, 1.2):
            for n in (7, 10, 25, 50):
                grid = np.linspace(0., 1., n+1)
                x, t = solve(grid, 1., speed)
                expected = np.minimum(np.minimum(2*grid, 2*(1-grid)), speed**2)
                v = np.sqrt(expected)
                exact = sum(2/n/(a+b) for a, b in zip(v, v[1:]))
                gap = t - continuous(1., 1., speed)
                a_error = max(0., max(abs(np.diff(x)/(2*np.diff(grid))))-1)
                v_error = max(0., max(np.sqrt(x))-speed)
                error = max(abs(x-expected))
                print("grid", speed, n, error, abs(t-exact), gap, a_error, v_error)
                self.assertLess(error, 1e-8)
                self.assertLess(abs(t-exact), 1e-8)
                self.assertLess(max(a_error, v_error), 1e-8)
                switch = min(.5, speed**2/2)
                if np.any(abs(grid-switch) < 1e-14):
                    self.assertLess(abs(gap), 1e-8)
                else:
                    self.assertGreater(gap, 1e-8)

    def test_barrier(self):
        for p in (.8, 1., 1.2):
            for mu in (.01, .001, .0001, .00001):
                z, dz, r, h = barrier(p, mu)
                gap = 2/np.sqrt(z)-2/np.sqrt(min(p, 1.))
                errors = []
                for step in (1e-6, 1e-7, 1e-8):
                    fd = (barrier(p+step, mu)[0]-barrier(p-step, mu)[0])/(2*step)
                    errors.append(abs(fd-dz))
                slack = min(z, p-z, 1-z)
                bias = None if p == 1 else abs(dz-float(p < 1))
                print("barrier", p, mu, gap, slack, abs(r), h, dz, bias, *errors)
                self.assertGreater(slack, 0)
                self.assertLess(abs(r), 1e-9)
                exact_gap, bound, _ = exported_bound(z, p, mu)
                self.assertTrue(0 <= exact_gap <= bound)
                self.assertLess(max(errors[-2:]), 2e-6)
        self.assertAlmostEqual(barrier(1., 1e-5)[1], 1/3, delta=2e-5)
        self.assertAlmostEqual(barrier(1., 1e-5, 2)[1], .5, delta=4e-5)

    def test_boundaries(self):
        for args in [([0, 1], 1, 1), ([0, .1, .2], 1, 1, 0, 1),
                     ([0, 0, 1], 1, 1), ([0, np.nan, 1], 1, 1),
                     ([0, .5, 1], 0, 1), ([0, 1], 1, np.inf)]:
            with self.assertRaises(ValueError):
                solve(*args)
        x, t = solve([0, .25, 1], 1, 2, 1, 0)
        np.testing.assert_allclose(x, [1, 1.5, 0], atol=1e-9, rtol=0)
        self.assertAlmostEqual(t, 2*np.sqrt(1.5)-1)
