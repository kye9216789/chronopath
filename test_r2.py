"""R2 checks against forward/backward integration and exported-point arithmetic."""
from decimal import Decimal, localcontext
import unittest
import warnings

import numpy as np

import reference
from test_scales import decimal_root


def propagated(grid, a, cap, start, end):
    """Clip by forward acceleration, then enforce braking from the terminal speed."""
    steps = np.diff(grid)
    x = [start*start]
    for h in steps:
        x.append(min(cap*cap, x[-1]+2*a*h))
    x[-1] = end*end
    for i in reversed(range(len(steps))):
        x[i] = min(x[i], x[i+1]+2*a*steps[i])
    speeds = np.sqrt(x)
    return np.array(x), sum(steps/((speeds[1:]+speeds[:-1])/2))


class RoundTwo(unittest.TestCase):
    def test_asymmetric(self):
        cases = [([0, 1e-8, 2e-8, .5, 1], 0, 1),
                 ([0, 1e-8, 2e-8, .5, 1-2e-8, 1-1e-8, 1], 1, 0),
                 ([0, .5, 1-1e-10, 1], 1, 0),
                 ([0, 1e-16, .5, 1], 0, 1),
                 (np.r_[0, np.geomspace(1e-8, .5, 8), 1], 0, 1)]
        for i, (nodes, start, end) in enumerate(cases):
            for reverse in (False, True):
                for factor in (1., .125, 16.):
                    with self.subTest(case=i, reverse=reverse, factor=factor):
                        grid = np.asarray(nodes)*factor
                        v0, vn = start*factor, end*factor
                        if reverse:
                            grid, v0, vn = -grid[::-1], vn, v0
                        expected, time = propagated(grid, factor, 2*factor, v0, vn)
                        if i == 0:
                            self.assertAlmostEqual(time, 1.5, delta=1e-14)
                        x, t = reference.solve(grid, factor, 2*factor, v0, vn)
                        err = max(abs(x[1:-1]/expected[1:-1]-1))
                        excess = max(0., max(abs(np.diff(x))/(2*factor*np.diff(grid)))-1)
                        print("moving", i, int(reverse), factor, t, abs(t-time), err, excess)
                        self.assertEqual((x[0], x[-1]), (v0*v0, vn*vn))
                        self.assertLessEqual(max(err, excess, abs(t/time-1)), 1e-8)

    def test_primary(self):
        for a, v in [(1., .01), (1., 2.), (.01, .008)]:
            grid = np.linspace(0., 1., 21)
            x, t = reference.solve(grid, a, v, allow_fallback=False)
            expected, time = propagated(grid, a, v, 0., 0.)
            np.testing.assert_allclose(x, expected, rtol=1e-8, atol=0)
            self.assertAlmostEqual(t/time, 1., delta=1e-8)

    def test_range(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with self.assertRaises(ValueError):
                reference.solve([-1e308, 0., 1e308], 1e-308, 1.)
        self.assertEqual(reference.barrier(1, .001, np.int64(2)), reference.barrier(1, .001, 2))

    def test_rounding_edges(self):
        from barrier_checks import exported_bound
        for p, mu, k in [(.5, 7.9671135249850677e-18, 20), (1., 3.9309e-17, 1)]:
            info = reference.barrier_details(p, mu, k)
            self.assertEqual(info[:4], reference.barrier(p, mu, k))
            with localcontext() as ctx:
                ctx.prec = 90
                upper = Decimal(p)
                exact_slack = upper-decimal_root(p, mu, k)
                slack_error = abs(info.upper_slack/float(exact_slack)-1)
                self.assertLess(slack_error, 1e-13)
                gap, bound, ratio = exported_bound(info.z, p, mu, k)
                mixed = (5+k)*Decimal(mu)+upper*abs(Decimal(info.residual))
                self.assertTrue(0 < gap <= bound)
                if k == 20:
                    self.assertGreater(gap, mixed)
                retained = abs(info.residual)/info.residual_norm
                self.assertLess(retained, 1e-12)
                self.assertGreater(ratio, Decimal('.1'))
                print("rounding", p, mu, k, float(gap), float(mixed), float(bound),
                      retained, float(ratio), slack_error)
