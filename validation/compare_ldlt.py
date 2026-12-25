"""Dense LAPACK comparison of multiple RHS per Rust factor, float64."""
import subprocess
from io import StringIO

import numpy as np


def compare(label, diagonal, off):
    a = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
    n = len(a)
    exact = np.column_stack([np.ones(n), np.linspace(-1., 1., n),
                             np.cos(np.arange(n)), (-1.)**np.arange(n)])
    rhs = a @ exact
    lines = [diagonal, off, *rhs.T]
    payload = ''.join(' '.join(str(float(x)) for x in line)+'\n' for line in lines)
    out = subprocess.check_output(['target/debug/examples/ldlt'], text=True, input=payload)
    x = np.loadtxt(StringIO(out), ndmin=2).T
    dense = np.linalg.solve(a, rhs)
    norm = np.linalg.norm(a, np.inf)
    cond = np.linalg.cond(a, np.inf)
    residual = np.max(abs(a @ x-rhs), axis=0)
    scale = norm*np.max(abs(x), axis=0)+np.max(abs(rhs), axis=0)
    backward = np.max(residual/scale)
    error = np.max(abs(x-dense))
    true_error = np.max(abs(x-exact))
    print(label, n, *map(float, [cond, backward, error, true_error]))
    assert x.shape == exact.shape and np.isfinite(x).all()
    assert backward < 10*np.finfo(float).eps
    assert max(error, true_error) <= 10*np.finfo(float).eps*cond


if __name__ == "__main__":
    for n in [2, 9, 64, 128]:
        compare('poisson', np.full(n, 2.), -np.ones(n-1))
    rng = np.random.default_rng(712)
    off = rng.uniform(-1., 1., 30)
    diag = np.r_[abs(off), 0.] + np.r_[0., abs(off)] + .5
    for s in [1e-200, 1., 1e200]:
        compare(f'scale_{s}', diag*s, off*s)
    for power in [12, 24, 36, 44]:
        compare(f'near_{power}', np.array([1., 1.+2.**-power]), np.ones(1))
