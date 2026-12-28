from importlib.util import find_spec

import numpy as np
import pytest

import chronopath as cp
import chronopath.toppra as ta
from chronopath.nurbs import DynamicNurbsPath
from chronopath.retime import _host
from chronopath.toppra.constraint import (
    JointAccelerationConstraint as A,
    JointVelocityConstraint as V,
)


def devices():
    for name in ("torch", "jax"):
        if not find_spec(name):
            continue
        for dtype in ("float32", "float64"):
            yield name, "cpu", dtype
            if cp.has_cuda():
                yield name, "cuda", dtype
        if name == "torch" and cp.has_metal():
            yield name, "mps", "float32"


@pytest.fixture(params=list(devices()), ids=lambda spec: "-".join(spec))
def tensor(request):
    name, device, dtype = request.param
    if name == "torch":
        import torch

        yield (
            lambda a: torch.tensor(a, device=device, dtype=getattr(torch, dtype)),
            device,
            dtype,
        )
    else:
        import jax

        target = jax.devices("gpu" if device == "cuda" else "cpu")[0]
        with jax.enable_x64(True), jax.default_device(target):
            yield lambda a: jax.numpy.asarray(a, dtype=dtype), device, dtype


def test_tensor_samples(tensor):
    array, _, _ = tensor
    s = array([0, 1])
    q = array([[0], [1]])
    paths = (
        ta.QuinticHermitePath(s, q, q * 0, q * 0),
        DynamicNurbsPath(
            array([0] * 6 + [1] * 6),
            5,
            array(np.linspace(0, 1, 6)[:, None]),
            array([1, 2, 1, 1, 2, 1]),
        ),
    )
    for path in paths:
        for limit, expected in ((5, "sampled"), (0.1, "violated")):
            report = cp.verify_between_nodes(
                path, ([0, 0.5, 1], [1, 1, 1]), [V([limit]), A([100])], samples=3
            )
            assert report.verdict == expected
            assert report.proven_stages == 0


def test_tensor_half_open(tensor):
    array, _, _ = tensor

    class Step(ta.AbstractGeometricPath):
        path_interval = array([0, 1])
        dof = 1

        def __call__(self, s, order=0):
            assert s.dtype == self.path_interval.dtype
            return (s >= 0.5) * 2.0 + s * 0

    report = cp.verify_between_nodes(Step(), ([0, 0.5, 1], [1, 1, 1]), [V([1])])
    assert [r.verdict for r in report.stages] == ["sampled", "violated"]


def test_tensor_clock(tensor):
    array, device, dtype = tensor
    path = ta.PiecewisePolynomialPath(array([0, 1]), array([[[1]], [[0]]]))
    if device == "cpu" and dtype == "float32":
        packed = array([1, 1, 1, 0, 0, 1])
        traj = ta.ParametrizeConstAccel(
            path, array([0, 0.5, 1]), packed[:3], packed=packed
        )
    else:
        backend = "metal" if device == "mps" else device
        r = cp.retime(
            path,
            [V([2]), A([3])],
            gridpoints=np.linspace(0, 1, 30) ** 1.5,
            mu=0.01,
            backend=backend,
        )
        assert r.status == "Ok", r.diagnostics
        assert cp.verify_between_nodes(path, r.profile, [V([4])]).verdict == "proven"
        traj = r.trajectory
    assert cp.verify_between_nodes(path, traj, [V([4])]).verdict == "proven"
    times = _host(traj.times).copy()
    times[1] = np.nextafter(times[1], np.array(np.inf, dtype=dtype))
    traj.times = array(times)
    with pytest.raises(ValueError, match="timing"):
        cp.verify_between_nodes(path, traj, [V([4])])
    packed = _host(traj.packed).copy()
    n = len(traj.s)

    def replay():
        edited = ta.ParametrizeConstAccel(
            path, traj.s, array(np.sqrt(packed[:n])), packed=array(packed)
        )
        return cp.verify_between_nodes(path, edited, [V([4])])

    if dtype == "float32":
        packed[-1] = np.nextafter(packed[-1], np.float32(np.inf))
        assert replay().verdict == "proven"
    packed[-1] *= 1.01
    with pytest.raises(ValueError, match="timing"):
        replay()


def test_jax_scan_total():
    jax = pytest.importorskip("jax")
    with jax.enable_x64(True):
        xp = jax.numpy
        s = xp.linspace(0, 1, 100)
        x = xp.full_like(s, 3.0)
        u = xp.zeros_like(s[:-1])
        dt = xp.diff(s) / xp.sqrt(x[:-1])
        total = xp.cumsum(dt)[-1]
        path = ta.PolynomialPath([0, 1])
        packed = xp.concatenate((x, u, total[None]))
        traj = ta.ParametrizeConstAccel(path, s, xp.sqrt(x), packed=packed)
        assert cp.verify_between_nodes(path, traj, [V([2])]).verdict == "proven"
