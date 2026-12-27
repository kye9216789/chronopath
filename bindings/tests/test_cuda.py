import ctypes as ct
import gc
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

import chronopath as cp

cuda = pytest.mark.skipif(not cp.has_cuda(), reason="requires CUDA and NVRTC")


def nvrtc_wheel(major):
    package = find_spec("nvidia")
    module = "cu13" if major == 13 else "cuda_nvrtc"
    if package:
        for root in package.submodule_search_locations or ():
            path = Path(root) / module / "lib" / f"libnvrtc.so.{major}"
            if path.is_file():
                return str(path)
    pytest.skip(f"requires NVRTC {major} wheel")


@cuda
@pytest.mark.parametrize(
    "resident,override,expected",
    [
        (None, "missing", None),
        (13, "missing", None),
        (13, 12, 12),
        (12, 13, 13),
        (12, "", 12),
    ],
)
def test_nvrtc_selection(resident, override, expected):
    path = (
        "/nonexistent/libnvrtc.so"
        if override == "missing"
        else (nvrtc_wheel(override) if override else "")
    )
    probe = """
import ctypes
from pathlib import Path
import sys

root, resident, expected = sys.argv[1:]
sys.path.insert(0, root)
if resident:
    ctypes.CDLL(resident, mode=ctypes.RTLD_LOCAL)
import chronopath as cp
import numpy as np

spec = cp.Problem((0, 0.5, 1), ("stop", "free", "stop"), ((0, False), (1, False)), 0.02, "cuda")
p = np.tile(np.array([1, 0, -1, 1], "f"), 2)
if expected:
    assert cp.has_cuda()
    spec.solve(p).require()
    maps = Path("/proc/self/maps").read_text()
    assert f"libnvrtc-builtins.so.{expected}." in maps
else:
    assert not cp.has_cuda()
    try:
        spec.solve(p)
    except RuntimeError as error:
        assert "CUDA unavailable" in str(error)
    else:
        raise AssertionError("invalid NVRTC override accepted")
    assert cp.stats()["cuda_solves"] == 0
assert cp.stats()["cpu_solves"] == 0
"""
    result = subprocess.run(
        [
            sys.executable,
            "-IB",
            "-c",
            probe,
            Path(cp.__file__).resolve().parents[1],
            nvrtc_wheel(resident) if resident else "",
            str(expected or ""),
        ],
        env={**os.environ, "CHRONOPATH_NVRTC_PATH": path},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    if expected is None:
        assert f"CHRONOPATH_NVRTC_PATH={path}" in result.stderr


def chain(n, graded=False, k=1):
    t = np.arange(n + 1) / n
    nodes = t * (0.65 + 0.35 * t) if graded else t
    kinds = ("stop",) + ("free",) * (n - 1) + ("stop",)
    stage = [[1, 0, -1, 1]] * k
    if graded:
        stage.append([0.4, 0.25, -1, 1])
    rows = tuple((i, j == k) for i in range(n) for j in range(len(stage)))
    spec = cp.Problem(nodes, kinds, rows, 0.02, "cuda")
    return spec, np.array(stage * n, "f").ravel()


def test_cuda_contract():
    spec, p = chain(2)
    with pytest.raises(TypeError):
        spec.prepare(p.astype(np.float16))
    with pytest.raises(ValueError):
        replace(spec, tolerance=1e-6)
    if not cp.has_cuda():
        with pytest.raises(RuntimeError, match="CUDA"):
            spec.solve(p)


@cuda
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("n", [2, 15, 17, 31, 33, 63, 65, 129, 154, 192, 256, 512])
def test_parity(n, graded):
    s, p = chain(n, graded)
    cpu = replace(s, backend="cpu")
    d = np.random.default_rng(30).uniform(-0.5, 0.5, p.size).astype("f")
    w = np.random.default_rng(31).uniform(-0.5, 0.5, s.outputs).astype("f")
    x, direction = p.astype(float), d.astype(float)
    gpu, ref = s.prepare(p), cpu.prepare(x)
    y, j, v = (r.require().astype(float) for r in (gpu.result, gpu.jvp(d), gpu.vjp(w)))
    h = 1e-4
    fd = (
        cpu.solve(x + h * direction).require() - cpu.solve(x - h * direction).require()
    ) / (2 * h)
    errors = [
        np.max(abs(a - b))
        for a, b in (
            (y, ref.result.require()),
            (j, ref.jvp(direction).require()),
            (v, ref.vjp(w.astype(float)).require()),
            (j, fd),
            (v @ direction, w @ fd),
        )
    ]
    print("parity", n, graded, *(float(e) for e in errors))
    assert np.all(np.array(errors) <= [1e-4, 3e-5, 1e-5, 3e-5, 5e-5])


@cuda
def test_scaled_rows():
    s, p = chain(2)
    scales = np.exp2(np.arange(-99, 81, dtype="f"))
    batch = np.tile(p, (len(scales), 1))
    batch[:, :4] *= scales[:, None]
    d = np.zeros_like(batch)
    d[:, 3] = scales
    w = np.zeros((len(scales), s.outputs), "f")
    w[:, -1] = 1
    gpu = s.prepare(batch)
    cpu = replace(s, backend="cpu", tolerance=1e-12).prepare(batch.astype(float))
    for a, b in [
        (gpu.result, cpu.result),
        (gpu.jvp(d), cpu.jvp(d.astype(float))),
        (gpu.vjp(w), cpu.vjp(w.astype(float))),
    ]:
        np.testing.assert_allclose(a.require(), b.require(), rtol=1e-5, atol=2**-149)


@cuda
def test_limit():
    spec, p = chain(16)
    state = replace(spec, mu=1e-6).prepare(p)
    assert state.result.status == ("PrecisionLimit",)
    assert np.isfinite(state.result.values).all()
    assert state.jvp(p).status == ("PrecisionLimit",)
    assert state.vjp(np.ones(spec.outputs, "f")).status == ("PrecisionLimit",)
    spec, p = chain(512)
    for target, flag in [(0.04, "Met"), (0.01, "BoundExceeded")]:
        r = spec.solve_budget(p, target=target)
        assert r.status == ("PrecisionLimit",)
        assert r.budget == (flag,)


@cuda
def test_concurrent_reuse():
    spec, p = chain(15)
    gc.collect()
    before = cp.stats()
    batch = np.tile(p, (3, 1))
    batch[1, 0] = np.nan
    state = spec.prepare(batch)
    assert state.result.status[::2] == ("Converged",) * 2
    assert np.isnan(state.result.values[1]).all()
    with pytest.raises(TypeError):
        state.jvp(batch.astype(float))

    def product(i):
        seed = np.full((3, spec.outputs if i % 2 else spec.inputs), i + 1, "f")
        result = (state.vjp if i % 2 else state.jvp)(seed)
        assert result.status[::2] == ("Ok",) * 2
        assert np.isnan(result.values[1]).all()
        return result.values.tobytes()

    expected = list(map(product, range(8)))
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(product, list(range(8)) * 4)) == expected * 4
    state = None
    gc.collect()
    after = cp.stats()
    assert after["live"] == before["live"]
    assert after["cuda_inits"] == 1
    assert after["cuda_solves"] - before["cuda_solves"] == 1
    assert after["cuda_products"] - before["cuda_products"] == 40
    assert after["cpu_solves"] == before["cpu_solves"]


@pytest.fixture(scope="module")
def launcher(tmp_path_factory):
    torch = pytest.importorskip("torch")
    torch.cuda.init()
    src = Path(__file__).resolve().parents[2] / "src" / "cuda"
    lib = tmp_path_factory.mktemp("cuda") / "bridge.so"
    subprocess.run(
        ["cc", "-O2", "-shared", "-fPIC", src / "bridge.c", "-ldl", "-o", lib],
        check=True,
    )
    bridge = ct.CDLL(str(lib))
    bridge.cpc_open.restype = ct.c_void_p
    name, size, created = ct.create_string_buffer(256), ct.c_uint64(), ct.c_int()
    engine = bridge.cpc_open(
        (src / "cost.cuh").read_bytes() + (src / "solver.cu").read_bytes(),
        name,
        ct.c_size_t(256),
        ct.byref(size),
        ct.byref(created),
    )
    assert engine and created.value == 1

    def launch(kernel, batch, *args):
        values = [
            (ct.c_uint32 * 4)(*arg)
            if isinstance(arg, tuple)
            else ct.c_void_p(arg.data_ptr())
            for arg in args
        ]
        ptrs = (ct.c_void_p * len(args))(*(ct.addressof(x) for x in values))
        stream = torch.cuda.current_stream().cuda_stream
        assert (
            bridge.cpc_launch(
                ct.c_void_p(engine), kernel, batch, ct.c_void_p(stream), ptrs
            )
            == 0
        )

    return torch, launch


@cuda
@pytest.mark.parametrize("k", [1, 2, 4, 5, 8, 16, 32, 64])
def test_recycled_cuda_buffers(launcher, k):
    torch, launch = launcher
    s, p = chain(2, k=k)
    b, n, m = 33, 3, 2 * k
    stride, width = 2 + 12 * n + 8 * m, 1 + 3 * n + 4 * m
    fwd = (b, n, stride, max(n + 4, k))
    rev = (b, n, stride, width)
    layout = [
        s.mu,
        s.inputs,
        0,
        -1,
        1,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        k,
        -1,
        0,
        0,
        0,
        m,
        *([0] * k),
        *([2] * k),
    ]
    loss = np.zeros(s.outputs, "f")
    loss[-1] = 1
    ref = replace(s, backend="cpu").prepare(p.astype(float))
    with torch.cuda.stream(torch.cuda.Stream()):
        meta = torch.tensor(layout, device="cuda", dtype=torch.float32)
        data = torch.tensor(np.tile(p, (b, 1)), device="cuda")
        data[1, 0] = float("nan")
        w = torch.tensor(np.tile(loss, (b, 1)), device="cuda")
        w[1].zero_()
        mask = torch.empty(b, device="cuda", dtype=torch.bool)
        state, result, y, io, grad = buffers = [
            data.new_empty((b, size))
            for size in (stride, fwd[-1], 2 * n, width, s.inputs)
        ]
        baseline = None
        for poison in [
            0,
            np.nan,
            np.inf,
            -np.inf,
            1e-5,
            1e5,
            np.uint32(0xDEADBEEF).view("f").item(),
        ]:
            for buf in buffers:
                buf.fill_(poison)
            if k > 4:
                launch(2, b, state, data, meta, fwd, result)
            else:
                launch(4 if k == 1 else 3, b, state, data, meta, fwd)
            launch(0, b, state, result, fwd)
            launch(5, b, y, mask, result, data, meta, fwd, state)
            assert mask.sum().item() == b - 1 and not mask[1]
            assert torch.isnan(y[1]).all() and not state[1].view(torch.int32).any()
            launch(6, b, io, w, mask, rev)
            launch(1, b, state, io, rev)
            launch(7, b, grad, io, mask, meta, rev)
            assert not grad[1].any()
            got = (y.cpu().numpy().tobytes(), grad.cpu().numpy().tobytes())
            if baseline is None:
                baseline = got
                np.testing.assert_allclose(y[0].cpu(), ref.result.require(), atol=1e-5)
                np.testing.assert_allclose(
                    grad[0].cpu(), ref.vjp(loss.astype(float)).require(), atol=1e-5
                )
            assert baseline == got


@cuda
@pytest.mark.parametrize(
    "spans,e,m,k,dv,dw,expected",
    [
        ((1, 1), 86, 80, -100, 0, 0, -4.993330252215962e-10),
        ((1, 4), 84, 80, -100, 0, 0, -9.986660504431924e-9),
        ((2**-49, 2**-49), 52, 50, 0, 50, 120, -0.002094354505019042),
    ],
)
def test_free_time_edges(spans, e, m, k, dv, dw, expected):
    def close(actual, reference):
        np.testing.assert_allclose(float(actual), reference, rtol=1e-5, atol=2**-149)

    spec = cp.Problem(
        (0, spans[0] / 2, sum(spans) / 2),
        ("stop", "free", "stop"),
        ((0, True), (1, False)),
        2.0**m,
        "cuda",
    )
    x, scale = 2.0**e, 2.0**k
    p = np.array([0, scale, x * scale / 2, 1.5 * x * scale, 0, 1, x / 2, 1.5 * x], "f")
    v = np.eye(8, dtype="f")[3] * 2.0**dv
    w = np.eye(6, dtype="f")[-1] * 2.0**dw
    close(spec.jvp(p, v).require()[-1], expected * 2.0 ** (dv - dw))
    close(spec.vjp(p, w).require()[3], expected)
    if e == 86:
        w[1], w[-1] = np.finfo("f").tiny, 16
        close(spec.vjp(p, w).require()[3], -3.640549251906271e-9)


def double_case(mu, graded):
    spec, row = chain(8, graded)
    spec = replace(spec, kinds=("fixed",) + ("free",) * 7 + ("fixed",), mu=mu)
    p = np.tile(np.r_[0.13, 0.21, row.astype(float)], (2, 1))
    p[1, 5::4] += 0.015
    rng = np.random.default_rng(61)
    d = rng.uniform(-0.1, 0.1, p.shape)
    w = rng.uniform(-1, 1, (2, spec.outputs))
    cpu = replace(spec, backend="cpu", tolerance=1e-10)
    ref = cpu.prepare(p)
    return (
        spec,
        p,
        d,
        w,
        (ref.result.require(), ref.jvp(d).require(), ref.vjp(w).require()),
    )


@cuda
@pytest.mark.parametrize("mu", [0.004, 0.001, 1e-6])
@pytest.mark.parametrize("graded", [False, True])
def test_double_prepared(mu, graded):
    spec, p, d, w, ref = double_case(mu, graded)
    prepared = spec.prepare(p)
    for fn, arg in [(prepared.jvp, d), (prepared.vjp, w)]:
        with pytest.raises(TypeError):
            fn(arg.astype("f"))
    y, j, v = (r.require() for r in (prepared.result, prepared.jvp(d), prepared.vjp(w)))
    for a, b in zip((y, j, v), ref):
        assert a.dtype == np.float64
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-8)
    assert prepared.result.diagnostics[0]["device_mu"] == mu
    cpu = replace(spec, backend="cpu", tolerance=1e-10)
    errors = []
    for h in (1e-4, 1e-5, 1e-6):
        fd = (cpu.solve(p + h * d).require() - cpu.solve(p - h * d).require()) / (2 * h)
        errors.append(
            (np.max(abs(j - fd)), np.max(abs((v * d).sum(1) - (w * fd).sum(1))))
        )
    print("double FD", mu, graded, errors)
    assert np.min(np.max(errors, axis=1)) < 1e-6
