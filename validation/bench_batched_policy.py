from collections import Counter
import ctypes as C
from hashlib import sha256
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import runpy
from time import perf_counter
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

import torch
import chronopath as cp

HERE = Path(__file__).resolve().parent
workflow = runpy.run_path(str(HERE / "bench_cuda_workflow.py"))
Driver = workflow["Driver"]
counters = workflow["counters"]
callback_counts = workflow["callback_counts"]
smooth_graph_nodes = workflow["smooth_graph_nodes"]
policy = runpy.run_path(str(HERE.parent / "examples/batched_policy.py"))


class CopyEndpoint(C.Structure):
    _fields_ = [
        ("offsets_and_lod", C.c_size_t * 4),
        ("memory_type", C.c_int),
        ("host", C.c_void_p),
        ("device", C.c_uint64),
        ("array", C.c_void_p),
        ("reserved", C.c_void_p),
        ("pitch", C.c_size_t),
        ("height", C.c_size_t),
    ]


class Memcpy3D(C.Structure):
    _fields_ = [
        ("src", CopyEndpoint),
        ("dst", CopyEndpoint),
        ("extent", C.c_size_t * 3),
    ]


def graph_nodes(graph):
    try:
        return smooth_graph_nodes(graph)
    except RuntimeError as exc:
        if not str(exc).startswith("Unexpected graph nodes"):
            raise
    cuda = C.CDLL("libcuda.so.1")
    raw = C.c_void_p(graph.raw_cuda_graph())
    size = C.c_size_t()
    Driver.check(cuda.cuGraphGetNodes(raw, None, C.byref(size)))
    nodes = (C.c_void_p * size.value)()
    Driver.check(cuda.cuGraphGetNodes(raw, nodes, C.byref(size)))
    kinds = Counter()
    for address in nodes:
        node, kind = C.c_void_p(address), C.c_int()
        Driver.check(cuda.cuGraphNodeGetType(node, C.byref(kind)))
        kinds[kind.value] += 1
        if kind.value == 1:
            copy = Memcpy3D()
            Driver.check(cuda.cuGraphMemcpyNodeGetParams(node, C.byref(copy)))
            if (copy.src.memory_type, copy.dst.memory_type) != (2, 2):
                raise RuntimeError("Expected a device-to-device graph copy")
    if not kinds[0] or set(kinds) - {0, 1, 2, 5}:
        raise RuntimeError(f"Unexpected graph nodes {kinds}")
    return dict(kinds)


def check_replay(state):
    _, obs, w, _ = state
    references = [policy["eager"](device, len(obs)) for device in ("cuda", "cpu")]
    with torch.no_grad():
        for _, _, weights, _ in references:
            weights.copy_(w)
    norms = []
    baseline = obs.clone()
    for scale in (1.0, 0.94, 1.05, 1.0):
        inputs = baseline * scale
        for step, features, weights, healthy in (state, *references):
            features.copy_(inputs)
            loss, mask, grad = step()
            if not (
                healthy and mask.all() and grad.isfinite().all() and grad.norm() > 0
            ):
                raise RuntimeError(f"Invalid replay at observation scale {scale}")
            values = (loss, mask, grad, weights.detach())
            if step is state[0]:
                actual = tuple(t.cpu() for t in values)
                norms.append(grad.norm().item())
            else:
                for got, expected in zip(actual, values, strict=True):
                    torch.testing.assert_close(
                        got, expected.cpu(), atol=1e-10, rtol=1e-8
                    )
    return norms


def wheel_hash():
    source = json.loads(distribution("chronopath").read_text("direct_url.json") or "{}")
    path = Path(unquote(urlsplit(source.get("url", "")).path))
    if not path.is_file() or path.suffix != ".whl":
        raise RuntimeError("Install from a local wheel and retain it for hashing")
    native = Path(cp._native.__file__)
    with ZipFile(path) as archive:
        if archive.read("chronopath/" + native.name) != native.read_bytes():
            raise RuntimeError("Loaded extension differs from wheel")
    return sha256(path.read_bytes()).hexdigest()


def main():
    if not (torch.cuda.is_available() and cp.has_cuda()):
        raise RuntimeError("CUDA PyTorch and a CUDA ChronoPath wheel are required")
    driver = Driver("cu13/lib/libcupti.so.13")
    nodes = {}
    torch.cuda.reset_peak_memory_stats()
    try:
        state = policy["prepare"](
            "cuda", inspect_graph=lambda g: nodes.update(graph_nodes(g))
        )
        replay, obs, w, healthy = state
        replay()
        torch.cuda.synchronize()
        with driver.trace() as events:
            for _ in range(20):
                replay()
        torch.cuda.synchronize()
        stats = counters(events, require_no_alloc=True)
        callbacks = callback_counts(events, driver.trailing_callbacks)
        launches = sum(v for k, v in events.items() if k.startswith("cuGraphLaunch"))
        if any(callbacks) or launches != 20:
            raise RuntimeError(f"Unexpected replay trace {events}")
    finally:
        driver.close()
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(20):
        loss, mask, grad = replay()
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    if not healthy or not mask.all():
        raise RuntimeError("Policy update failed")
    norms = check_replay(state)
    version = C.c_int()
    Driver.check(C.CDLL("libcuda.so.1").cuDriverGetVersion(C.byref(version)))
    major, minor = C.c_int(), C.c_int()
    nvrtc = C.CDLL(os.environ.get("CHRONOPATH_NVRTC_PATH", "libnvrtc.so.13"))
    Driver.check(nvrtc.nvrtcVersion(C.byref(major), C.byref(minor)))
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                driver_api=version.value,
                torch=torch.__version__,
                nvrtc=[major.value, minor.value],
                wheel_sha256=wheel_hash(),
                dtype=str(w.dtype),
                B=len(obs),
                K=17,
                M=329,
                failures=0,
                gradient_norms=norms,
                graph_nodes=nodes,
                callbacks=callbacks,
                launches=launches,
                **stats,
                peak_allocated=allocated,
                peak_reserved=reserved,
                ms_per_update=elapsed * 1000 / 20,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
