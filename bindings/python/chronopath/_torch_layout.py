from collections import Counter
from functools import lru_cache

import numpy as np

from . import _native


def _single(spans, spec):
    head = spans.astype("f")
    tail = (spans - head).astype("f")
    remainder = (spans - head - tail).astype("f")
    mu = np.float32(spec.mu)
    tiny = np.finfo("f").tiny
    if (
        not np.isfinite(mu)
        or mu < tiny
        or not np.isfinite(head).all()
        or (head < tiny).any()
        or ((tail != 0) & (abs(tail) < tiny)).any()
        or ((remainder != 0) & (abs(remainder) < tiny)).any()
        or (spans - head - tail - remainder).any()
    ):
        raise ValueError("GPU grid and mu must have normal FP32 components")
    return mu, list(zip(head, tail, remainder)) + [(0, 0, 0)]


def cuda_row_settings(spec, max_rows):
    return max_rows | (int(spec.quadratic) << 16)


@lru_cache(maxsize=64)
def _topology(spec):
    counts = Counter(i for i, _ in spec.rows)
    stage = max(counts, key=counts.get, default=None)
    return counts[stage], stage


@lru_cache(maxsize=128)
def cuda_dimensions(spec, double, batch, mode, tensor=True):
    peak, stage = _topology(spec)
    scratch = 0
    if not tensor and not double and mode == 1:
        spans = 2 * np.diff(spec.nodes)
        inexact = spans != spans.astype("f")
        scratch = next(
            (2 * (j + 1) for j in reversed(range(len(spec.rows))) if inexact[spec.rows[j][0]]),
            0,
        )
    dims = batch, len(spec.nodes), len(spec.rows), spec.kinds.count("fixed"), peak, scratch
    result = _native.cuda_limits(double, tensor, mode, dims, spec.quadratic, stage)
    return dict(result, stage_peak_rows=peak, stage_peak_index=stage)


def cuda_workspace(spec, double, batch, mode):
    result = cuda_dimensions(spec, double, batch, mode)
    if "error" in result:
        raise ValueError(result["error"])
    return result["stride"], result["io_words"]


def layout_data(spec, double=False):
    spans = 2 * np.diff(spec.nodes)
    if double:
        tiny = np.finfo(np.float64).tiny
        if spec.mu < tiny or not np.isfinite(spans).all() or (spans < tiny).any():
            raise ValueError("CUDA grid and mu must have normal FP64 components")
        mu, parts = spec.mu, [(span,) for span in spans] + [(0,)]
    else:
        mu, parts = _single(spans, spec)
    fixed = spec.kinds.count("fixed")
    data = [mu, spec.inputs, fixed]
    index = begin = 0
    for i, kind in enumerate(spec.kinds):
        if kind == "fixed":
            index += 1
        while begin < len(spec.rows) and spec.rows[begin][0] < i:
            begin += 1
        data.extend(
            (index if kind == "fixed" else -int(kind == "stop"), *parts[i], begin)
        )
    data.extend(2 * i + right for i, right in spec.rows)
    return data, _topology(spec)[0]
