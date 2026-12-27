from collections import Counter

import numpy as np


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


def cuda_stride(spec, double):
    n, m = len(spec.nodes), len(spec.rows)
    base = 2 + 18 * n + 11 * m if double else 2 + 12 * n + 8 * m
    return base + (1 + (11 if double else 8) * n if spec.quadratic else 0)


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
    counts = Counter(i for i, _ in spec.rows)
    return data, max(counts.values(), default=0)
