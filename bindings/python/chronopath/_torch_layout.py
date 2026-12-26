from collections import Counter

import numpy as np


def layout_data(spec):
    spans = 2 * np.diff(spec.nodes)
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
    fixed = spec.kinds.count("fixed")
    data = [mu, spec.inputs, fixed]
    index = begin = 0
    for i, kind in enumerate(spec.kinds):
        if kind == "fixed":
            index += 1
        while begin < len(spec.rows) and spec.rows[begin][0] < i:
            begin += 1
        span = (head[i], tail[i], remainder[i]) if i < len(spans) else (0, 0, 0)
        data.extend((index if kind == "fixed" else -int(kind == "stop"), *span, begin))
    data.extend(2 * i + right for i, right in spec.rows)
    counts = Counter(i for i, _ in spec.rows)
    return data, max(counts.values(), default=0)
