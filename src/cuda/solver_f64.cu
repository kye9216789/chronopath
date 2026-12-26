struct Layout {
    unsigned batch, n, stride, rows;
};

enum Status { Unresolved, Feasible, Infeasible, BoundaryOnly };

struct Range {
    double lo, hi;

    __device__ bool restrict_by(double a, double b) {
        if (a > 0) hi = fmin(hi, __ddiv_ru(b, a));
        else if (a < 0) lo = fmax(lo, __ddiv_rd(b, a));
        else if (b < 0) return false;
        return lo <= hi;
    }

    __device__ double midpoint() const {
        return isinf(hi) ? lo + fmax(lo, 1.) : lo + (hi - lo) * .5;
    }
};

struct Plane {
    double left, right, limit;

    __device__ bool eliminate(const Plane &upper, Range &x) const {
        double a = __dsub_rd(__dmul_rd(left, upper.right), __dmul_ru(upper.left, right));
        double b = __dsub_ru(__dmul_ru(limit, upper.right), __dmul_rd(upper.limit, right));
        return !isfinite(a) || !isfinite(b) || x.restrict_by(a, b);
    }
};

__device__ bool project(Range &x, Range y, const Plane *planes, unsigned count) {
    Plane floor = {0, -1, -y.lo}, ceiling = {0, 1, y.hi};
    for (unsigned j = 0; j < count; ++j) {
        Plane p = planes[j];
        if (p.right == 0) {
            if (!x.restrict_by(p.left, p.limit)) return false;
        } else if (p.right > 0) {
            if (!floor.eliminate(p, x)) return false;
        } else {
            if (isfinite(y.hi) && !p.eliminate(ceiling, x)) return false;
            for (unsigned k = 0; k < count; ++k)
                if (planes[k].right > 0 && !p.eliminate(planes[k], x)) return false;
        }
    }
    return true;
}

__device__ bool pack(const double *row, double span, Plane *planes) {
    double a = row[0], b = row[1];
    double lo = __ddiv_rd(a, span), hi = __ddiv_ru(a, span);
    double l = row[4] ? 0 : b, r = row[4] ? b : 0;
    planes[0] = {__dsub_rd(l, hi), __dadd_rd(r, lo), row[3]};
    planes[1] = {__dsub_rd(lo, l), __dsub_rd(-r, hi), -row[2]};
    return isfinite(planes[0].left) && isfinite(planes[0].right)
        && isfinite(planes[1].left) && isfinite(planes[1].right);
}

__device__ bool certify(const double *row, double span, double x, double y, bool &strict) {
    double a = row[0], b = row[1], state = row[4] ? y : x;
    double dl = __ddiv_rd(__dsub_rd(y, x), span);
    double dh = __ddiv_ru(__dsub_ru(y, x), span);
    double lo = __dadd_rd(__dmul_rd(a, a < 0 ? dh : dl), __dmul_rd(b, state));
    double hi = __dadd_ru(__dmul_ru(a, a < 0 ? dl : dh), __dmul_ru(b, state));
    double value = a == 0 ? b * state : __fma_rn(a, (y - x) / span, b * state);
    strict &= row[2] < lo && hi < row[3] && row[2] < value && value < row[3];
    return row[2] <= lo && hi <= row[3] && row[2] <= value && value <= row[3];
}

__device__ Status sweep(double *data, double *x, Layout p) {
    const double *nodes = data, *rows = data + 3 * p.n;
    Range *ranges = (Range *)(data + 3 * p.n + 5 * p.rows);
    Plane *planes = (Plane *)(ranges + p.n);
    bool forced = false;
    for (unsigned i = p.n; i-- > 0;) {
        double fixed = nodes[3*i];
        Range range = fixed < 0 ? Range{0, __longlong_as_double(0x7ff0000000000000LL)}
                                : Range{fixed, fixed};
        if (i + 1 < p.n) {
            unsigned first = nodes[3*i+2], end = nodes[3*(i+1)+2];
            for (unsigned j = first; j < end; ++j)
                if (!pack(rows + 5*j, nodes[3*i+1], planes + 2*j)) return Unresolved;
            if (!project(range, ranges[i+1], planes + 2*first, 2*(end-first)))
                return Infeasible;
        }
        forced |= fixed < 0 && range.lo == range.hi;
        ranges[i] = range;
    }
    bool strict = true;
    for (unsigned i = 0; i < p.n; ++i) {
        Range range = ranges[i];
        if (i) {
            unsigned first = nodes[3*(i-1)+2], end = nodes[3*i+2];
            for (unsigned j = 2*first; j < 2*end; ++j) {
                Plane h = planes[j];
                double rhs = __dsub_ru(h.limit, __dmul_rd(h.left, x[i-1]));
                if (!range.restrict_by(h.right, rhs)) return Unresolved;
            }
        }
        if (i && nodes[3*(i-1)] >= 0 && nodes[3*i] < 0)
            forced |= range.lo == range.hi;
        x[i] = range.midpoint();
        if (!isfinite(x[i]) || x[i] < 0) return Unresolved;
        strict &= nodes[3*i] >= 0 || x[i] > 0;
        if (i) {
            double delta = x[i] - x[i-1];
            double u = delta / nodes[3*(i-1)+1];
            if (delta != 0 && (!isfinite(u) || fabs(u) < 0x1p-1022)) return Unresolved;
            unsigned first = nodes[3*(i-1)+2], end = nodes[3*i+2];
            for (unsigned j = first; j < end; ++j)
                if (!certify(rows + 5*j, nodes[3*(i-1)+1], x[i-1], x[i], strict))
                    return Unresolved;
        }
    }
    return forced ? BoundaryOnly : strict ? Feasible : Unresolved;
}

extern "C" __global__ void phase_one_f64(double *state, Layout p) {
    unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= p.batch) return;
    double *output = state + lane * (p.n + 1);
    double *data = state + p.batch * (p.n + 1) + lane * p.stride;
    output[0] = sweep(data, output + 1, p);
}
