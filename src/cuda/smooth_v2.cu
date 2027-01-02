#define D __device__
#define FN __device__ __noinline__
#define TRY(expr)                                                                                  \
    do {                                                                                           \
        int code = (expr);                                                                         \
        if (code)                                                                                  \
            return code;                                                                           \
    } while (0)
#define INF __longlong_as_double(0x7ff0000000000000LL)
constexpr double eps = 0x1p-52;
enum Status { Ok, Invalid, Infeasible, Boundary, Unbounded, Unresolved, NonConverged, Failure };
struct Range {
    double lo, hi;
    D bool pinned() const { return lo == hi; }
};
D Range all() {
    return {-INF, INF};
}
D double mid(double a, double b) {
    if (fabs(a) <= 0x1.fffffffffffffp1022 && fabs(b) <= 0x1.fffffffffffffp1022)
        return (a + b) * .5;
    if (fabs(a) < 0x1p-1021)
        return a + b * .5;
    if (fabs(b) < 0x1p-1021)
        return a * .5 + b;
    return a * .5 + b * .5;
}
D double middle(Range r) {
    if (isfinite(r.lo))
        return isfinite(r.hi) ? mid(r.lo, r.hi) : r.lo + fmax(1., fabs(r.lo));
    return isfinite(r.hi) ? r.hi - fmax(1., fabs(r.hi)) : 0.;
}
D int checked(Range r) {
    if (r.lo <= r.hi)
        return Ok;
    return nextafter(r.lo, -INF) <= nextafter(r.hi, INF) ||
                   r.lo - r.hi <= 16 * eps * fmax(fabs(r.lo), fabs(r.hi))
               ? Unresolved
               : Infeasible;
}
D double det(double a, double b, double c, double d) {
    double p = a * b;
    return fma(-c, d, p) + fma(a, b, -p);
}
D double normPair(double x, double y) {
    double large = fmax(fabs(x), fabs(y)), small = fmin(fabs(x), fabs(y));
    if (isfinite(x) && isfinite(y) && small <= 0x1p-27 * large)
        return large;
    return hypot(x, y);
}
struct Vec {
    double a, b, c;
    D double operator[](int i) const { return i == 0 ? a : i == 1 ? b : c; }
    D Vec flip(bool rev = true) const { return rev ? Vec{b, a, c} : *this; }
    D Vec operator-() const { return {-a, -b, -c}; }
    D bool operator==(Vec v) const { return a == v.a && b == v.b && c == v.c; }
    D double peak() const { return fmax(fabs(a), fmax(fabs(b), fabs(c))); }
    D bool finite() const { return isfinite(a) && isfinite(b) && isfinite(c); }
    D double value(double x, double y) const { return fma(a, x, fma(b, y, c)); }
    D bool parallel(Vec v, int i) const {
        for (int j = 0; j < 3; j++)
            if (det((*this)[i], v[j], (*this)[j], v[i]) != 0)
                return false;
        return true;
    }
};
D Vec cut(Vec a, Vec b) {
    return {det(a.b, b.a, b.b, a.a), 0, det(a.b, b.c, b.b, a.c)};
}
struct Partial {
    Vec v;
    int slot, row;
};
struct Face {
    Face *next;
    Vec t, raw, *z, *rawZ;
    Partial *part;
    double h;
    int side, count, np;
    bool soc, equality;
    D Vec map(Vec v) const {
        if (side == 3)
            return v.flip();
        if (side == 2)
            return {0, v.b, v.c};
        double a = v.a / h;
        return {-a + (side == 0 ? v.b : 0), a + (side == 1 ? v.b : 0), v.c};
    }
    D Vec plane(int j = -1) const {
        Vec v = j < 0 ? raw : rawZ[j];
        if (side < 2 && v.a != 0) {
            Vec u = {-v.a, v.a, v.c * h};
            if (side == 0)
                u.a = fma(v.b, h, u.a);
            else
                u.b = fma(v.b, h, u.b);
            if (u.finite() && (v.c == 0 || u.c != 0))
                return u;
        }
        return j < 0 ? t : z[j];
    }
    D double eval(int j, double x, double y) const {
        if (side >= 2)
            return (j < 0 ? t : z[j]).value(x, y);
        Vec v = j < 0 ? raw : rawZ[j];
        return fma(v.a, (y - x) / h, v.b * (side == 0 ? x : y)) + v.c;
    }
    D double norm(double x, double y) const {
        double s = 0;
        for (int j = 0; j < count; j++)
            s = normPair(s, eval(j, x, y));
        return s;
    }
};
struct List {
    Face *head, *tail;
    D void append(Face *f) {
        if (tail)
            tail->next = f;
        else
            head = f;
        tail = f;
        f->next = nullptr;
    }
};
struct Plane {
    Vec t, orig;
    int side;
    D bool pair(const Plane &o, Vec &a, Vec &b) const {
        if (side < 0 || side != o.side || (orig.b == 0) != (o.orig.b == 0))
            return false;
        a = orig.flip(orig.b == 0);
        b = o.orig.flip(orig.b == 0);
        return true;
    }
    D int eliminate(const Plane &o, Vec &v) const {
        Vec a, b;
        if (pair(o, a, b)) {
            Vec p = cut(a, b);
            if (p.a == 0) {
                double gap = p.c * copysign(1., a.b) * copysign(1., t.b);
                if (gap > 0 && gap <= eps * fmax(fabs(a.b * b.c), fabs(b.b * a.c)))
                    return Unresolved;
                v = {0, 0, gap};
                return Ok;
            }
        }
        v = cut(t, o.t);
        return Ok;
    }
};
struct Cone {
    Vec t, g[3];
    double leading;
};
struct Row {
    int x, y, z, w;
};
struct Args {
    int batch, n, m, k, d, mode, squared, capacity;
    unsigned iterations;
    unsigned long long stride;
    double mu, tol;
    const double *h;
    const Row *rows;
    const double *p;
    double *out, *state;
    int *status;
    const double *seed;
    const int *prior;
    char *scratch;
};
struct Arena {
    char *data;
    template <class T> D T *take(size_t n) {
        T *p = (T *)data;
        data += sizeof(T) * n;
        return p;
    }
};
struct Stage {
    Plane *planes;
    Cone *cones;
    int np, nc;
    Face *head;
    bool rev, opposing;
    D void add(Vec t) { planes[np++] = {t, {}, -1}; }
    D void equality(Vec v) {
        opposing = true;
        add(v);
        add(-v);
    }
    FN void build(Face *, bool, double, bool knownAbsent = false);
    FN int slice(double, Range &, bool = false, bool = false) const;
    FN int domain(Range &, Range) const;
    FN int project(Range &, Range) const;
    FN int gap(double, Range, double &) const;
    FN int bracket(double, double, Range, Range, double &) const;
    FN int bound(double &, double, Range, Range) const;
    FN bool tangent(double, Range) const;
    FN bool forced() const;
};
struct Lane {
    Args a;
    List *lists;
    Face *faces;
    Partial *parts;
    Vec *vectors;
    Range *windows, *ranges;
    Stage stage;
    double *x, *g, *mag, *diag, *off, *tx, *times, *logs, *trial, *rhs, *piv, *mult, *scale;
    int logsCount;
    bool regular;
    D void init(Args args, int id) {
        a = args;
        int n = a.n;
        a.p += (size_t)id * a.d;
        a.state += (size_t)id * (5 * n - 1);
        a.status += id;
        a.out += (size_t)id * (a.mode == 2 ? a.d : 2 * n);
        if (a.mode) {
            a.seed += (size_t)id * (a.mode == 1 ? a.d : 2 * n);
            a.prior += id;
        }
        Arena pool{(char *)this + sizeof(Lane)};
        int f = a.capacity;
        lists = pool.take<List>(n);
        windows = pool.take<Range>(n);
        ranges = pool.take<Range>(n);
        faces = pool.take<Face>(f);
        parts = pool.take<Partial>(6ULL * f + 3ULL * a.d);
        vectors = pool.take<Vec>(2 * (a.d / 3));
        stage.planes = pool.take<Plane>(3 * f + 2 * (a.d / 3) + 2);
        stage.cones = pool.take<Cone>(a.k);
        x = pool.take<double>(n);
        g = pool.take<double>(n);
        mag = pool.take<double>(n);
        diag = pool.take<double>(n);
        off = pool.take<double>(n);
        tx = pool.take<double>(n);
        times = pool.take<double>(n);
        trial = pool.take<double>(n);
        rhs = pool.take<double>(n);
        piv = pool.take<double>(n);
        mult = pool.take<double>(n);
        scale = pool.take<double>(n);
        logs = pool.take<double>(2 * (f + n));
        for (int i = 0; i < n; i++) {
            lists[i] = {};
            windows[i] = {0, INF};
        }
        regular = true;
    }
    D Face *create(int i) {
        Face *f = faces++;
        *f = {};
        f->side = 2;
        f->part = parts;
        lists[i].append(f);
        return f;
    }
    FN int prepare();
    FN int terminal();
    FN int extremum(double, double, double, Face *);
    FN int witness(double);
    FN int verify(const double *);
    FN int seed(double);
    FN int assemble(const double *, double, bool, bool, double &, double &);
    D bool spanEligible();
    D void prefix();
    FN int right(const double *, double, bool, bool);
    FN int ordered(const double *, double, bool, bool, double &, double &);
    D int bounds(const double *, double, bool, bool, double &);
    template <bool spans> FN int solve();
    FN int productStart();
    template <bool spans> FN int product();
    FN int substitute(bool);
    D void add(int i, double v) {
        g[i] += v;
        mag[i] += fabs(v);
    }
    D void mixed(int i, int j, double b) {
        if (a.mode == 1)
            rhs[i] -= b * a.seed[j];
        else
            a.out[j] -= b * rhs[i];
    }
};
static_assert(sizeof(Lane) <= 512 && sizeof(List) == 16 && sizeof(Face) <= 128 &&
                  sizeof(Plane) <= 56 && sizeof(Cone) <= 104 && sizeof(Partial) == 32,
              "arena");
D int linear(Range &r, double a, double b) {
    if (!isfinite(a) || !isfinite(b))
        return Unresolved;
    if (a == 0)
        return b < 0 ? Infeasible : Ok;
    double x = -b / a;
    if (!isfinite(x) || (x == 0 && b != 0))
        return Unresolved;
    if (a > 0)
        r.lo = fmax(r.lo, x);
    else
        r.hi = fmin(r.hi, x);
    return Ok;
}
D int quadratic(Range &r, double a, double b, double c, double h, double t) {
    TRY(linear(r, h, t));
    if (a == 0)
        return linear(r, 2 * b, c);
    double d = det(b, b, a, c);
    if (!isfinite(d))
        return Unresolved;
    if (d < 0)
        return a > 0 ? Ok : fabs(d) <= 32 * eps * fabs(b * b) ? Unresolved : Infeasible;
    double q = -b - copysign(sqrt(d), b), p = d == 0 ? -b / a : q / a, s = d == 0 ? -b / a : c / q;
    if (!isfinite(p) || !isfinite(s))
        return Unresolved;
    double lo = fmin(p, s), hi = fmax(p, s);
    if (a < 0) {
        r.lo = fmax(r.lo, lo);
        r.hi = fmin(r.hi, hi);
    } else if (h > 0)
        r.lo = fmax(r.lo, hi);
    else
        r.hi = fmin(r.hi, lo);
    return Ok;
}
FN int rankOne(const Vec *g) {
    int i = 0;
    for (int j = 1; j < 3; j++)
        if (g[j][j] < g[i][i])
            i = j;
    if (g[i][i] >= 0)
        return -1;
    for (int j = 0; j < 3; j++)
        for (int k = 0; k < 3; k++)
            if (det(g[i][i], g[j][k], g[i][j], g[i][k]) != 0)
                return -1;
    return i;
}
FN bool saturated(Stage &s, const Face &f) {
    Vec t = f.side < 2 ? f.raw : f.t;
    Vec *z = f.side < 2 ? f.rawZ : f.z;
    int skip = -1, k = 0;
    for (int j = 0; j < f.count; j++)
        if (z[j] == t || z[j] == -t) {
            skip = j;
            break;
        }
    for (int j = 1; j < 3; j++)
        if (fabs(t[j]) >= fabs(t[k]))
            k = j;
    if (skip < 0 && t[k] != 0) {
        double norm = 0;
        for (int j = 0; j < f.count; j++)
            if (t.parallel(z[j], k))
                norm = normPair(norm, z[j][k]);
        if (norm != fabs(t[k]))
            return false;
    }
    s.opposing = true;
    s.add(f.plane().flip(s.rev));
    for (int j = 0; j < f.count; j++)
        if (skip >= 0 ? j != skip : t[k] == 0 || !t.parallel(z[j], k))
            s.equality(f.plane(j).flip(s.rev));
    return true;
}
FN bool parabolic(const Face &f) {
    int skip = -1;
    for (int i = 0; i < f.count; i++) {
        Vec v = f.z[i];
        if ((v.a == f.t.a && v.b == f.t.b) || (v.a == -f.t.a && v.b == -f.t.b)) {
            skip = i;
            break;
        }
    }
    if (skip < 0)
        return false;
    int first = -1;
    for (int i = 0; i < f.count; i++) {
        Vec v = f.z[i];
        if (i == skip || (!v.a && !v.b))
            continue;
        if (first < 0)
            first = i;
        else if (det(f.z[first].a, v.b, f.z[first].b, v.a) != 0)
            return false;
    }
    return first >= 0;
}
FN void Stage::build(Face *start, bool reverse, double margin, bool knownAbsent) {
    np = nc = 0;
    rev = reverse;
    head = start;
    opposing = false;
    for (Face *f = head; f; f = f->next) {
        if (!margin && f->soc && saturated(*this, *f))
            continue;
        Vec t = (f->soc ? f->t : f->plane()).flip(rev);
        double peak = t.peak(), norm = 0;
        bool constant = true;
        for (int j = 0; j < f->count; j++) {
            Vec v = f->z[j];
            peak = fmax(peak, v.peak());
            if (v.a || v.b)
                constant = false;
            norm = normPair(norm, v.c);
        }
        if (margin)
            t.c = nextafter(t.c - margin * peak, -INF);
        if (constant) {
            t.c -= norm;
            Plane p = {t, {}, -1};
            if (!margin && !f->soc && f->side < 2) {
                p.side = f->side;
                p.orig = f->raw.flip();
                if (!knownAbsent) {
                    for (int j = 0; j < np; j++) {
                        Vec u, v;
                        if (p.pair(planes[j], u, v) && u.b * v.b < 0 && cut(u, v) == Vec{}) {
                            p.t = -planes[j].t;
                            opposing = true;
                            break;
                        }
                    }
                }
            }
            planes[np++] = p;
            continue;
        }
        Cone &cone = cones[nc];
        cone.t = t;
        for (int i = 0; i < 3; i++) {
            Vec row = {};
            for (int j = 0; j < 3; j++) {
                double sum = t[i] * t[j], err = fma(t[i], t[j], -sum);
                for (int k = 0; k < f->count; k++) {
                    Vec v = f->z[k].flip(rev);
                    double p = v[i] * v[j], next = sum - p, diff = next - sum;
                    err += (sum - (next - diff)) - (p + diff) - fma(v[i], v[j], -p);
                    sum = next;
                }
                if (!j)
                    row.a = sum + err;
                else if (j == 1)
                    row.b = sum + err;
                else
                    row.c = sum + err;
            }
            cone.g[i] = row;
        }
        int rank = margin ? -1 : rankOne(cone.g);
        if (rank >= 0) {
            add(t);
            equality(cone.g[rank]);
            continue;
        }
        Vec v = cone.g[1];
        cone.leading = parabolic(*f) ? 0 : det(v.a, v.a, v.b, cone.g[0].a);
        nc++;
    }
}
FN bool Stage::forced() const {
    for (int i = 0; i < np; i++)
        for (int j = 0; j < i; j++) {
            Vec v;
            if (planes[i].t.b * planes[j].t.b < 0 && !planes[i].eliminate(planes[j], v) &&
                v == Vec{})
                return true;
        }
    for (int i = 0; i < nc; i++) {
        const Cone &c = cones[i];
        if (c.t == Vec{} || (c.g[0] == Vec{} && c.g[1] == Vec{} && c.g[2] == Vec{}) ||
            rankOne(c.g) >= 0)
            return true;
    }
    return false;
}
FN int Stage::slice(double x, Range &r, bool projected, bool ray) const {
    for (int i = 0; i < np; i++) {
        Vec t = planes[i].t;
        if (!projected || t.b)
            TRY(linear(r, t.b, fma(t.a, x, ray ? 0. : t.c)));
    }
    for (int i = 0; i < nc; i++) {
        const Cone &c = cones[i];
        Vec t = c.t, g = c.g[1];
        if (projected && !t.b && !g.b)
            continue;
        double b = fma(g.a, x, ray ? 0. : g.c);
        double q = fma(fma(c.g[0].a, x, ray ? 0. : 2 * c.g[0].c), x, ray ? 0. : c.g[2].c);
        TRY(quadratic(r, g.b, b, q, t.b, fma(t.a, x, ray ? 0. : t.c)));
    }
    return Ok;
}
D bool projected(Vec t, Range r) {
    return r.pinned() && !t.a && t.b && -t.c / t.b == r.lo;
}
FN int Stage::domain(Range &r, Range other) const {
    int n = np;
    if (isfinite(other.lo))
        planes[n++] = {{0, 1, -other.lo}, {}, -1};
    if (isfinite(other.hi))
        planes[n++] = {{0, -1, other.hi}, {}, -1};
    for (int i = 0; i < n; i++) {
        Vec t = planes[i].t;
        if (!t.b)
            TRY(linear(r, t.a, t.c));
        if (t.b > 0)
            for (int j = 0; j < n; j++) {
                Vec v = planes[j].t;
                if (v.b >= 0 || (i >= np && projected(v, other)) ||
                    (j >= np && projected(t, other)))
                    continue;
                Vec p;
                TRY(planes[i].eliminate(planes[j], p));
                TRY(linear(r, p.a, p.c));
            }
    }
    for (int i = 0; i < nc; i++) {
        const Cone &c = cones[i];
        Vec t = c.t, g = c.g[1];
        double a = g.b, h = t.b * g.a - a * t.a, k = t.b * g.c - a * t.c;
        if (a > 0)
            continue;
        if (!a) {
            if (!t.b || (!h && !k))
                TRY(quadratic(r, c.g[0].a, c.g[0].c, c.g[2].c, t.b ? 0. : t.a, t.b ? 0. : t.c));
            else
                TRY(linear(r, h, k));
        } else
            TRY(quadratic(r, c.leading, det(g.a, g.c, a, c.g[0].c), det(g.c, g.c, a, c.g[2].c), h,
                          k));
    }
    return checked(r);
}
FN int Stage::gap(double x, Range r, double &v) const {
    int err = slice(x, r);
    v = err ? -INF : r.hi - r.lo;
    return err == Infeasible ? Ok : err;
}
FN int Stage::bracket(double start, double sign, Range domain, Range other, double &x) const {
    double prev;
    int err = gap(start, other, prev);
    if (err && start != domain.lo && start != domain.hi)
        return err;
    for (double step = fmax(fabs(start), 1.);; step *= 2) {
        x = fma(sign, step, start);
        if (!isfinite(x))
            return Unresolved;
        double val;
        TRY(gap(x, other, val));
        if (val >= 0 || val <= prev)
            return Ok;
        prev = val;
    }
}
FN bool Stage::tangent(double x, Range dy) const {
    for (int i = 0; i < nc; i++) {
        Vec g = cones[i].g[1];
        if (g.b >= 0)
            continue;
        double y = -g.a * x / g.b;
        if (!isfinite(y) || y < dy.lo || y > dy.hi)
            continue;
        double u = rev ? y : x, v = rev ? x : y;
        bool good = true;
        for (Face *f = head; f; f = f->next) {
            double t = fma(f->t.a, u, f->t.b * v), norm = 0;
            for (int j = 0; j < f->count; j++)
                norm = normPair(norm, fma(f->z[j].a, u, f->z[j].b * v));
            if (!isfinite(t) || !(t >= norm)) {
                good = false;
                break;
            }
        }
        if (good)
            return true;
    }
    return false;
}
FN int Stage::bound(double &limit, double w, Range dom, Range other) const {
    double outer = limit;
    if (!isfinite(limit)) {
        double sign = copysign(1., limit);
        Range dy = {isfinite(other.lo) ? 0. : -INF, isfinite(other.hi) ? 0. : INF}, r = dy;
        int err = slice(sign, r, false, true);
        if ((!err && r.lo <= r.hi) || (err == Unresolved && tangent(sign, dy)))
            return Ok;
        for (double step = fmax(1., fabs(w));; step *= 2) {
            outer = fma(sign, step, w);
            if (!isfinite(outer))
                return Unresolved;
            double v;
            TRY(gap(outer, other, v));
            if (v < 0)
                break;
        }
    }
    double edge = outer, inner = w, x = outer;
    while (true) {
        double v;
        int err = gap(x, other, v);
        if (err && x != dom.lo && x != dom.hi &&
            fabs(x - edge) > 64 * eps * fmax(1., fmax(fabs(w), fabs(edge))))
            return err;
        if (!err && v >= 0) {
            inner = x;
            if (x == edge)
                break;
        } else
            outer = x;
        x = mid(inner, outer);
        if (x == inner || x == outer)
            break;
    }
    limit = inner;
    return Ok;
}
FN int Stage::project(Range &r, Range other) const {
    TRY(domain(r, other));
    if (!nc)
        return Ok;
    bool up = other.hi == INF, down = other.lo == -INF;
    for (int i = 0; i < np; i++) {
        up &= planes[i].t.b >= 0;
        down &= planes[i].t.b <= 0;
    }
    for (int i = 0; i < nc; i++) {
        up &= cones[i].t.b >= 0 && cones[i].g[1].b >= 0;
        down &= cones[i].t.b <= 0 && cones[i].g[1].b >= 0;
    }
    if (up || down)
        return Ok;
    double l = r.lo, h = r.hi;
    if (!isfinite(l))
        TRY(bracket(isfinite(h) ? h : 0., -1, r, other, l));
    if (!isfinite(h))
        TRY(bracket(isfinite(r.lo) ? r.lo : 0., 1, r, other, h));
    double w = mid(l, h), v;
    TRY(gap(w, other, v));
    if (v < 0) {
        if (!gap(l, other, v) && v >= 0)
            w = l;
        else if (!gap(h, other, v) && v >= 0)
            w = h;
        else {
            for (int i = 0; i < 2048; i++) {
                w = mid(l, h);
                if (w == l || w == h)
                    break;
                TRY(gap(w, other, v));
                if (v >= 0)
                    break;
                double a = mid(l, w), b = mid(w, h), fa, fb;
                TRY(gap(a, other, fa));
                TRY(gap(b, other, fb));
                if (fa <= fb)
                    l = a;
                if (fb <= fa)
                    h = b;
            }
            TRY(gap(w, other, v));
            if (v < 0) {
                Range s = other;
                TRY(slice(w, s));
                return -v > 128 * eps * fmax(1., fmax(fabs(s.lo), fabs(s.hi))) ? Infeasible
                                                                               : Unresolved;
            }
        }
    }
    Range dom = r;
    TRY(bound(r.lo, w, dom, other));
    return bound(r.hi, w, dom, other);
}
FN int Lane::witness(double v) {
    Face *head = lists[a.n - 1].head;
    if (!head)
        return Ok;
    stage.build(head, false, 0);
    Range r = all();
    TRY(stage.slice(v, r));
    TRY(checked(r));
    double u = middle(r);
    if (!isfinite(u))
        return Unresolved;
    for (Face *f = head; f; f = f->next) {
        if (f->equality && f->t.b && r.pinned())
            continue;
        double t = f->eval(-1, v, u), z = f->norm(v, u);
        if (!isfinite(t) || !isfinite(z) || t < z)
            return Unresolved;
    }
    return Ok;
}
struct Active {
    Face *f;
    double a, b, norm;
};
FN int Lane::extremum(double v, double u, double sign, Face *out) {
    Active first = {}, second = {};
    int count = 0;
    bool varies = false;
    for (Face *f = lists[a.n - 1].head; f; f = f->next) {
        double t = f->eval(-1, v, u), norm = f->norm(v, u);
        double size = fabs(f->t.a) * fabs(v) + fabs(f->t.b) * fabs(u) + fabs(f->t.c) + norm,
               tol = 256 * eps * size;
        if (!isfinite(size) || t - norm < -tol)
            return Unresolved;
        varies |= f->t.b != 0;
        for (int j = 0; j < f->count; j++)
            varies |= f->z[j].b != 0;
        if (t - norm > tol)
            continue;
        if (f->soc && f->count && !norm)
            return Failure;
        double da = 0, db = 0;
        for (int j = 0; j < f->count; j++) {
            double w = f->eval(j, v, u) / norm;
            da += f->z[j].a * w;
            db += f->z[j].b * w;
        }
        (count ? second : first) = {f, f->t.a - da, f->t.b - db, norm};
        count++;
    }
    double w1, w2 = 0;
    if (count == 1 && sign * first.a > 0) {
        Face *f = first.f;
        double size = fabs(f->t.b), curve = 0;
        for (int j = 0; j < f->count; j++) {
            double b = f->z[j].b;
            size = normPair(size, b);
            curve += b * b;
        }
        if (fabs(first.b) > 512 * eps * fmax(size, fabs(first.a)) ||
            (varies && curve - f->t.b * f->t.b <= 0))
            return Failure;
        w1 = 1 / first.a;
    } else if (count == 2) {
        double ad = first.a * second.b, bc = first.b * second.a, d = ad - bc;
        if (fabs(d) <= 256 * eps * (fabs(ad) + fabs(bc)) || sign * second.b / d <= 0 ||
            -sign * first.b / d <= 0)
            return Failure;
        w1 = second.b / d;
        w2 = -first.b / d;
    } else
        return Failure;
    for (int i = 0; i < count; i++) {
        Active q = i ? second : first;
        for (int j = 0; j < q.f->np; j++) {
            Partial p = q.f->part[j];
            double dq = p.v.value(v, u) * (p.row ? -(q.f->eval(p.row - 1, v, u) / q.norm) : 1.);
            *parts++ = {{0, 0, sign * (i ? w2 : w1) * dq}, p.slot, 0};
            out->np++;
        }
    }
    return Ok;
}
FN int Lane::terminal() {
    int last = a.n - 1;
    Face *head = lists[last].head;
    if (!head)
        return Ok;
    if (windows[last].pinned())
        return witness(windows[last].lo);
    bool conic = false;
    Face *lo = nullptr, *hi = nullptr;
    int nl = 0, nh = 0;
    for (Face *f = head; f; f = f->next) {
        conic |= f->soc;
        if (f->t.b > 0) {
            lo = f;
            nl++;
        } else if (f->t.b < 0) {
            hi = f;
            nh++;
        }
    }
    if (conic) {
        stage.build(head, false, 0);
        Range r = all();
        TRY(stage.project(r, all()));
        for (int i = 0; i < 2; i++) {
            double v = i ? r.hi : r.lo, sign = i ? -1. : 1.;
            if (!isfinite(v))
                continue;
            Face *out = create(last - 1);
            out->t = {0, sign, -sign * v};
            Range s = all();
            int code = stage.slice(v, s, true);
            if (code == Infeasible && r.lo < r.hi) {
                regular = false;
                continue;
            }
            if (code)
                return code;
            int result = Unresolved;
            for (int j = 0; j < 3; j++) {
                double u = j == 0 ? middle(s) : j == 1 ? s.lo : s.hi;
                if (!isfinite(u))
                    continue;
                code = extremum(v, u, sign, out);
                if (!code) {
                    result = Ok;
                    break;
                }
                if (code == Failure)
                    result = Failure;
            }
            if (result == Unresolved)
                return result;
            regular &= result == Ok;
        }
        return Ok;
    }
    bool pin = nl == 1 && nh == 1 && cut(lo->t, hi->t) == Vec{};
    for (Face *f = head; f; f = f->next)
        if (!f->t.b) {
            Face *out = create(last - 1);
            out->t = {0, f->t.a, f->t.c};
            for (int j = 0; j < f->np; j++) {
                Partial p = f->part[j];
                Vec v = {0, p.v.a, p.v.c};
                if (pin) {
                    v.b -= p.v.b * lo->t.a / lo->t.b;
                    v.c -= p.v.b * lo->t.c / lo->t.b;
                } else if (nl || nh)
                    regular = false;
                *parts++ = {v, p.slot, 0};
                out->np++;
            }
        }
    for (Face *l = head; l; l = l->next)
        if (l->t.b > 0)
            for (Face *h = head; h; h = h->next)
                if (h->t.b < 0) {
                    Vec v = cut(l->t, h->t);
                    if (!v.a && v.c <= 0) {
                        if (v.c < 0)
                            return Infeasible;
                        continue;
                    }
                    double size = v.peak();
                    Face *out = create(last - 1);
                    out->t = {0, v.a / size, v.c / size};
                    for (int i = 0; i < 2; i++) {
                        Face *f = i ? h : l;
                        for (int j = 0; j < f->np; j++) {
                            Partial p = f->part[j];
                            Vec dv = i ? cut(l->t, p.v) : cut(p.v, h->t);
                            *parts++ = {{0, dv.a / size, dv.c / size}, p.slot, 0};
                            out->np++;
                        }
                    }
                }
    return Ok;
}
D bool normal(double x) {
    return isfinite(x) && fabs(x) >= 0x1p-1022;
}
D bool varies(Vec v, Range *w) {
    return (!w[0].pinned() && v.a) || (!w[1].pinned() && v.b);
}
FN int Lane::prepare() {
    int last = a.n - 1;
    const double *p = a.p;
    for (int i = 0; i < 2; i++) {
        double l = p[2 * i], h = p[2 * i + 1];
        if (!isfinite(l) || l < 0 || isnan(h) || h < l)
            return Invalid;
        Range r = {l, h};
        if (!a.squared) {
            r.lo = l * l;
            if (h != INF)
                r.hi = h * h;
            if (!isfinite(r.lo) || (h != INF && !isfinite(r.hi)) || (l > 0 && !r.lo) ||
                (h > 0 && !r.hi) || (l != h && r.pinned()))
                return Invalid;
        }
        windows[i * last] = r;
    }
    for (int j = 0; j < a.m + a.k; j++) {
        Row row = a.rows[j];
        bool soc = j >= a.m;
        int q = soc ? 4 + 4 * a.m + 3 * (j - a.m) : 4 + 4 * j, z0 = 4 + 4 * a.m + 3 * (a.k + row.z);
        if (!soc &&
            (!isfinite(p[q]) || !isfinite(p[q + 1]) || (row.y == 2 && p[q]) || isnan(p[q + 2]) ||
             isnan(p[q + 3]) || p[q + 2] > p[q + 3] || p[q + 2] == INF || p[q + 3] == -INF))
            return Invalid;
        for (int sign = soc ? -1 : 1; sign >= -1; sign -= 2) {
            int b = q + (soc || sign > 0 ? 2 : 3);
            if (!soc && isinf(p[b]))
                continue;
            Face *f = create(row.y == 3 ? last : min(last - 1, row.x));
            f->side = row.y;
            f->soc = soc;
            f->count = row.w;
            f->h = row.x == last ? 1. : a.h[row.x];
            f->equality = !soc && p[q + 2] == p[q + 3];
            f->rawZ = vectors;
            vectors += row.w;
            f->z = vectors;
            vectors += row.w;
            double peak = 0, small = INF;
            for (int i = -1; i < row.w; i++) {
                int pos = z0 + 3 * i;
                Vec v = i < 0 ? Vec{sign * p[q], sign * p[q + 1], -sign * p[b]}
                              : Vec{p[pos], p[pos + 1], p[pos + 2]};
                if (!v.finite() || (row.y == 2 && v.a))
                    return Invalid;
                peak = fmax(peak, v.peak());
                for (int k = 0; k < 3; k++)
                    if (v[k])
                        small = fmin(small, fabs(v[k]));
                (i < 0 ? f->raw : f->rawZ[i]) = v;
            }
            double s = peak ? ldexp(1., -max(-1022, min(1022, ilogb(peak)))) : 1.;
            if (!normal(small * s))
                s = 1.;
            for (int i = -1; i < row.w; i++) {
                Vec &v = i < 0 ? f->raw : f->rawZ[i];
                v = {v.a * s, v.b * s, v.c * s};
                Vec u = f->map(v);
                if (!u.finite() ||
                    (row.y < 2 && ((v.a && v.a / f->h == 0) || (v.b && u.a + u.b == 0))))
                    return Unresolved;
                (i < 0 ? f->t : f->z[i]) = u;
                for (int k = 0; k < 3; k++) {
                    double weight = i < 0 ? (k == 2 ? -sign : sign) * s : s;
                    Vec dv = {k == 0 ? weight : 0., k == 1 ? weight : 0., k == 2 ? weight : 0.};
                    *parts++ = {f->map(dv), i < 0 ? (k == 2 ? b : q + k) : z0 + 3 * i + k, i + 1};
                    f->np++;
                }
            }
        }
    }
    if (last == 1 && !windows[0].hi && !windows[1].hi)
        return Infeasible;
    TRY(terminal());
    for (int i = 0; i < last; i++) {
        Face *f = lists[i].head;
        lists[i] = {};
        Range *w = windows + i;
        while (f) {
            Face *next = f->next;
            bool active = varies(f->t, w);
            for (int j = 0; j < f->count; j++)
                active |= varies(f->z[j], w);
            if (!active) {
                double t = f->eval(-1, w[0].lo, w[1].lo), z = f->norm(w[0].lo, w[1].lo);
                if (!isfinite(t) || !isfinite(z))
                    return Unresolved;
                if (t < z)
                    return Infeasible;
                if (t > z)
                    for (int j = 0; j < f->np; j++)
                        active |= varies(f->part[j].v, w);
            }
            if (active)
                lists[i].append(f);
            f = next;
        }
    }
    return Ok;
}
FN int Lane::verify(const double *v) {
    bool boundary = false;
    for (int i = 0; i < a.n; i++) {
        Range r = windows[i];
        if (!isfinite(v[i]) || (r.pinned() ? v[i] != r.lo : v[i] <= r.lo || v[i] >= r.hi))
            return Unresolved;
        if (i + 1 == a.n)
            break;
        for (Face *f = lists[i].head; f; f = f->next) {
            double t = f->eval(-1, v[i], v[i + 1]), z = f->norm(v[i], v[i + 1]);
            if (!isfinite(t) || !isfinite(z) || t < z)
                return Unresolved;
            if (t == z && !boundary) {
                stage.build(lists[i].head, false, 0);
                if (!stage.forced())
                    return Unresolved;
                boundary = true;
            }
        }
    }
    TRY(witness(v[a.n - 1]));
    return boundary ? Boundary : Ok;
}
FN int Lane::seed(double margin) {
    int last = a.n - 1;
    const bool reuse = a.k == 0 && margin == 0;
    bool boundary = false, unbounded = false;
    for (int i = 0; i <= last; i++) {
        Range &r = ranges[i];
        r = windows[i];
        if (!r.pinned() && margin) {
            double width = isfinite(r.hi) ? r.hi - r.lo : fmax(1., r.lo);
            r.lo = nextafter(r.lo + margin * width, INF);
            if (isfinite(r.hi))
                r.hi = nextafter(r.hi - margin * width, -INF);
            TRY(checked(r));
        }
    }
    for (int i = last - 1; i >= 0; i--) {
        stage.build(lists[i].head, false, margin);
        if (reuse)
            logs[i] = stage.opposing ? 0. : 1.;
        boundary |= stage.opposing;
        for (Face *f = lists[i].head; f; f = f->next)
            boundary |= f->equality;
        TRY(stage.project(ranges[i], ranges[i + 1]));
    }
    for (int i = 0; i < last; i++) {
        stage.build(lists[i].head, true, margin, reuse && logs[i] == 1.);
        TRY(stage.project(ranges[i + 1], ranges[i]));
    }
    for (int i = 0; i <= last; i++) {
        boundary |= ranges[i].pinned() && !windows[i].pinned();
        unbounded |= ranges[i].hi == INF;
    }
    if (boundary)
        return Boundary;
    x[0] = middle(ranges[0]);
    for (int i = 0; i < last; i++) {
        stage.build(lists[i].head, false, margin, reuse && logs[i] == 1.);
        Range r = ranges[i + 1];
        TRY(stage.slice(x[i], r));
        if (checked(r))
            return Unresolved;
        x[i + 1] = middle(r);
    }
    TRY(verify(x));
    return unbounded ? Unbounded : Ok;
}
D double ratio(double v, double t, double norm) {
    return 2 * (v / (t + norm)) / (t - norm);
}
D bool Lane::spanEligible() {
    int i = threadIdx.x;
    if (a.h[i] != 1. / 64 || a.p[0] || a.p[1] || a.p[2] || a.p[3])
        return false;
    for (int j = 0; j < 119; j++) {
        int row = 119 * i + j;
        Row r = a.rows[row];
        if (r.x != i || r.y != (j >= 112) || r.z || r.w ||
            !isfinite(a.p[4 * row + 6]) || !isfinite(a.p[4 * row + 7]))
            return false;
    }
    return true;
}
D void Lane::prefix() {
    int i = threadIdx.x, count = 0;
    Plane *spans = stage.planes + a.capacity;
    for (Face *f = lists[i].head; f; f = f->next)
        count++;
    spans[i].side = count;
    __syncthreads();
    if (!i) {
        int start = 0;
        for (int j = 0; j < 128; j++) {
            int length = spans[j].side;
            spans[j].side = start;
            start += length;
        }
        spans[128].side = start;
    }
    __syncthreads();
}
FN int Lane::right(const double *v, double mu, bool ad, bool change) {
    int i = threadIdx.x;
    Plane &span = stage.planes[a.capacity + i];
    double u = v[i], w = v[i + 1], l = sqrt(u), r = sqrt(w), sum = l + r, time = a.h[i] / sum;
    if (!isfinite(time))
        return Failure;
    if (change)
        span.t.c = time - times[i];
    else
        times[i] = time;
    if (l) {
        double b = .5 * time / l / sum;
        span.t.a = b;
        span.t.b = b * (.5 / u + 1 / l / sum);
        if (r > 0)
            off[i] += b / sum / r;
    }
    if (r) {
        double b = .5 * time / r / sum;
        tx[i + 1] -= b;
        add(i + 1, -b);
        diag[i + 1] += b * (.5 / w + 1 / r / sum);
    }
    int q = span.side;
    for (Face *f = lists[i].head; f; f = f->next, q++) {
        double t = f->eval(-1, u, w);
        if (t <= 0 || !isfinite(t))
            return Unresolved;
        Vec &left = stage.planes[q].t;
        if (change)
            left.c = log1p((t - logs[q]) / logs[q]);
        else
            logs[q] = t;
        double ga = f->t.a / t, gb = f->t.b / t;
        left.a = -mu * ga;
        left.b = mu * fma(ga, ga, -0.);
        off[i] += mu * fma(ga, gb, -0.);
        add(i + 1, -mu * gb);
        diag[i + 1] += mu * fma(gb, gb, -0.);
        if (ad)
            for (int j = 0; j < f->np; j++) {
                Partial p = f->part[j];
                double gp = p.v.value(u, w) / t;
                for (int k = 0; k < 2; k++)
                    mixed(i + k, p.slot, mu * fma(k ? gb : ga, gp, -(p.v[k] / t)));
            }
    }
    return Ok;
}
FN int Lane::ordered(const double *v, double mu, bool ad, bool change, double &dt, double &dl) {
    int i = threadIdx.x;
    Plane *spans = stage.planes + a.capacity;
    for (int j = i; j < a.n; j += 128)
        g[j] = mag[j] = diag[j] = off[j] = tx[j] = 0;
    __syncthreads();
    int code = right(v, mu, ad, change);
    spans[129 + i].side = code;
    if (__syncthreads_or(code)) {
        if (!i)
            for (int j = 0; j < 128; j++)
                if (spans[129 + j].side)
                    return spans[129 + j].side;
        return Failure;
    }
    if (v[i]) {
        tx[i] -= spans[i].t.a;
        add(i, -spans[i].t.a);
        diag[i] += spans[i].t.b;
    }
    for (int q = spans[i].side; q < spans[i + 1].side; q++) {
        Vec &left = stage.planes[q].t;
        add(i, left.a);
        diag[i] += left.b;
    }
    __syncthreads();
    if (i)
        return Ok;
    dt = dl = 0;
    logsCount = spans[128].side;
    if (change)
        for (int j = 0; j < 128; j++) {
            dt += spans[j].t.c;
            for (int q = spans[j].side; q < spans[j + 1].side; q++)
                dl += stage.planes[q].t.c;
        }
    return bounds(v, mu, ad, change, dl);
}
FN int Lane::assemble(const double *v, double mu, bool ad, bool change, double &dt, double &dl) {
    int n = a.n;
    dt = dl = 0;
    logsCount = 0;
    for (int i = 0; i < n; i++)
        g[i] = mag[i] = diag[i] = off[i] = tx[i] = 0;
    auto logGap = [&](double gap) {
        if (change)
            dl += log1p((gap - logs[logsCount]) / logs[logsCount]);
        else
            logs[logsCount] = gap;
        logsCount++;
    };
    for (int i = 0; i < n - 1; i++) {
        double l = sqrt(v[i]), r = sqrt(v[i + 1]), sum = l + r, time = a.h[i] / sum;
        if (!isfinite(time))
            return Failure;
        if (change)
            dt += time - times[i];
        else
            times[i] = time;
        for (int k = 0; k < 2; k++) {
            double root = k ? r : l;
            if (!root)
                continue;
            int j = i + k;
            double b = .5 * time / root / sum;
            tx[j] -= b;
            add(j, -b);
            diag[j] += b * (.5 / v[j] + 1 / root / sum);
            if (!k && r > 0)
                off[i] += b / sum / r;
        }
        for (Face *f = lists[i].head; f; f = f->next) {
            double u = v[i], w = v[i + 1], t = f->eval(-1, u, w), norm = f->norm(u, w);
            if (t <= norm || !isfinite(t))
                return Unresolved;
            logGap(t - norm);
            if (f->soc) {
                if (!isfinite(t + norm))
                    return Failure;
                logGap(t + norm);
            }
            double ga = f->t.a / t, gb = f->t.b / t;
            if (f->soc) {
                double a0 = t * f->t.a, a1 = t * f->t.b;
                for (int j = 0; j < f->count; j++) {
                    double z = f->eval(j, u, w);
                    a0 = fma(-f->z[j].a, z, a0);
                    a1 = fma(-f->z[j].b, z, a1);
                }
                ga = ratio(a0, t, norm);
                gb = ratio(a1, t, norm);
            }
            for (int k = 0; k < 2; k++) {
                add(i + k, -mu * (k ? gb : ga));
                for (int m = k; m < 2; m++) {
                    double second = 0;
                    if (f->soc) {
                        double b = f->t[k] * f->t[m];
                        for (int j = 0; j < f->count; j++)
                            b = fma(-f->z[j][k], f->z[j][m], b);
                        second = ratio(b, t, norm);
                    }
                    double h = mu * fma(k ? gb : ga, m ? gb : ga, -second);
                    if (k == m)
                        diag[i + k] += h;
                    else
                        off[i] += h;
                }
            }
            if (ad)
                for (int j = 0; j < f->np; j++) {
                    Partial p = f->part[j];
                    double dv = p.v.value(u, w);
                    double z = p.row ? -f->eval(p.row - 1, u, w) : t;
                    Vec b = p.row ? -f->z[p.row - 1] : f->t;
                    double gp = f->soc ? ratio(z * dv, t, norm) : dv / t;
                    for (int k = 0; k < 2; k++) {
                        double second =
                            f->soc ? ratio(z * p.v[k] + b[k] * dv, t, norm) : p.v[k] / t;
                        mixed(i + k, p.slot, mu * fma(k ? gb : ga, gp, -second));
                    }
                }
        }
    }
    return bounds(v, mu, ad, change, dl);
}
D int Lane::bounds(const double *v, double mu, bool ad, bool change, double &dl) {
    int n = a.n;
    for (int i = 0; i < n; i++) {
        Range r = windows[i];
        if (r.pinned())
            continue;
        for (int j = 0; j < 2; j++) {
            if (j && r.hi == INF)
                continue;
            double slack = j ? r.hi - v[i] : v[i] - r.lo;
            if (slack <= 0)
                return Unresolved;
            if (!isfinite(slack))
                return Failure;
            if (change)
                dl += log1p((slack - logs[logsCount]) / logs[logsCount]);
            else
                logs[logsCount] = slack;
            logsCount++;
            double b = mu / slack;
            add(i, j ? b : -b);
            diag[i] += b / slack;
            if (ad && (!i || i == n - 1)) {
                int slot = i ? 2 + j : j;
                mixed(i, slot, -b / slack * (a.squared ? 1. : 2 * a.p[slot]));
            }
        }
    }
    for (int i = 0; i < n; i++)
        if (!isfinite(g[i]) || !isfinite(mag[i]) || !isfinite(diag[i]) || !isfinite(off[i]))
            return Failure;
    return Ok;
}
D bool badSub(double l, double known, double b, double v) {
    return v ? !normal(v) : !b && l && known;
}
FN int Lane::substitute(bool ad) {
    int n = a.n;
    for (int i = 0; i < n; i++) {
        double v = windows[i].pinned() ? 0. : rhs[i] * scale[i];
        if (i) {
            double b = v;
            v = fma(-mult[i - 1], rhs[i - 1], b);
            if (!ad && badSub(mult[i - 1], rhs[i - 1], b, v))
                return Failure;
        }
        rhs[i] = v;
    }
    for (int i = n - 1; i >= 0; i--) {
        double v = rhs[i] / piv[i];
        if (!ad && rhs[i] && !normal(v))
            return Failure;
        if (i + 1 < n) {
            double b = v;
            v = fma(-mult[i], rhs[i + 1], b);
            if (!ad && badSub(mult[i], rhs[i + 1], b, v))
                return Failure;
        }
        rhs[i] = v;
    }
    for (int i = 0; i < n; i++)
        rhs[i] *= scale[i];
    return Ok;
}
template <bool spans> FN int Lane::solve() {
    bool leader = !spans || !threadIdx.x;
    if (spans)
        prefix();
    int n = a.n;
    double mu = n == 2 && windows[0].pinned() && windows[1].pinned() ? a.mu : fmax(a.mu, 1e-3);
    for (unsigned iter = 0; iter < a.iterations; iter++) {
        double dt = 0, dl = 0, slope = 0, noise = 0;
        int result = spans ? ordered(x, mu, false, false, dt, dl)
                           : assemble(x, mu, false, false, dt, dl);
        bool done = false;
        auto factor = [&]() -> int {
            done = true;
            double floorPivot = 1, total = 0;
            for (int i = 0; i < n; i++) {
                if (i < n - 1)
                    total += times[i];
                if (windows[i].pinned()) {
                    scale[i] = 1;
                    g[i] = 0;
                } else {
                    double target = (mu == a.mu ? a.tol : 1e-3) * mag[i],
                           round = 4 * eps * diag[i] * x[i];
                    if (fabs(g[i]) > fmax(target, fmin(round, 1e-7 * mag[i])))
                        done = false;
                    scale[i] = 1 / sqrt(diag[i]);
                    if (!normal(scale[i]))
                        return Failure;
                }
                rhs[i] = -g[i];
                piv[i] = 1;
                if (i) {
                    double e = windows[i - 1].pinned() || windows[i].pinned()
                                   ? 0.
                                   : off[i - 1] * scale[i - 1] * scale[i];
                    double l = e / piv[i - 1];
                    if (e && !normal(l))
                        return Failure;
                    floorPivot =
                        e ? nextafter(fma(-nextafter(fabs(e) / floorPivot, INF), fabs(e), 1.), -INF)
                          : 1.;
                    mult[i - 1] = l;
                    piv[i] = fma(-l, e, 1.);
                    if (!isfinite(floorPivot) || floorPivot <= 8 * eps || !normal(piv[i]) ||
                        piv[i] <= 0)
                        return Failure;
                }
            }
            if (done)
                return Ok;
            TRY(substitute(false));
            for (int i = 0; i < n; i++)
                slope += g[i] * rhs[i];
            if (!isfinite(slope) || slope >= 0)
                return Failure;
            noise = 16 * eps * (total + mu * logsCount);
            return Ok;
        };
        if (leader && !result)
            result = factor();
        if (spans ? __syncthreads_or(leader && result) : result)
            return result;
        if (spans ? __syncthreads_or(done) : done) {
            if (mu > a.mu) {
                mu = fmax(mu * .05, a.mu);
                continue;
            }
            return Ok;
        }
        for (double step = 1;; step *= .5) {
            if (step < eps)
                return NonConverged;
            bool same = leader;
            if (leader)
                for (int i = 0; i < n; i++) {
                    trial[i] = fma(rhs[i], step, x[i]);
                    same &= trial[i] == x[i];
                }
            if (spans ? __syncthreads_or(same) : same)
                return NonConverged;
            result = spans ? ordered(trial, mu, false, true, dt, dl)
                           : assemble(trial, mu, false, true, dt, dl);
            bool accept = leader && !result && dt - mu * dl <= .01 * step * slope + noise;
            if (accept) {
                double *tmp = x;
                x = trial;
                trial = tmp;
            }
            if (spans ? __syncthreads_or(accept) : accept)
                break;
        }
    }
    return NonConverged;
}
FN int Lane::productStart() {
    int n = a.n;
    const double *s = a.state, *seed = a.seed;
    if (!regular)
        return Failure;
    for (int i = 0; i < (a.mode == 1 ? a.d : 2 * n); i++)
        if (!isfinite(seed[i]))
            return Failure;
    for (int i = 0; i < 5 * n - 1; i++)
        if (!isfinite(s[i]))
            return Failure;
    const double *savedTx = s + 4 * n - 1;
    for (int i = 0; i < n; i++) {
        x[i] = s[i];
        piv[i] = s[n + i];
        scale[i] = s[3 * n - 1 + i];
        if (i < n - 1)
            mult[i] = s[2 * n + i];
        if (!normal(piv[i]) || !normal(scale[i]) || piv[i] <= 0 || scale[i] <= 0)
            return Failure;
        rhs[i] = a.mode == 1 ? 0. : seed[i];
    }
    TRY(verify(x));
    double wt = a.mode == 2 ? seed[2 * n - 1] : 0.;
    if (a.mode == 2) {
        for (int i = 0; i < n - 1; i++) {
            double v = seed[n + i] / a.h[i];
            rhs[i] -= v;
            rhs[i + 1] += v;
        }
        for (int j = 0; j < 2; j++) {
            int i = j * (n - 1), slot = 2 * j;
            if (windows[i].pinned()) {
                double v = a.p[slot], ds = a.squared ? (v ? .5 : 0.) : v;
                a.out[slot] = a.out[slot + 1] = ds * rhs[i];
            }
        }
        for (int i = 0; i < n; i++)
            rhs[i] += wt * savedTx[i];
        TRY(substitute(true));
    }
    if (a.mode == 2)
        for (int j = 0; j < 2; j++) {
            int i = j * (n - 1), slot = 2 * j, neighbor = j ? n - 2 : 1;
            if (!windows[i].pinned())
                continue;
            double speed = a.p[slot], h = a.h[min(i, neighbor)];
            if (!speed && a.squared)
                continue;
            double b = speed ? savedTx[i] * (a.squared ? .5 : speed) : -.5 * h / x[neighbor];
            for (int k = slot; k < slot + 2; k++)
                a.out[k] += wt * b;
        }
    return Ok;
}
template <bool spans> FN int Lane::product() {
    int n = a.n;
    const double *savedTx = a.state + 4 * n - 1, *seed = a.seed;
    double dt, dl;
    if (spans) {
        int result = threadIdx.x ? Ok : productStart();
        if (__syncthreads_or(result))
            return Failure;
        prefix();
        result = ordered(x, a.mu, true, false, dt, dl);
        if (threadIdx.x || result)
            return result;
    } else {
        TRY(productStart());
        TRY(assemble(x, a.mu, true, false, dt, dl));
    }
    for (int j = 0; j < 2; j++) {
        int i = j * (n - 1), slot = 2 * j, neighbor = j ? n - 2 : 1;
        if (!windows[i].pinned())
            continue;
        double speed = a.p[slot], r = sqrt(x[neighbor]), h = a.h[min(i, neighbor)];
        if (!speed && a.squared)
            continue;
        double cross =
            speed ? off[min(i, neighbor)] * (a.squared ? .5 : speed) : .5 * h / r / r / r / r;
        for (int k = slot; k < slot + 2; k++)
            mixed(neighbor, k, cross);
    }
    if (a.mode == 1) {
        TRY(substitute(true));
        dt = 0;
        for (int i = 0; i < n; i++)
            dt += rhs[i] * savedTx[i];
        for (int j = 0; j < 2; j++) {
            int i = j * (n - 1), slot = 2 * j, neighbor = j ? n - 2 : 1;
            if (!windows[i].pinned())
                continue;
            double speed = a.p[slot], ds = a.squared ? (speed ? .5 : 0.) : speed;
            if (speed || !a.squared) {
                double b = speed ? savedTx[i] * ds : -.5 * a.h[min(i, neighbor)] / x[neighbor];
                for (int k = slot; k < slot + 2; k++)
                    dt += b * seed[k];
            }
            rhs[i] = ds * seed[slot] + ds * seed[slot + 1];
        }
        for (int i = 0; i < n; i++) {
            a.out[i] = rhs[i];
            if (i < n - 1)
                a.out[n + i] = (rhs[i + 1] - rhs[i]) / a.h[i];
        }
        a.out[2 * n - 1] = dt;
    }
    for (int i = 0; i < (a.mode == 1 ? 2 * n : a.d); i++)
        if (!isfinite(a.out[i]))
            return Failure;
    return Ok;
}
D Lane *lane(Args a, int id) {
    return (Lane *)(a.scratch + a.stride * id);
}
D int index() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}
extern "C" __global__ void smooth_prepare(Args a) {
    int i = index();
    if (i >= a.batch)
        return;
    Lane *l = lane(a, i);
    l->init(a, i);
    int status = a.mode ? a.prior[i] : 0;
    if (!status) {
        status = l->prepare();
        if (status && a.mode)
            status = Failure;
    }
    a.status[i] = status;
}
extern "C" __global__ void smooth_phase(Args a) {
    int i = index();
    if (i >= a.batch || a.status[i])
        return;
    Lane *l = lane(a, i);
    int status = l->seed(0);
    if (status == Boundary || status == Unresolved) {
        double margin = .5;
        for (int j = 0; j < 64; j++, margin *= .5) {
            int retry = l->seed(margin);
            if (!retry || retry == Unbounded) {
                status = retry;
                break;
            }
        }
    }
    a.status[i] = status;
}
extern "C" __global__ void smooth_newton(Args a) {
    int i = index();
    if (blockDim.x == 128) {
        i = blockIdx.x;
        Lane *l = lane(a, i);
        if (__syncthreads_and(!a.status[i] && l->spanEligible())) {
            int result = l->solve<true>();
            if (!threadIdx.x)
                a.status[i] = result;
            return;
        }
        if (threadIdx.x)
            return;
    }
    if (i < a.batch && !a.status[i])
        a.status[i] = lane(a, i)->solve<false>();
}
extern "C" __global__ void smooth_pack(Args a) {
    int i = index();
    if (i >= a.batch)
        return;
    Lane *l = lane(a, i);
    int n = a.n, code = a.status[i];
    double *y = l->a.out, *s = l->a.state;
    if (!code)
        code = l->verify(l->x);
    if (!code) {
        double total = 0;
        for (int j = 0; j < n; j++) {
            y[j] = s[j] = l->x[j];
            s[n + j] = l->piv[j];
            s[3 * n - 1 + j] = l->scale[j];
            s[4 * n - 1 + j] = l->tx[j];
            if (j < n - 1) {
                y[n + j] = (l->x[j + 1] - l->x[j]) / a.h[j];
                if (!isfinite(y[n + j]))
                    code = Failure;
                s[2 * n + j] = l->mult[j];
                total += l->times[j];
            }
        }
        y[2 * n - 1] = total;
        if (!isfinite(total))
            code = Failure;
    }
    if (code) {
        for (int j = 0; j < 2 * n; j++)
            y[j] = __longlong_as_double(0x7ff8000000000000LL);
        for (int j = 0; j < 5 * n - 1; j++)
            s[j] = 0;
    }
    a.status[i] = code;
}
extern "C" __global__ void smooth_product(Args a) {
    bool block = blockDim.x == 128;
    int i = block ? blockIdx.x : index();
    if (i >= a.batch)
        return;
    Lane *l = lane(a, i);
    int width = a.mode == 1 ? 2 * a.n : a.d;
    if (!block || !threadIdx.x)
        for (int j = 0; j < width; j++)
            l->a.out[j] = 0;
    bool spans = block && __syncthreads_and(!a.status[i] && l->spanEligible());
    if (block && !spans && threadIdx.x)
        return;
    int result = spans ? l->product<true>() : (a.status[i] ? Ok : l->product<false>());
    if ((!block || !threadIdx.x) && result) {
        a.status[i] = Failure;
        for (int j = 0; j < width; j++)
            l->a.out[j] = 0;
    }
}
