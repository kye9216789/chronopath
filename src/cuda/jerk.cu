
#define D __device__
#define EACH(i, count) for (int i = threadIdx.x; i < (count); i += 32)
constexpr double eps = 0x1p-52;
#define INF __longlong_as_double(0x7ff0000000000000LL)
enum Stage { Cap, Exact, Frozen, Restore };
enum Status { Ok, Invalid, Infeasible, Unresolved, Accuracy };
enum Kind { Fixed, Box, Lower, Free };
struct Layout {
    int batch, n, d, model;
    double mu, beta, fraction, tolerance;
    unsigned flags, padding;
    D Kind kind(int i) const { return Kind((flags >> (i ? 2 : 0)) & 3); }
    D int width(int i) const { return kind(i) == Box ? 2 : kind(i) != Free; }
    D bool node() const { return flags & 16; }
    D int velocity(int i, int j) const { return node() ? i * d + j : j; }
    D int acc(int j) const { return (node() ? n : 1) * d + j; }
    D int jerk(int j) const { return acc(j) + d; }
    D int boundary(int i) const { return jerk(d) + (i ? width(0) : 0); }
    D int jets() const { return boundary(n - 1) + width(n - 1); }
    D int P() const { return jets() + 3 * n * d; }
    D int Y() const { return 2 * n + 1 + (n - 2) * d; }
    D int state() const { return 7 * n + P() + 1; }
    D int scratch() const { return 14 * n + 2 * P(); }
};
struct Forward {
    const double *grid;
    const int *fixed;
    const Real *params;
    Real *output;
    double *state;
    int *status;
    double *diag, *scratch;
};
struct Product {
    const double *state;
    const int *status;
    const Real *seed;
    Real *output;
    int *errors;
    double *residual, *scratch;
};
struct Sum {
    double v = 0, c = 0;
    D void add(double a) {
        double y = a - c, t = v + y;
        c = (t - v) - y;
        v = t;
    }
};
template <class T> D T root(T x) {
    return __shfl_sync(~0u, x, 0);
}
D double sum(double x) {
    for (int k = 16; k; k /= 2)
        x += __shfl_xor_sync(~0u, x, k);
    return x;
}
D double peak(double x) {
    if (!isfinite(x))
        x = INF;
    for (int k = 16; k; k /= 2)
        x = fmax(x, __shfl_xor_sync(~0u, x, k));
    return x;
}
D double low(double x) {
    for (int k = 16; k; k /= 2)
        x = fmin(x, __shfl_xor_sync(~0u, x, k));
    return x;
}
D bool any(bool x) {
    return __any_sync(~0u, x);
}
D double sq(double x) {
    return x * x;
}
struct Vec {
    double a, b, c;
    D double operator[](int i) const { return i == 0 ? a : i == 1 ? b : c; }
    D double dot(Vec y) const { return fma(a, y.a, fma(b, y.b, c * y.c)); }
    D Vec operator*(double v) const { return {a * v, b * v, c * v}; }
    D Vec operator+(Vec v) const { return {a + v.a, b + v.b, c + v.c}; }
};
constexpr Vec E{0, 1, 0};
struct Stencil {
    double l, r;
    D Vec basis(double x, double y, double z) const {
        double u = (y - x) / l, v = (z - y) / r;
        return {4 * (v - u) / (l + r), 3 * (r * u + l * v) / (l + r), y};
    }
    D Vec basis(const double *x) const { return basis(x[-1], x[0], x[1]); }
    D Vec coeff(Vec jet) const {
        return {basis(1, 0, 0).dot(jet), basis(0, 1, 0).dot(jet), basis(0, 0, 1).dot(jet)};
    }
};
struct CapInfo {
    double alpha;
    int winner;
    bool tie;
};
struct Path : Layout {
    const double *p, *s, *fixed, *x;
    D Path(Layout cfg, const double *state)
        : Layout(cfg), p(state), s(p + P()), fixed(s + n), x(fixed + n) {}
    D bool end(int i) const { return i == 0 || i == n - 1; }
    D bool pin(int i) const { return end(i) && fixed[i]; }
    D bool center(int i) const { return !end(i) && !fixed[i]; }
    D bool both_pinned() const { return fixed[0] && fixed[n - 1]; }
    D bool boxed(int i) const { return end(i) && !fixed[i] && kind(i) == Box; }
    D double lo_speed(int i) const {
        return end(i) && (kind(i) == Box || kind(i) == Lower) ? p[boundary(i)] : 0;
    }
    D double hi_speed(int i) const { return boxed(i) ? p[boundary(i) + 1] : INF; }
    D double v(int i) const { return pin(i) ? p[boundary(i)] : sqrt(x[i]); }
    D double h(int i) const { return 2 * (s[i + 1] - s[i]); }
    D double u(int i) const { return (x[i + 1] - x[i]) / h(i); }
    D int q(int i, int j) const { return jets() + i * d + j; }
    D Vec jet(int i, int j) const {
        int k = q(i, j);
        return {p[k], p[k + n * d], p[k + 2 * n * d]};
    }
    D CapInfo cap(int i) const {
        CapInfo a{};
        for (int j = 0; j < d; j++) {
            double t = fabs(p[q(i, j)]) / p[velocity(i, j)];
            if (t > a.alpha)
                a = {t, j, false};
            else if (t == a.alpha)
                a.tie = true;
        }
        return a;
    }
    D Stencil stencil(int i) const { return {h(i - 1), h(i)}; }
    D double dt(int i) const { return h(i) / (v(i) + v(i + 1)); }
    D int segment(double &time, double &tau) const {
        int k = 0;
        if (!threadIdx.x) {
            Sum t;
            for (int i = 0; i < n - 1; i++)
                t.add(dt(i));
            time = t.v;
            double start = 0;
            for (; k < n - 2; k++) {
                double next = start + dt(k);
                if (fraction * time <= next)
                    break;
                start = next;
            }
            tau = fraction * time - start;
        }
        time = root(time);
        tau = root(tau);
        return root(k);
    }
};
struct System {
    double value, residual, minimum, eta;
    bool valid;
};
struct Row {
    int r;
    const double *fixed, *step;
    double mu, delta;
    double g = 0, h0 = 0, h1 = 0, h2 = 0, eta = 1, minimum = INF;
    Sum value{};
    bool valid = true;
    D void slack(int start, bool own, double a, Vec c, double scale, double b = 0, double t = 0,
                 Vec l = {}) {
        if (!isfinite(a) || !isfinite(c.a) || !isfinite(c.b) || !isfinite(c.c)) {
            valid = false;
            return;
        }
        minimum = fmin(minimum, a);
        if (step) {
            if (own) {
                double change = 0;
                for (int j = 0; j < 3; j++)
                    if (c[j] != 0)
                        change += c[j] * step[start + j];
                if (!isfinite(change) || a <= 0)
                    eta = 0;
                else if (change < 0)
                    eta = fmin(eta, -.995 * a / change);
            }
            return;
        }
        double first, second;
        if (delta) {
            double e = a / scale - delta;
            if (!isfinite(e)) {
                valid = false;
                return;
            }
            if (e >= 0)
                return;
            if (own)
                value.add(.5 * e * e);
            first = e / scale;
            second = 1 / sq(scale);
        } else {
            if (a <= 0) {
                valid = false;
                return;
            }
            if (own)
                value.add(-mu * log(a));
            first = -mu / a;
            second = -first / a;
        }
        int k = r - start;
        if (fixed[r] || k < 0 || k > 2)
            return;
        g += first * c[k];
        for (int j = 0; j <= k; j++) {
            if (fixed[start + j])
                continue;
            double v = second * c[k] * c[j];
            if (t != 0)
                v -= 2 * first * (b * (E[k] * l[j] + l[k] * E[j]) + t * l[k] * l[j]);
            if (j == k)
                h0 += v;
            else if (j == k - 1)
                h1 += v;
            else
                h2 += v;
        }
    }
};
struct Work : Path {
    double *H, *rhs, *step, *trial, *anchor, *scale, *temp, *bands, *y, *aux, *reduced;
    double *diag;
    int count;
    D Work(Layout cfg, const double *state, double *scratch, double *shared, double *diagnostics)
        : Path(cfg, state), H(scratch), rhs(H + 3 * n), step(rhs + n), trial(step + n),
          anchor(trial + n), scale(anchor + n), temp(scale + n),
          bands(n <= 256 ? shared : temp + n), y(bands + 3 * n), aux(scratch + 14 * n),
          reduced(aux + P()), diag(diagnostics) {
        int c = 0;
        EACH(i, n) c += !fixed[i];
        count = (int)sum(c);
    }
    D __noinline__ System assemble(const double *point, Stage stage, double delta = 0,
                                   bool bound = false) {
        const double *old = x;
        x = point;
        Sum value;
        double res = 0, minimum = INF, eta = 1;
        bool valid = true;
        EACH(r, n) {
            Row row{r, fixed, bound ? step : nullptr, mu, delta};
            if (!delta && !bound) {
                for (int i = max(0, r - 1); i <= min(n - 2, r); i++) {
                    double w = v(i) + v(i + 1), dt = h(i) / w;
                    if (!(dt > 0 && isfinite(dt)))
                        valid = false;
                    if (i == r)
                        row.value.add(dt);
                    if (!fixed[r]) {
                        double g = -dt / (2 * v(r) * w);
                        row.g += g;
                        row.h0 += -g / (2 * x[r]);
                        row.h0 += -g / (v(r) * w);
                        if (i < r && !fixed[i])
                            row.h1 += -g / (v(i) * w);
                    }
                }
            }
            for (int i = max(0, r - 1); i <= min(n - 1, r + 1); i++) {
                bool own = i == r;
                double t = x[i];
                if (own) {
                    if (!fixed[i]) {
                        double lo = sq(lo_speed(i)), hi = sq(hi_speed(i));
                        double size = boxed(i) ? hi - lo : fmax(lo, 1.);
                        row.slack(i, true, t - lo, {1, 0, 0}, size);
                        if (boxed(i))
                            row.slack(i, true, hi - t, {-1, 0, 0}, size);
                    }
                    for (int j = 0; j < d; j++) {
                        double a = sq(p[q(i, j)]);
                        row.slack(i, true, sq(p[velocity(i, j)]) - a * t, {-a, 0, 0}, sq(p[velocity(i, j)]));
                    }
                }
                if (i < n - 1 && i <= r) {
                    for (int k = i; k <= i + 1; k++)
                        for (int j = 0; j < d; j++) {
                            Vec z = jet(k, j);
                            double a = z.a * u(i) + z.b * x[k], b = z.a / h(i), limit = p[acc(j)];
                            Vec c{-b + (k == i ? z.b : 0), b + (k == i ? 0 : z.b), 0};
                            for (int sign = -1; sign <= 1; sign += 2)
                                row.slack(i, own, limit + sign * a, c * sign, limit);
                        }
                }
                if (!center(i))
                    continue;
                Stencil st = stencil(i);
                Vec basis = st.basis(x + i);
                double alpha = stage == Cap                ? cap(i).alpha
                               : stage == Frozen           ? 1 / sqrt(anchor[i])
                               : stage == Restore || bound ? 1 / sqrt(t)
                                                           : 0;
                for (int j = 0; j < d; j++) {
                    Vec z = jet(i, j), l = st.coeff(z);
                    double a = z.dot(basis), limit = p[jerk(j)];
                    if (stage == Exact && !bound) {
                        row.slack(i - 1, own, sq(limit) - t * a * a,
                                  E * (-a * a) + l * (-2 * t * a), sq(limit), a, t, l);
                    } else {
                        double b = stage == Restore && !both_pinned()
                                       ? limit / sqrt(t)
                                       : limit * alpha * (3 - t * alpha * alpha) * .5;
                        for (int sign = -1; sign <= 1; sign += 2)
                            row.slack(i - 1, own, b + sign * a,
                                      E * (-.5 * limit * (alpha * alpha * alpha)) + l * sign,
                                      stage == Restore ? limit / sqrt(anchor[i]) : limit * alpha);
                        if (stage == Frozen)
                            row.slack(i - 1, own, t, E, 1);
                    }
                }
            }
            valid &= row.valid && isfinite(row.g) && isfinite(row.h0) && isfinite(row.h1) &&
                     isfinite(row.h2);
            if (!bound) {
                H[r] = fixed[r] ? 1 : row.h0;
                H[n + r] = row.h1;
                H[2 * n + r] = row.h2;
                rhs[r] = -row.g;
            }
            value.add(row.value.v);
            minimum = fmin(minimum, row.minimum);
            res = fmax(res, fabs(row.g));
            eta = fmin(eta, row.eta);
        }
        x = old;
        __syncwarp();
        double total = sum(value.v);
        return {total, peak(res), low(minimum), low(eta), !any(!valid) && isfinite(total)};
    }

    D double norm(const double *a, double shift = 0) {
        double v = 0;
        EACH(i, n) if (!fixed[i]) {
            double w = fabs(a[i] + shift) + fabs(a[n + i]) + fabs(a[2 * n + i]);
            if (i + 1 < n)
                w += fabs(a[n + i + 1]);
            if (i + 2 < n)
                w += fabs(a[2 * n + i + 2]);
            v = fmax(v, w);
        }
        return peak(v);
    }
    D __noinline__ double factor(double shift) {
        bool bad = false;
        EACH(i, n) {
            double a = H[i] + (fixed[i] ? 0 : shift);
            bad |= !(a > 0 && isfinite(a));
            scale[i] = 1 / sqrt(a);
        }
        if (any(bad))
            return 0;
        __syncwarp();
        EACH(i, n)
        for (int k = 0; k < 3; k++) bands[k * n + i] =
            i >= k ? (H[k * n + i] + (k == 0 && !fixed[i] ? shift : 0)) * scale[i] * scale[i - k]
                   : 0;
        __syncwarp();
        double pivot = INF;
        if (!threadIdx.x) {
            double prev = 1, prev2 = 1, last = 0;
            for (int i = 0; i < n; i++) {
                double a = bands[i], off = bands[n + i], far = bands[2 * n + i];
                double num = fma(-far, last, off), l2 = far / prev2, l1 = num / prev;
                double diag = fma(-l1, num, fma(-l2, far, a));
                if (!isfinite(diag) ||
                    diag <= 32 * eps * (fabs(a) + fabs(l2 * far) + fabs(l1 * num))) {
                    pivot = 0;
                    break;
                }
                if (!fixed[i])
                    pivot = fmin(pivot, diag);
                bands[i] = diag;
                bands[n + i] = l1;
                bands[2 * n + i] = l2;
                last = l1;
                prev2 = prev;
                prev = diag;
            }
        }
        __syncwarp();
        return root(pivot);
    }
    D __noinline__ void substitute(bool scaled) {
        __syncwarp();
        if (!threadIdx.x) {
            double a = 0, b = 0;
            for (int i = 0; i < n; i++) {
                double v = fma(-bands[2 * n + i], b, fma(-bands[n + i], a, y[i]));
                y[i] = v;
                b = a;
                a = v;
            }
            a = b = 0;
            for (int i = n - 1; i >= 0; i--) {
                double v = y[i] / bands[i];
                if (i + 1 < n)
                    v = fma(-bands[n + i + 1], a, v);
                if (i + 2 < n)
                    v = fma(-bands[2 * n + i + 2], b, v);
                y[i] = v;
                b = a;
                a = v;
            }
        }
        __syncwarp();
        if (!scaled) {
            EACH(i, n) y[i] *= scale[i];
        }
        __syncwarp();
    }
    D __noinline__ double solve(double shift) {
        double size = norm(H, shift), bn = 0;
        EACH(i, n) {
            y[i] = scale[i] * rhs[i];
            bn = fmax(bn, fabs(rhs[i]));
            step[i] = 0;
        }
        bn = peak(bn);
        __syncwarp();
        if (!bn)
            return 0;
        for (int pass = 0; pass < 3; pass++) {
            substitute(false);
            double sn = 0, rn = 0;
            EACH(i, n) {
                step[i] += y[i];
                sn = isfinite(step[i]) ? fmax(sn, fabs(step[i])) : INF;
            }
            __syncwarp();
            EACH(i, n) {
                double v = (H[i] + shift) * step[i];
                for (int k = 1; k <= 2; k++) {
                    if (i >= k)
                        v = fma(H[k * n + i], step[i - k], v);
                    if (i + k < n)
                        v = fma(H[k * n + i + k], step[i + k], v);
                }
                double e = rhs[i] - v;
                rn = isfinite(e) ? fmax(rn, fabs(e)) : INF;
                y[i] = scale[i] * e;
            }
            double den = size * peak(sn) + bn, rel = peak(rn) / den;
            if (isfinite(den) && rel <= 128 * eps)
                return rel;
        }
        return INF;
    }
    D __noinline__ double condition(bool scaled) {
        double size = norm(H);
        if (scaled) {
            EACH(i, n)
            for (int k = 0; k < 3; k++) rhs[k * n + i] =
                i >= k ? H[k * n + i] * scale[i] * scale[i - k] : 0;
            __syncwarp();
            size = norm(rhs);
        }
        double estimate = 0;
        EACH(i, n) y[i] = fixed[i] ? 0 : (scaled ? 1 : scale[i]) / count;
        for (int iter = 0; iter < 5; iter++) {
            substitute(scaled);
            double next = 0;
            EACH(i, n) next += fabs(y[i]);
            next = sum(next);
            if (!isfinite(next))
                return INF;
            if (next <= estimate)
                break;
            estimate = next;
            EACH(i, n) y[i] = fixed[i] ? 0 : copysign(scaled ? 1 : scale[i], y[i]);
            substitute(scaled);
            double m = 0;
            EACH(i, n) m = isfinite(y[i]) ? fmax(m, fabs(y[i])) : INF;
            m = peak(m);
            if (!isfinite(m))
                return INF;
            double idx = n;
            EACH(i, n) if (!fixed[i] && fabs(y[i]) == m) idx = fmin(idx, (double)i);
            idx = low(idx);
            EACH(i, n) y[i] = i == idx ? (scaled ? 1 : scale[i]) : 0;
        }
        if (count > 1) {
            __syncwarp();
            if (!threadIdx.x) {
                int k = 0;
                for (int i = 0; i < n; i++) {
                    y[i] = fixed[i] ? 0
                                    : ((k & 1) ? -1. : 1.) * (1. + (double)k / (count - 1)) *
                                          (scaled ? 1 : scale[i]);
                    k += !fixed[i];
                }
            }
            substitute(scaled);
            double next = 0;
            EACH(i, n) next += fabs(y[i]);
            next = sum(next);
            if (!isfinite(next))
                return INF;
            estimate = fmax(estimate, next * (2. / (3. * count)));
        }
        return size * estimate;
    }

    D double margin(double a) { return 32 * eps * fabs(a) + 0x1p-1022; }
    D double lower(double a) { return a - margin(a); }
    D double upper(double a) { return a + margin(a); }
    D bool intersect(int i, double a, double b) {
        if (!isfinite(a) || !isfinite(b))
            return true;
        if (a > 0)
            trial[i] = fmin(trial[i], upper(b / a));
        if (a < 0)
            step[i] = fmax(step[i], lower(b / a));
        return trial[i] >= step[i] && (a != 0 || b >= 0);
    }
    D __noinline__ bool intervals() {
        for (int rev = 0; rev < 2; rev++)
            for (int k = 0; k < n - 1; k++) {
                int i = rev ? n - 2 - k : k, src = i + rev, dst = i + 1 - rev;
                for (int node = i; node <= i + 1; node++)
                    for (int j = 0; j < d; j++) {
                        Vec z = jet(node, j);
                        double a = (rev ? 1 : -1) * z.a / h(i), b = node == src ? z.b : 0,
                               c = node == dst ? z.b : 0;
                        double da = margin(fabs(a) + fabs(b)), db = margin(fabs(a) + fabs(c));
                        double al = a + b - da, ah = a + b + da, bl = -a + c - db, bh = -a + c + db;
                        double lo = lower(al * (al < 0 ? trial[src] : step[src])),
                               hi = upper(ah * (ah > 0 ? trial[src] : step[src]));
                        if (isfinite(lo) && !intersect(dst, bl, upper(p[acc(j)] - lo)))
                            return false;
                        if (isfinite(hi) && !intersect(dst, -bh, upper(p[acc(j)] + hi)))
                            return false;
                    }
            }
        return true;
    }
    D __noinline__ int ranges() {
        int first = n, status = Ok;
        EACH(i, n) {
            bool narrow = false;
            if (end(i) && !fixed[i]) {
                double lo = lo_speed(i), hi = hi_speed(i);
                narrow = !square_ok(lo) || (boxed(i) && (!square_ok(hi) ||
                         nextafter(lo, INF) >= hi || nextafter(sq(lo), INF) >= sq(hi)));
            }
            double lo = fixed[i] ? x[i] : sq(lo_speed(i));
            double hi = fixed[i] ? upper(x[i]) : upper(sq(hi_speed(i)));
            if (!fixed[i])
                for (int j = 0; j < d; j++) {
                    double qabs = fabs(p[q(i, j)]);
                    if (qabs > 0)
                        hi = fmin(hi, upper(sq(p[velocity(i, j)] / qabs)));
                }
            step[i] = fmax(0., lower(lo));
            trial[i] = hi;
            if (first == n && (narrow || step[i] > hi)) {
                first = i;
                status = narrow ? Accuracy : Infeasible;
            }
        }
        if (any(first < n)) {
            int node = (int)low(first);
            return __shfl_sync(~0u, status, node % 32);
        }
        __syncwarp();
        int ok = threadIdx.x ? 0 : intervals();
        __syncwarp();
        return root(ok) ? Ok : Infeasible;
    }
    D bool square_ok(double a) const { return isfinite(a * a) && (!a || a * a > 0); }
    D __noinline__ int check(double *z, bool automatic) {
        bool bad = false, adjacent = false, equal = false, overflow = false,
             missing = false, tie = false;
        EACH(i, P()) {
            bad |= !isfinite(p[i]) || (i < boundary(0) && p[i] <= 0);
            overflow |= i < boundary(0) && !square_ok(p[i]);
        }
        EACH(i, n) {
            bad |= !isfinite(s[i]) || (i && s[i] <= s[i - 1]);
            adjacent |= i && fixed[i] && fixed[i - 1];
            if (end(i) && (kind(i) == Box || kind(i) == Lower))
                bad |= lo_speed(i) < 0 || hi_speed(i) < lo_speed(i);
        }
        if (any(bad) || s[0] != 0 || s[n - 1] != 1)
            return Invalid;
        if (any(adjacent))
            return Unresolved;
        if (any(overflow))
            return Accuracy;
        for (int i = 0; i < n; i += n - 1) {
            if (!pin(i))
                continue;
            double speed = p[boundary(i)];
            if (speed < 0)
                return Infeasible;
            if (!square_ok(speed))
                return Accuracy;
            bool infeasible = false;
            EACH(j, d) {
                double value = fabs(p[q(i, j)]) * speed;
                infeasible |= value > p[velocity(i, j)];
                equal |= value == p[velocity(i, j)];
            }
            if (any(infeasible))
                return Infeasible;
        }
        if (any(equal))
            return Unresolved;
        EACH(i, n) {
            z[i] = pin(i) ? sq(p[boundary(i)]) : 0;
            if (model == 0 && center(i)) {
                auto a = cap(i);
                missing |= !isfinite(a.alpha) || a.alpha == 0;
                tie |= a.tie;
            }
        }
        __syncwarp();
        int status = ranges();
        if (status != Ok)
            return status;
        if (automatic && !model && !both_pinned()) {
            EACH(i, n) missing |= !fixed[i] && !isfinite(trial[i]);
        }
        if (any(missing))
            return Accuracy;
        if (any(tie) && !threadIdx.x)
            diag[15] = 2;
        return Ok;
    }
    D void copy(double *dst, const double *src) {
        EACH(i, n) dst[i] = src[i];
        __syncwarp();
    }
    D bool advance(double eta, bool &changed) {
        changed = false;
        bool bad = false;
        EACH(i, n) {
            trial[i] = fixed[i] ? x[i] : fma(eta, step[i], x[i]);
            changed |= trial[i] != x[i];
            bad |= !isfinite(trial[i]) || (!fixed[i] && trial[i] <= 0);
        }
        __syncwarp();
        changed = any(changed);
        return changed && !any(bad);
    }
    D double terms() const {
        int centers = count - !fixed[0] - !fixed[n - 1];
        return count + boxed(0) + boxed(n - 1) + d * (n + 4 * (n - 1) + (model ? 1 : 2) * centers);
    }
    D __noinline__ bool reference() {
        EACH(i, n) {
            if (fixed[i]) {
                trial[i] = 0;
                continue;
            }
            if (end(i)) {
                int k = i, direction = i == 0 ? 1 : -1;
                while (!fixed[k] && k != n - 1 - i)
                    k += direction;
                trial[i] = fixed[k] ? sq(s[k] - s[i]) : 1;
                continue;
            }
            int l = (int)temp[i], r = (int)scale[i];
            if (fixed[l] && fixed[r])
                trial[i] = 4 * (s[i] - s[l]) * (s[r] - s[i]);
            else if (fixed[l] || fixed[r]) {
                double a = fabs(s[i] - s[fixed[l] ? l : r]);
                trial[i] = a * (2 * (s[r] - s[l]) - a);
            } else
                trial[i] = 1;
        }
        __syncwarp();
        double tau = 0;
        bool bad = false;
        EACH(i, n) {
            double w = trial[i];
            if (i + 1 < n) {
                double a = (trial[i + 1] - w) / h(i);
                for (int k = i; k <= i + 1; k++)
                    for (int j = 0; j < d; j++) {
                        Vec q = jet(k, j);
                        double t = sqrt(fabs(q.a * a + q.b * trial[k]) / p[acc(j)]);
                        bad |= !isfinite(t);
                        tau = fmax(tau, t);
                    }
            }
            if (!fixed[i]) {
                double alpha = cap(i).alpha;
                bad |= !isfinite(alpha * sqrt(w));
                tau = fmax(tau, alpha * sqrt(w));
                if (end(i)) {
                    if (boxed(i))
                        tau = fmax(tau, sqrt(w) / hi_speed(i));
                    continue;
                }
                Vec basis = stencil(i).basis(trial + i);
                for (int j = 0; j < d; j++) {
                    double l = fabs(basis.dot(jet(i, j))), limit = p[jerk(j)];
                    double t = model ? cbrt(sqrt(w) * l / limit) : sqrt(l / (limit * alpha));
                    bad |= !isfinite(t);
                    tau = fmax(tau, t);
                }
            }
        }
        tau = peak(tau);
        Sum time;
        if (!threadIdx.x) {
            for (int i = 0; i + 1 < n; i++)
                time.add(h(i) / (sqrt(trial[i]) + sqrt(trial[i + 1])));
        }
        mu = tau * root(time.v) / (8 * terms());
        beta = 2 / tau / tau;
        __syncwarp();
        return !any(bad) && mu > 0 && isfinite(mu) && beta > 0 && isfinite(beta);
    }
    D __noinline__ bool centered(double slope) {
        double correction = 0, time = 0;
        EACH(i, n) {
            if (!fixed[i])
                correction = fmax(correction, fabs(step[i]) / x[i]);
            if (i + 1 < n)
                time += dt(i);
        }
        time = sum(time);
        double decrement = -slope / time;
        return peak(correction) <= 1e-9 && time > 0 && isfinite(time) &&
               decrement >= 0 && decrement <= 1e-16;
    }
    D __noinline__ int seed(double *z, Stage target, bool automatic) {
        if (!threadIdx.x) {
            int left = 0;
            for (int right = 1; right < n; right++)
                if (!center(right)) {
                    for (int i = left + 1; i < right; i++) {
                        temp[i] = left;
                        scale[i] = right;
                    }
                    left = right;
                }
        }
        __syncwarp();
        EACH(i, n) if (end(i) && !fixed[i]) {
            double lo = step[i], hi = trial[i], other = z[n - 1 - i];
            step[i] = lo < other && other < hi && other > sq(lo_speed(i)) && other < sq(hi_speed(i))
                          ? other
                          : isfinite(hi) ? lo + .5 * (hi - lo) : lo + fmax(lo, 1.);
        }
        __syncwarp();
        if (automatic && !reference())
            return Accuracy;
        if (automatic && !threadIdx.x)
            diag[18] = 1;
        double bump = beta, shrink = 1;
        for (int attempt = 0; attempt <= 64; attempt++) {
            EACH(i, n) if (end(i) && !fixed[i]) {
                double lo = sq(lo_speed(i));
                z[i] = lo + (step[i] - lo) * shrink;
            }
            __syncwarp();
            EACH(i, n) if (center(i)) {
                int l = (int)temp[i], r = (int)scale[i];
                double a = s[i] - s[l], b = s[r] - s[i];
                z[i] = (b * z[l] + a * z[r]) / (a + b) + bump * a * b;
            }
            __syncwarp();
            if (!attempt)
                copy(anchor, z);
            if (assemble(z, target).valid)
                return Ok;
            shrink *= .25;
            bump = attempt == 63 ? 0 : bump * .25;
        }
        copy(z, anchor);
        Stage stage = target == Exact ? Restore : target;
        for (int power = 4; power <= 12; power++) {
            double delta = pow(10., -power);
            for (int iter = 0; iter < 40; iter++) {
                if (!threadIdx.x)
                    diag[4]++;
                copy(anchor, z);
                System sys = assemble(z, stage, delta);
                double shift = 1e-10 * fmax(1., norm(H));
                if (!sys.valid || !factor(shift) || !isfinite(solve(shift)))
                    return Accuracy;
                bool accepted = false;
                for (double a = 1; a > 0x1p-55; a *= .5) {
                    bool changed;
                    if (!advance(a, changed))
                        continue;
                    System next = assemble(trial, stage, delta);
                    if (next.valid && next.value < sys.value) {
                        copy(z, trial);
                        if (assemble(z, target).valid)
                            return Ok;
                        accepted = true;
                        break;
                    }
                }
                if (!accepted)
                    break;
            }
        }
        return Unresolved;
    }
    D __noinline__ int newton(double *z, Stage stage, double tol, bool automatic = false) {
        bool warm = stage == Frozen;
        for (int iter = 0; iter < 100; iter++) {
            System sys = assemble(z, stage);
            if (!sys.valid)
                return Accuracy;
            if (!warm && !threadIdx.x)
                diag[7] = sys.residual;
            if (warm && sys.residual <= tol)
                return Ok;
            double size = norm(H), mn = 0, shift = 0, slope = 0;
            EACH(i, n) mn = fmin(mn, H[i]);
            mn = low(mn);
            bool found = false;
            for (int retry = 0; retry < 12; retry++) {
                double pivot = factor(shift);
                if (pivot) {
                    double rel = solve(shift);
                    if (isfinite(rel)) {
                        double local = 0, correction = 0;
                        EACH(i, n) {
                            local -= rhs[i] * step[i];
                            correction = fmax(correction, fabs(step[i]) / fmax(1., fabs(x[i])));
                        }
                        slope = sum(local);
                        if (!shift && (automatic ? centered(slope)
                                                : sys.residual <= tol && peak(correction) <= 1e-10)) {
                            double scaled = 0;
                            EACH(i, n) scaled = fmax(scaled, fabs(rhs[i]) / sqrt(H[i]));
                            scaled = peak(scaled);
                            if (automatic && !isfinite(scaled))
                                return Accuracy;
                            if (!threadIdx.x) {
                                diag[8] = scaled;
                                diag[9] = rel;
                                diag[10] = sys.minimum;
                                diag[11] = pivot;
                                diag[14] = sys.value;
                            }
                            return Ok;
                        }
                        if (slope < 0 && isfinite(slope)) {
                            found = true;
                            break;
                        }
                    }
                }
                if (stage != Exact || shift > size)
                    return Accuracy;
                shift = shift ? shift * 10 : 1e-8 * size - mn;
                if (!threadIdx.x)
                    diag[5]++;
            }
            if (!found)
                return Accuracy;
            if (!threadIdx.x)
                diag[warm ? 1 : 0]++;
            double exact = warm ? assemble(z, Exact).value : 0;
            double eta = assemble(z, stage, 0, true).eta;
            bool accepted = false;
            for (int k = 0; k < 55; k++, eta *= .5) {
                bool changed;
                if (advance(eta, changed)) {
                    System next = assemble(trial, stage);
                    double diff = next.value - sys.value, armijo = 1e-4 * eta * slope;
                    bool descent =
                        fabs(diff) <= 32 * eps * (1 + fabs(sys.value))
                            ? (next.residual < sys.residual || (diff < 0 && diff <= armijo))
                            : diff <= armijo;
                    if (next.valid && descent) {
                        if (warm) {
                            System b = assemble(trial, Exact);
                            descent = b.valid && b.value < exact;
                        }
                        if (descent) {
                            copy(z, trial);
                            accepted = true;
                            break;
                        }
                    }
                }
                if (!changed)
                    break;
                if (!threadIdx.x)
                    diag[6]++;
            }
            if (!accepted)
                return sys.residual < 1e-6 ? Accuracy : Unresolved;
        }
        return Unresolved;
    }
    D __noinline__ int initialize(double *z, bool automatic) {
        int status = check(z, automatic);
        if (status)
            return status;
        Stage target = model ? Exact : Cap;
        status = seed(z, target, automatic);
        if (status)
            return status;
        if (model == 2)
            for (int k = 0; k < 40; k++) {
                System sys = assemble(z, Exact);
                if (!sys.valid)
                    return Accuracy;
                if (sys.residual <= 1e-5)
                    break;
                copy(anchor, z);
                if (!threadIdx.x)
                    diag[2]++;
                int inner = newton(z, Frozen, 1e-10);
                if (inner && !threadIdx.x)
                    diag[3]++;
                bool changed = false;
                EACH(i, n) changed |= anchor[i] != z[i];
                if (!any(changed))
                    break;
            }
        return Ok;
    }
    D __noinline__ int run(double *z) {
        int status = initialize(z, false);
        if (status)
            return status;
        Stage target = model ? Exact : Cap;
        status = newton(z, target, tolerance ? tolerance : count > 15 ? 1e-10 : 2e-12);
        if (status)
            return status;
        double original = condition(false), scaled = condition(true);
        if (!threadIdx.x) {
            diag[12] = original;
            diag[13] = scaled;
            if (!isfinite(original) || !isfinite(scaled) || original > 1e12 || scaled > 1e12)
                diag[15] = 1;
        }
        __syncwarp();
        return Ok;
    }

    D __noinline__ bool replay(Real *out, double *physical = nullptr) {
        double margin = 1;
        double time = 0, tau = 0;
        int k = segment(time, tau);
        if (!threadIdx.x) {
            out[0] = time;
            out[Y() - 1] = s[k] + v(k) * tau + .5 * u(k) * tau * tau;
        }
        EACH(i, n) {
            out[1 + i] = x[i];
            trial[i] = out[1 + i];
            if (i < n - 1)
                out[n + 1 + i] = u(i);
            if (i && i < n - 1)
                for (int j = 0; j < d; j++)
                    out[2 * n + (i - 1) * d + j] = v(i) * jet(i, j).dot(stencil(i).basis(x + i));
        }
        __syncwarp();
        bool bad = !(out[0] > 0);
        EACH(i, Y()) bad |= !isfinite((double)out[i]);
        for (int pass = 0; pass < (sizeof(Real) == 4 ? 2 : 1); pass++) {
            if (pass)
                x = trial;
            EACH(i, n) {
                bad |= (!fixed[i] && x[i] <= 0) || (end(i) && v(i) > 0 && x[i] == 0);
                if (end(i) && !fixed[i]) {
                    double lo = lo_speed(i), hi = hi_speed(i), speed = v(i);
                    bad |= !(sq(lo) < x[i] && x[i] < sq(hi) && lo < speed && speed < hi);
                    margin = fmin(margin, (speed - lo) / speed);
                    if (boxed(i))
                        margin = fmin(margin, (hi - speed) / hi);
                }
                if (i < n - 1) {
                    bad |= !(dt(i) > 0 && isfinite(dt(i)));
                    if (pass)
                        bad |= fabs(u(i) - out[n + 1 + i]) >
                               4 * 0x1p-23 * (x[i] + x[i + 1]) / h(i) + 0x1p-149;
                }
                for (int j = 0; j < d; j++) {
                    Vec z = jet(i, j);
                    if (physical)
                        margin = fmin(margin, 1 - fabs(z.a * v(i)) / p[velocity(i, j)]);
                    bad |= !(fabs(z.a * v(i)) < p[velocity(i, j)] && sq(p[velocity(i, j)]) - sq(z.a) * x[i] > 0);
                    for (int a = max(0, i - 1); a <= min(i, n - 2); a++) {
                        if (physical)
                            margin = fmin(margin, 1 - fabs(z.a * u(a) + z.b * x[i]) / p[acc(j)]);
                        bad |= !(fabs(z.a * u(a) + z.b * x[i]) < p[acc(j)] &&
                                 fabs(z.a * out[n + 1 + a] + z.b * x[i]) < p[acc(j)]);
                    }
                    if (i && i < n - 1) {
                        double b = z.dot(stencil(i).basis(x + i)), limit = p[jerk(j)];
                        int idx = 2 * n + (i - 1) * d + j;
                        if (pass) {
                            Stencil st = stencil(i);
                            double left = out[n + i], right = out[n + i + 1];
                            double computed =
                                v(i) * Vec{4 * (right - left) / (st.l + st.r),
                                           3 * (st.r * left + st.l * right) / (st.l + st.r), x[i]}
                                           .dot(z);
                            Vec l = st.coeff(z);
                            double magnitude =
                                fabs(l.a * x[i - 1]) + fabs(l.b * x[i]) + fabs(l.c * x[i + 1]);
                            bad |= !(fabs(computed) < limit &&
                                     fabs(v(i) * b - out[idx]) <=
                                         8 * 0x1p-23 * v(i) * magnitude + 0x1p-149);
                        }
                        if (physical) {
                            margin = fmin(margin, 1 - fabs(v(i) * b) / limit);
                            bad |= !isfinite(sq(limit) - x[i] * b * b);
                        }
                        bad |= !(fabs(v(i) * b) < limit && sq(limit) - x[i] * b * b > 0 &&
                                 fabs((double)out[idx]) < limit);
                    }
                }
            }
            if (pass) {
                double t = 0, local = 0;
                int a = segment(t, local);
                double sample = s[a] + v(a) * local + .5 * u(a) * local * local;
                bad |= fabs(t - out[0]) > 16 * 0x1p-23 * t ||
                       fabs(sample - out[Y() - 1]) > 16 * 0x1p-23;
            }
        }
        if (physical)
            *physical = low(margin);
        return !any(bad);
    }
    D __noinline__ int candidate(double *z, double previous, int &status) {
        status = newton(z, model ? Exact : Cap, 0, true);
        if (status)
            return 2;
        status = Accuracy;
        double slope = 0;
        EACH(i, n) if (!fixed[i]) slope -= rhs[i] * step[i];
        if (!centered(sum(slope)))
            return 2;
        __syncwarp();
        if (!model && !both_pinned() && ranges() != Ok)
            return 3;
        double gap = mu * terms();
        if (!model && !threadIdx.x)
            for (int i = 0; i < n; i++) {
                if (fixed[i])
                    continue;
                double hi = both_pinned() ? sq(1 / cap(i).alpha) : trial[i];
                gap += isfinite(hi) ? fmax(-rhs[i] * (x[i] - sq(lo_speed(i))),
                                           -rhs[i] * (x[i] - hi)) : INF;
            }
        gap = root(gap);
        __syncwarp();
        double raw = condition(false), scaled = condition(true);
        if (!isfinite(raw) || !isfinite(scaled) || raw > 1e11 || scaled > 1e11)
            return 1;
        double physical = 1;
        if (!replay((Real *)aux, &physical))
            return 3;
        double time = aux[0], ratio = gap / time;
        if (!(physical > 0 && ratio >= 0 && isfinite(ratio)))
            return 3;
        if (previous && time > previous * (1 + 1e-9))
            return 4;
        if (!threadIdx.x) {
            diag[12] = raw;
            diag[13] = scaled;
            diag[19] = ratio;
            diag[21] = physical;
        }
        __syncwarp();
        return 0;
    }
    D __noinline__ int run_auto(double *z, Real *out) {
        int status = initialize(z, true);
        if (status)
            return status;
        double floor_mu = mu / 65536, previous = 0, accepted_mu = 0;
        bool retry = false, stable = false;
        int stop = 6, accepted = 0;
        for (int attempt = 1; attempt <= 12; attempt++) {
            if (mu < floor_mu || !mu) {
                stop = 5;
                break;
            }
            if (!threadIdx.x)
                diag[18] = attempt;
            int failure = candidate(z, previous, status);
            __syncwarp();
            if (failure) {
                if (!accepted)
                    return status;
                EACH(i, n) z[i] = out[1 + i];
                EACH(i, 9) diag[7 + i] = reduced[i];
                __syncwarp();
                if (retry) {
                    stop = failure;
                    break;
                }
                retry = true;
                mu = accepted_mu * .5;
                continue;
            }
            double time = aux[0], change = previous ? fabs(previous - time) / time : 0;
            bool small = previous && change <= .0025;
            bool target = small && stable && diag[19] <= .0025;
            previous = time;
            accepted_mu = mu;
            accepted++;
            EACH(i, Y()) out[i] = aux[i];
            EACH(i, 9) reduced[i] = diag[7 + i];
            if (!threadIdx.x) {
                diag[16] = mu;
                diag[17] = accepted;
                diag[20] = change;
            }
            __syncwarp();
            if (target) {
                stop = 0;
                break;
            }
            stable = small;
            retry = false;
            mu *= .25;
        }
        if (!threadIdx.x) {
            diag[15] = 1;
            diag[22] = !stop;
            diag[23] = stop;
        }
        return Ok;
    }
};
extern "C" __global__ void jerk_forward(Layout c, Forward f, int mode) {
    bool automatic = mode == 4;
    int width = automatic ? 24 : 16;
    extern __shared__ double shared[];
    int b = blockIdx.x, n = c.n;
    double *state = f.state + b * c.state(), *diag = f.diag + width * b, *z = state + c.P() + 2 * n;
    Real *out = f.output + b * c.Y();
    EACH(i, c.P()) state[i] = f.params[b * c.P() + i];
    EACH(i, n) {
        state[c.P() + i] = f.grid[i];
        state[c.P() + n + i] = f.fixed[i];
    }
    EACH(i, width) diag[i] = 0;
    __syncwarp();
    bool bad = false;
    EACH(i, n) {
        int mask = f.fixed[i];
        bad |= mask != 0 && mask != 1;
        if (i == 0 || i == n - 1) {
            bad |= mask != 1;
            int k = c.boundary(i);
            state[c.P() + n + i] = c.kind(i) == Fixed ||
                                    (c.kind(i) == Box && state[k] == state[k + 1]);
        }
    }
    __syncwarp();
    Work w(c, state, f.scratch + b * c.scratch(), shared, diag);
    int status = any(bad) ? Invalid : automatic ? w.run_auto(z, out) : w.run(z);
    if (!automatic && !status && !w.replay(out))
        status = Accuracy;
    __syncwarp();
    if (status) {
        EACH(i, c.Y()) out[i] = 0;
        EACH(i, c.state()) state[i] = 0;
        if (automatic) {
            EACH(i, 9) diag[7 + i] = 0;
            __syncwarp();
            if (!threadIdx.x) {
                diag[15] = 1;
                diag[23] = 7;
            }
        }
    } else if (automatic) {
        EACH(i, 4 * n) z[n + i] = 0;
        if (!threadIdx.x)
            z[5 * n] = 1;
    } else {
        EACH(i, 3 * n) z[n + i] = w.bands[i];
        EACH(i, n) z[4 * n + i] = w.scale[i];
        if (!threadIdx.x)
            z[5 * n] = diag[15];
    }
    if (!threadIdx.x)
        f.status[b] = status;
}

struct Mixed {
    Vec jet{}, limits{};
    double alpha = 0, left = 0, right = 0;
    D void boundary(int i, int n, double v) {
        if (i == 0)
            left += v;
        if (i == n - 1)
            right += v;
    }
};
struct Products : Work {
    const Real *seed;
    int segment_index;
    double tau, speed;
    D Products(Layout cfg, const double *state, double *scratch, double *shared, const Real *input)
        : Work(cfg, state, scratch, shared, nullptr), seed(input) {
        double time = 0;
        tau = 0;
        segment_index = segment(time, tau);
        speed = v(segment_index) + u(segment_index) * tau;
    }
    D __noinline__ Mixed mixed(int i, int j, Vec w, double alpha) {
        Mixed m;
        Vec z = jet(i, j);
        double t = x[i], V = p[velocity(i, j)], A = p[acc(j)], J = p[jerk(j)];
        if (!fixed[i]) {
            double slack = sq(V) - sq(z.a) * t, c = -sq(z.a) * w.b;
            m.limits.a = mu / slack * (c * (2 * V / slack));
            m.jet.a = mu / slack * (c * (-2 * z.a * t / slack) + 2 * z.a * w.b);
        }
        for (int k = max(0, i - 1); k <= min(n - 2, i); k++) {
            double dw = (k == i ? w.c - w.b : w.b - w.a) / h(k);
            double a = z.a * u(k) + z.b * t, b = z.a * dw + z.b * w.b;
            for (int sign = -1; sign <= 1; sign += 2) {
                double slack = A + sign * a, first = mu / slack, ds = first * (sign * b / slack);
                m.limits.b += ds;
                m.jet.a += sign * (ds * u(k) - first * dw);
                m.jet.b += sign * (ds * t - first * w.b);
                for (int l = k; l <= k + 1; l++)
                    if (pin(l))
                        m.boundary(l, n,
                                   ds * sign * ((l == k ? -z.a : z.a) / h(k) + (l == i ? z.b : 0)) *
                                       2 * v(l));
            }
        }
        if (!center(i))
            return m;
        Stencil st = stencil(i);
        Vec basis = st.basis(x + i), dw = st.basis(w.a, w.b, w.c);
        double a = z.dot(basis), b = z.dot(dw), da = 0, db = 0;
        if (model) {
            double slack = sq(J) - t * a * a, c = -a * a * w.b - 2 * t * a * b;
            double first = mu / slack, ds = first * (c / slack);
            m.limits.c = ds * 2 * J;
            da = ds * (-2 * t * a) + first * (2 * a * w.b + 2 * t * b);
            db = first * 2 * t * a;
        } else {
            double shape = .5 * alpha * (3 - t * alpha * alpha),
                   c = -.5 * alpha * alpha * alpha * w.b;
            for (int sign = -1; sign <= 1; sign += 2) {
                double slack = J * shape + sign * a, first = mu / slack,
                       ds = first * ((J * c + sign * b) / slack);
                m.limits.c += ds * shape - first * c;
                m.alpha +=
                    ds * 1.5 * J * (1 - t * alpha * alpha) + first * 1.5 * J * alpha * alpha * w.b;
                da += sign * ds;
                db -= sign * first;
            }
        }
        m.jet = m.jet + basis * da + dw * db;
        Vec l = st.coeff(z);
        if (i == 1 && fixed[0])
            m.left += da * l.a * 2 * v(0);
        if (i == n - 2 && fixed[n - 1])
            m.right += da * l.c * 2 * v(n - 1);
        return m;
    }
    D double time_mixed(int i, int k) {
        double w = v(i) + v(i + 1);
        return h(i) / (v(k) * w * w * w);
    }
    D double pin_seed(int i) const {
        int k = boundary(i);
        return kind(i) == Box ? .5 * seed[k] + .5 * seed[k + 1] : seed[k];
    }
    D double bound_mixed(int i, int k) const {
        double slack = fabs(x[i] - sq(p[k]));
        return -mu / slack * (2 * p[k] / slack);
    }
    D __noinline__ double tangent_rhs(int r) {
        Sum b;
        if (end(r))
            for (int k = boundary(r); k < boundary(r) + width(r); k++)
                b.add(bound_mixed(r, k) * seed[k]);
        for (int k = max(0, r - 1); k <= min(r, n - 2); k++) {
            int l = 2 * k + 1 - r;
            if (pin(l))
                b.add(time_mixed(k, r) * pin_seed(l));
        }
        for (int i = max(0, r - 1); i <= min(n - 1, r + 1); i++) {
            Vec w{double(r == i - 1), double(r == i), double(r == i + 1)};
            auto capinfo = cap(i);
            int win = capinfo.winner, qw = q(i, win);
            double alpha = capinfo.alpha;
            int vw = velocity(i, win);
            double dalpha = model || !center(i)
                                ? 0
                                : (copysign(1., p[qw]) * seed[qw] - alpha * seed[vw]) / p[vw];
            for (int j = 0; j < d; j++) {
                Mixed m = mixed(i, j, w, alpha);
                for (int a = 0; a < 3; a++) {
                    b.add(m.jet[a] * seed[q(i, j) + a * n * d]);
                    b.add(m.limits[a] * seed[a ? acc(j) + (a - 1) * d : velocity(i, j)]);
                }
                b.add(m.alpha * dalpha);
                if (fixed[0])
                    b.add(m.left * pin_seed(0));
                if (fixed[n - 1])
                    b.add(m.right * pin_seed(n - 1));
            }
        }
        return -b.v;
    }
    D double dx(int i) { return pin(i) ? 2 * v(i) * pin_seed(i) : step[i]; }
    D double dv(int i) { return pin(i) ? pin_seed(i) : fixed[i] ? 0 : step[i] / (2 * v(i)); }
    D __noinline__ void tangent() {
        Sum total, sample;
        EACH(i, n) {
            reduced[i + 1] = dx(i);
            if (i + 1 < n) {
                double dt_i = -dt(i) / (v(i) + v(i + 1)) * (dv(i) + dv(i + 1)),
                       du = (dx(i + 1) - dx(i)) / h(i);
                reduced[n + 1 + i] = du;
                total.add(dt_i);
                sample.add(speed * (fraction - (i < segment_index)) * dt_i);
                if (i == segment_index)
                    sample.add(tau * dv(i) + .5 * tau * tau * du);
            }
            if (i && i < n - 1) {
                auto st = stencil(i);
                Vec a = st.basis(x + i), da = st.basis(dx(i - 1), dx(i), dx(i + 1));
                for (int j = 0; j < d; j++) {
                    int k = q(i, j);
                    Vec dz{seed[k], seed[k + n * d], seed[k + 2 * n * d]}, z = jet(i, j);
                    reduced[2 * n + (i - 1) * d + j] =
                        dv(i) * z.dot(a) + v(i) * (z.dot(da) + dz.dot(a));
                }
            }
        }
        double t = sum(total.v), s = sum(sample.v);
        if (!threadIdx.x) {
            reduced[0] = t;
            reduced[Y() - 1] = s;
        }
    }
    D __noinline__ double output_pull(int r) {
        double a = pin(r) ? 2 * v(r) : 1, b = pin(r) ? 1 : .5 / v(r), sigma = seed[Y() - 1];
        Sum g;
        g.add(a * seed[1 + r]);
        if (r == segment_index)
            g.add(b * tau * sigma);
        for (int i = max(0, r - 1); i <= min(n - 2, r); i++) {
            double dw = seed[0] + sigma * speed * (fraction - (i < segment_index));
            double du = seed[n + 1 + i] + (i == segment_index ? .5 * tau * tau * sigma : 0);
            g.add(-dw * dt(i) / (v(i) + v(i + 1)) * b);
            g.add(du * (r == i ? -a : a) / h(i));
        }
        for (int i = max(1, r - 1); i <= min(n - 2, r + 1); i++)
            if (!fixed[i]) {
                auto st = stencil(i);
                Vec basis = st.basis(x + i);
                for (int j = 0; j < d; j++) {
                    Vec z = jet(i, j);
                    g.add(seed[2 * n + (i - 1) * d + j] *
                          (v(i) * st.coeff(z)[r - i + 1] * a + (r == i ? b * z.dot(basis) : 0)));
                }
            }
        return g.v;
    }
    D __noinline__ void endpoint_pull(int i, double mixed_value) {
        int k = boundary(i);
        if (pin(i)) {
            int neighbor = i ? n - 2 : 1;
            double g = mixed_value + output_pull(i) - step[neighbor] * time_mixed(i ? n - 2 : 0, neighbor);
            reduced[k] = kind(i) == Box ? .5 * g : g;
            if (kind(i) == Box)
                reduced[k + 1] = .5 * g;
        } else {
            for (int a = 0; a < width(i); a++)
                reduced[k + a] = -step[i] * bound_mixed(i, k + a);
        }
    }
    D __noinline__ void adjoint() {
        Sum left, right;
        EACH(i, n) {
            Vec w{i ? step[i - 1] : 0, step[i], i + 1 < n ? step[i + 1] : 0};
            auto info = cap(i);
            Sum alpha;
            Vec basis = !center(i) ? Vec{} : stencil(i).basis(x + i);
            for (int j = 0; j < d; j++) {
                Mixed m = mixed(i, j, w, info.alpha);
                double direct = !center(i) ? 0 : v(i) * seed[2 * n + (i - 1) * d + j];
                for (int k = 0; k < 3; k++) {
                    int idx = q(i, j) + k * n * d;
                    reduced[idx] = direct * basis[k] - m.jet[k];
                    if (!k && node())
                        reduced[velocity(i, j)] = -m.limits.a;
                    else
                        aux[idx] = -m.limits[k];
                }
                alpha.add(m.alpha);
                left.add(-m.left);
                right.add(-m.right);
            }
            if (!model && center(i)) {
                int win = info.winner, idx = q(i, win);
                int vw = velocity(i, win);
                reduced[idx] -= alpha.v * copysign(1., p[idx]) / p[vw];
                double correction = alpha.v * info.alpha / p[vw];
                if (node())
                    reduced[vw] += correction;
                else
                    aux[idx] += correction;
            }
        }
        double l = sum(left.v), r = sum(right.v);
        if (!threadIdx.x) {
            endpoint_pull(0, l);
            endpoint_pull(n - 1, r);
        }
        __syncwarp();
        for (int j = node() ? d : 0; j < 3 * d; j++) {
            Sum g;
            EACH(i, n) g.add(aux[q(i, j % d) + j / d * n * d]);
            double a = sum(g.v);
            if (!threadIdx.x)
                reduced[j < d ? j : acc(j - d)] = a;
        }
    }
    D int run_product(bool reverse, double &res) {
        if (x[5 * n])
            return 1;
        bool bad = false;
        EACH(i, reverse ? Y() : P()) bad |= !isfinite((double)seed[i]);
        if (any(bad))
            return 2;
        if (!assemble(x, model ? Exact : Cap).valid)
            return 3;
        EACH(i, 3 * n) bands[i] = x[n + i];
        EACH(i, n) {
            scale[i] = x[4 * n + i];
            rhs[i] = fixed[i] ? 0 : reverse ? output_pull(i) : tangent_rhs(i);
            bad |= !isfinite(rhs[i]);
        }
        __syncwarp();
        if (any(bad))
            return 3;
        res = solve(0);
        if (!isfinite(res))
            return 3;
        if (reverse)
            adjoint();
        else
            tangent();
        __syncwarp();
        EACH(i, reverse ? P() : Y()) bad |= !isfinite((Real)reduced[i]);
        return any(bad) ? 4 : 0;
    }
};
extern "C" __global__ void jerk_products(Layout c, Product f, int mode) {
    extern __shared__ double shared[];
    int b = blockIdx.x, m = mode == 1 ? c.Y() : c.P(), error = 0;
    double *scratch = f.scratch + b * c.scratch(), *result = scratch + 14 * c.n + c.P();
    double res = 0;
    bool valid = f.status[b] == 0;
    if (valid) {
        Products w(c, f.state + b * c.state(), scratch, shared,
                   f.seed + b * (mode == 1 ? c.P() : c.Y()));
        error = w.run_product(mode != 1, res);
    }
    EACH(i, m) {
        double value = valid && !error ? result[i] : 0;
        if (mode == 3)
            result[i] = value;
        else
            f.output[b * m + i] = value;
    }
    if (!threadIdx.x) {
        f.errors[b] = error;
        f.residual[b] = res;
    }
}
extern "C" __global__ void batch_reduce(Layout c, Product f, int) {
    bool bad = false;
    for (int i = blockIdx.x * 32 + threadIdx.x; i < c.P(); i += 32 * c.batch) {
        Sum g;
        for (int b = 0; b < c.batch; b++)
            if (!f.status[b])
                g.add(f.scratch[b * c.scratch() + 14 * c.n + c.P() + i]);
        bool ok = isfinite((Real)g.v);
        bad |= !ok;
        f.output[i] = ok ? g.v : 0;
    }
    if (any(bad) && !threadIdx.x)
        f.errors[blockIdx.x] = 4;
}
