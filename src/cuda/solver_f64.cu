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

__device__ Status sweep(double *data, double *x, Layout p, bool bounded = false) {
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
        if (bounded && isinf(range.hi)) return Unresolved;
        x[i] = range.midpoint();
        if (!isfinite(x[i]) || x[i] < 0) return Unresolved;
        strict &= nodes[3*i] >= 0 || x[i] >= 0x1p-1022;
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

using Index = unsigned;
struct Params { Index batch, n, stride, width; };
struct Node {
    double x, trial, g, scale, diag, off, pivot, lower;
    union { double gradient_tail; double rhs; };
    double step, time, cross;
    __device__ void add(double gradient, double curvature) {
        double sum = g+gradient;
        gradient_tail += sum_error(g,gradient,sum);
        g = sum;
        scale += fabs(gradient);
        diag += curvature;
    }
};

enum Result { Success, Unsupported, Numerical, Stalled, IterationLimit, PrecisionLimit, IllConditioned };
constexpr double tolerance = 1e-9;
constexpr double minimum = 0x1p-1022;

static_assert(sizeof(Node) == 12*sizeof(double));

__device__ bool psd(double a,double b,double c) {
    if (a<0 || c<0) return false;
    if (!b) return true;
    if (!a || !c) return false;
    int ea,eb,ec;
    a=frexp(a,&ea);
    b=frexp(fabs(b),&eb);
    c=frexp(c,&ec);
    int shift=ea+ec-2*eb;
    if (shift>1) return true;
    if (shift< -1) return false;
    a*=shift>0 ? 2. : shift<0 ? .5 : 1.;
    double ac=a*c,bb=b*b;
    return ac==bb ? __fma_rn(a,c,-ac)>=__fma_rn(b,b,-bb) : ac>bb;
}

struct Chain {
    double *cost;
    Index n, capacity;
    double *data, *rows, *seed;
    Node *v;

    __device__ Chain(double *s, Params p)
        : cost((p.stride-2-18*p.n)%11 ? s+p.stride-1-11*p.n : nullptr),
          n(p.n), capacity((p.stride - 2 - 18*n)/11-(cost?n:0)), data(s+2), rows(data+3*n),
          seed(rows+5*capacity+2*n+6*capacity), v((Node *)(seed+n)) {}

    __device__ bool free_node(Index i) const { return data[3*i] < 0; }
    __device__ double span(Index i) const { return data[3*i+1]; }
    __device__ Index begin(Index i) const { return Index(data[3*i+2]); }
    __device__ Status initialize() {
        return sweep(data, seed, {1,n,0,capacity}, true);
    }
    __device__ void restore(const double *x) {
        for (Index i=0; i<n; ++i) v[i].x = x[i];
    }
    __device__ bool minimum_time() const {
        if (!cost) return true;
        if (cost[0] != 1) return false;
        for (Index j=1; j<=5*(n-1); ++j)
            if (cost[j]) return false;
        return true;
    }
};

__device__ double coefficient(double a, double b, double span, Index at, Index k) {
    if (at != k) b = 0;
    if (a == 0) return b;
    double signed_a = k ? a : -a;
    if (b == 0) {
        double ratio = signed_a/span;
        return fabs(ratio) >= minimum ? ratio : nan("");
    }
    int exponent;
    double h = frexp(span,&exponent);
    double scaled = ldexp(signed_a,-exponent);
    if (!(fabs(scaled) >= minimum && isfinite(scaled))
        || (fabs(scaled) == minimum && ldexp(scaled,exponent) != signed_a)) return nan("");
    double numerator = __fma_rn(b,h,scaled);
    if (fabs(numerator) < minimum && (__fma_rd(b,h,scaled) != 0 || __fma_ru(b,h,scaled) != 0))
        return nan("");
    return numerator/h;
}

__device__ CostNumber cost_gradient(Chain c,const double *cost,Index i,bool midpoint=false){
    return nodal_gradient(cost,i,c.n,[&](Index j){return c.span(j);},[&](Index j){
        double x=c.v[j].x;
        return midpoint?x+.5*(c.v[j].trial-x):x;
    });
}

struct RowValue {
    double center, tail, uncertainty;

    __device__ RowValue(const double *r, double span, double x, double y)
        : RowValue(r,span,x,y,Index(r[4])) {}

    __device__ RowValue(const double *r, double span, double x, double y, Index at) {
        double delta = y-x, u = delta/span;
        double remainder = (__fma_rn(-u,span,delta)+sum_error(y,-x,delta))/span;
        double state = at ? y : x;
        double slope = r[0]*u, offset = r[1]*state;
        double sum = slope+offset;
        double correction = sum_error(slope,offset,sum)+__fma_rn(r[0],u,-slope)
                          + __fma_rn(r[1],state,-offset)+r[0]*remainder;
        center = sum+correction;
        tail = sum_error(sum,correction,center);
        uncertainty = 0x1p-99*fmax(fabs(slope),fabs(offset))
                    + 0x1p-1070*(1+fabs(r[0])+fabs(r[0]/span));
    }

    __device__ double minus(double bound) const {
        double d = center-bound;
        return d+(sum_error(center,-bound,d)+tail);
    }
};

struct Slacks {
    double low, high;
    __device__ Slacks(const RowValue &v, const double *r)
        : low(v.minus(r[2])), high(-v.minus(r[3])) {}

    __device__ bool resolved(double uncertainty) const {
        return low >= minimum && high >= minimum && isfinite(low) && isfinite(high)
            && uncertainty <= 0x1p-40*fmin(low,high);
    }
};

__device__ bool assemble(Chain c, double mu, double &seconds, double &residual, Result &failure, bool leading_step) {
    Node *v = c.v;
    seconds = residual = 0;
    for (Index i=0; i<c.n; ++i) {
        double x = v[i].x;
        v[i] = {};
        v[i].gradient_tail = 0;
        v[i].x = x;
        if (c.free_node(i)) v[i].add(-mu/x,mu/x/x);
        else v[i].diag = 1;
    }
    for (Index i=0; i+1<c.n; ++i) {
        double speed[] = {sqrt(v[i].x),sqrt(v[i+1].x)};
        double sum = speed[0]+speed[1], t = c.span(i)/sum;
        if (!(t >= minimum)) return false;
        seconds += t;
        for (Index k=0; k<2; ++k) {
            Node &p = v[i+k];
            if (p.x == 0) continue;
            double g = .5*t/sum/speed[k];
            if (!(g >= minimum && isfinite(g))) return false;
            p.time -= g;
            if (!c.free_node(i+k)) continue;
            if (c.cost) g*=c.cost[0];
            p.add(-g,g*(.5/p.x+1./speed[k]/sum));
            if (speed[1-k] > 0) {
                double mixed = g/speed[1-k]/sum;
                if (!c.free_node(i+1-k)) v[i].cross = mixed;
                else if (!k) v[i].off = mixed;
            }
        }
    }
    for (Index i=0; i+1<c.n; ++i) {
        for (Index j=c.begin(i); j<c.begin(i+1); ++j) {
            const double *r = c.rows+5*j;
            RowValue value(r,c.span(i),v[i].x,v[i+1].x);
            Slacks slack(value,r);
            if (!slack.resolved(value.uncertainty)) {
                failure = PrecisionLimit;
                return false;
            }
            double coeff[2];
            for (Index k=0; k<2; ++k) {
                coeff[k] = coefficient(r[0],r[1],c.span(i),Index(r[4]),k);
                if (!isfinite(coeff[k])) {
                    failure = PrecisionLimit;
                    return false;
                }
            }
            for (Index side=0; side<2; ++side) {
                double d[2];
                for (Index k=0; k<2; ++k) {
                    d[k] = coeff[k]/(side ? slack.high : slack.low);
                    if (c.free_node(i+k)) v[i+k].add((side ? mu : -mu)*d[k],mu*d[k]*d[k]);
                }
                if (c.free_node(i) && c.free_node(i+1)) v[i].off += mu*d[0]*d[1];
                else if (v[i].x && v[i+1].x) v[i].cross += mu*d[0]*d[1];
            }
        }
    }
    if (c.cost) {
        for (Index i=0;i<c.n;++i) {
            if (!c.free_node(i)) continue;
            Node &p=v[i];
            CostNumber diag(0);
            if (i) diag=CostNumber(c.cost[1+5*(i-1)]).divide(c.span(i-1)).divide(c.span(i-1));
            if (i+1<c.n) diag=diag.add(StageCost(c.cost+1+5*i,c.span(i)).ll());
            p.add(cost_gradient(c,c.cost,i).value(p.scale,0x1p-42),diag.value(p.diag,0x1p-42));
            if (!isfinite(p.g) || !isfinite(p.diag)) {
                failure=PrecisionLimit;
                return false;
            }
        }
        for (Index i=0;i+1<c.n;++i) {
            double scale=sqrt(v[i].diag)*sqrt(v[i+1].diag);
            double mixed=StageCost(c.cost+1+5*i,c.span(i)).lr().value(scale,0x1p-42);
            if (!isfinite(mixed)) {failure=PrecisionLimit;return false;}
            if (c.free_node(i) && c.free_node(i+1)) v[i].off+=mixed;
            else v[i].cross+=mixed;
        }
    }
    for (Index i=0; i<c.n; ++i) {
        Node &p = v[i];
        double leading = p.g;
        p.g += p.gradient_tail;
        p.rhs = leading_step ? -leading : -p.g;
        if (!(p.diag >= minimum && isfinite(p.diag) && isfinite(p.g) && isfinite(p.scale)
              && isfinite(p.off) && isfinite(p.cross) && isfinite(p.time))) return false;
        if (c.free_node(i) && !p.scale) return false;
        if (p.scale) residual = fmax(residual,fabs(p.g)/p.scale);
        p.diag = sqrt(p.diag);
    }
    return isfinite(seconds);
}

__device__ bool substitute(Node *v, Index n) {
    for (Index i=1; i<n; ++i)
        v[i].step = __fma_rn(-v[i].lower,v[i-1].step,v[i].step);
    for (Index i=n; i-- > 0;) {
        v[i].step /= v[i].pivot;
        if (i+1<n) v[i].step = __fma_rn(-v[i+1].lower,v[i+1].step,v[i].step);
        if (!isfinite(v[i].step)) return false;
    }
    return true;
}

__device__ bool factor(Node *v, Index n) {
    double sign = 1, norm = 1, inverse = 0, floor = 1;
    for (Index i=0; i<n; ++i) {
        Node &p = v[i];
        double prev = i ? v[i-1].off : 0;
        p.lower = i ? prev/v[i-1].pivot : 0;
        p.pivot = __fma_rn(-p.lower,prev,1.);
        floor = __fma_rd(-__ddiv_ru(fabs(prev),floor),fabs(prev),1.);
        if (!(floor > 0x1p-49 && p.pivot > 0)) return false;
        if (i+1<n) {
            double e = p.off/p.diag/v[i+1].diag;
            if (p.off && !(fabs(e) >= minimum && fabs(e) < 1)) return false;
            p.off = e;
        }
        norm = fmax(norm,1+fabs(prev)+fabs(p.off));
        if (prev > 0) sign = -sign;
        p.step = sign;
    }
    if (!substitute(v,n)) return false;
    for (Index i=0; i<n; ++i) inverse = fmax(inverse,fabs(v[i].step));
    return norm*inverse <= 0x1p26;
}

__device__ bool solve(Node *v, Index n) {
    for (Index i=0; i<n; ++i) {
        v[i].step = v[i].rhs/v[i].diag;
        if (v[i].rhs && !(fabs(v[i].step) >= minimum)) return false;
    }
    if (!substitute(v,n)) return false;
    double error = 0, scale = 0;
    for (Index i=0; i<n; ++i) {
        double b = v[i].rhs/v[i].diag;
        double r = v[i].step-b;
        if (i) r += v[i-1].off*v[i-1].step;
        if (i+1<n) r += v[i].off*v[i+1].step;
        if (!isfinite(r)) return false;
        error = fmax(error,fabs(r));
        scale = fmax(scale,fmax(fabs(b),fabs(v[i].step)));
    }
    if (error > 0x1p-45*scale) return false;
    for (Index i=0; i<n; ++i) {
        double x = v[i].step/v[i].diag;
        if (!isfinite(x) || (v[i].step && fabs(x)<minimum)) return false;
        v[i].step = x;
    }
    return true;
}

__device__ double log_ratio(double delta) {
    if (!(delta > -1 && isfinite(delta))) return nan("");
    int exponent = 0;
    if (delta < -0.25 || delta > 0.375) {
        double mantissa = frexp(1+delta,&exponent);
        if (mantissa < 0x1.6a09e667f3bcdp-1) {
            mantissa *= 2;
            --exponent;
        }
        delta = mantissa-1;
    }
    double z = delta/(2+delta), square = z*z;
    double polynomial = 1./23;
    #pragma unroll
    for (int k=21; k>=1; k-=2) polynomial = __fma_rn(square,polynomial,1./k);
    return __fma_rn(2*z,polynomial,exponent*0x1.62e42fefa39efp-1);
}

__device__ bool search(Chain c, double mu, double alpha) {
    Node *v = c.v;
    double slope = 0, change = 0;
    for (Index i=0; i<c.n; ++i) {
        Node &p = v[i];
        p.trial = __fma_rn(alpha,p.step,p.x);
        if (!isfinite(p.trial) || (c.free_node(i) && p.trial < minimum)) return false;
        slope += p.g*(p.trial-p.x);
    }
    if (!(slope < 0 && isfinite(slope))) return false;
    for (Index i=0; i+1<c.n; ++i) {
        double old = 0, next = 0, delta = 0;
        for (Index k=i; k<=i+1; ++k) {
            double a = sqrt(v[k].x), b = sqrt(v[k].trial);
            old += a;
            next += b;
            if (v[k].x != v[k].trial) delta += (v[k].trial-v[k].x)/(a+b);
        }
        change -= (c.cost?c.cost[0]:1.)*(c.span(i)/old*(delta/next));
    }
    if (c.cost) for (Index i=0;i<c.n;++i) {
        double dx=v[i].trial-v[i].x;
        if (dx) change=__fma_rn(dx,cost_gradient(c,c.cost,i,true).value(v[i].scale,0x1p-42),change);
    }
    for (Index i=0; i<c.n; ++i)
        if (c.free_node(i)) change -= mu*log_ratio((v[i].trial-v[i].x)/v[i].x);
    for (Index i=0; i+1<c.n; ++i) {
        for (Index j=c.begin(i); j<c.begin(i+1); ++j) {
            const double *r = c.rows+5*j;
            bool strict = true;
            if (!certify(r,c.span(i),v[i].trial,v[i+1].trial,strict) || !strict) return false;
            Slacks slack(RowValue(r,c.span(i),v[i].x,v[i+1].x),r);
            RowValue step(r,c.span(i),v[i].trial-v[i].x,v[i+1].trial-v[i+1].x);
            change -= mu*(log_ratio(step.center/slack.low)+log_ratio(-step.center/slack.high));
        }
    }
    return isfinite(change) && change <= 1e-4*slope;
}

__device__ bool coupled_bounds(Chain c) {
    for (Index i=0; i+1<c.n; ++i) {
        for (Index j=c.begin(i); j<c.begin(i+1); ++j) {
            const double *r = c.rows+5*j;
            if (r[0] && coefficient(r[0],r[1],c.span(i),Index(r[4]),Index(r[4])))
                return true;
        }
    }
    return false;
}

__device__ Result newton(Chain c, double target, double *out) {
    if (!(target >= minimum && isfinite(target))) return Unsupported;
    c.restore(c.seed);
    double *center = c.rows+5*c.capacity;
    double *stalled = center+c.n;
    double stalled_residual = 0;
    double centered = 0, intermediate = 0, retry = 0;
    double mu = target < 1e-3 ? fmin(.02,target*16384) : target;
    if (mu > target && mu < .02) {
        if (!c.minimum_time()) retry = .02;
        else if (coupled_bounds(c)) {
            intermediate = mu;
            mu = .02;
        }
    }
    bool leading_step = false;
    for (Index iter=0;;) {
        if (iter == 100) mu = target;
        double time, residual;
        Result failure = Numerical;
        if (assemble(c,mu,time,residual,failure,leading_step)) {
            if (iter == 100 && stalled_residual && residual > stalled_residual) {
                c.restore(stalled);
                stalled_residual = 0;
                continue;
            }
            if (mu > target && residual <= .05) {
                if (intermediate) {
                    retry = intermediate;
                    intermediate = 0;
                }
                centered = mu;
                for (Index i=0; i<c.n; ++i) center[i] = c.v[i].x;
                mu = fmax(target,.125*mu);
                continue;
            }
            failure = IllConditioned;
            if (factor(c.v,c.n)) {
                bool converged = residual <= tolerance;
                if (converged && (residual <= 0x1p-45 || iter == 100)) {
                    out[1] = time;
                    out[2] = residual;
                    out[3] = iter;
                    return Success;
                }
                if (iter == 100) return IterationLimit;
                if (solve(c.v,c.n)) {
                    double alpha = 1;
                    while (alpha > 0x1p-64 && !search(c,mu,alpha)) alpha *= .5;
                    if (alpha > 0x1p-64) {
                        for (Index i=0; i<c.n; ++i) c.v[i].x = c.v[i].trial;
                        ++iter;
                        continue;
                    }
                    if (converged) {
                        out[1] = time;
                        out[2] = residual;
                        out[3] = iter;
                        return Success;
                    }
                    if (mu == target && retry && c.minimum_time()) {
                        stalled_residual = residual;
                        for (Index i=0; i<c.n; ++i) stalled[i] = c.v[i].x;
                    }
                    failure = PrecisionLimit;
                }
            }
        }
        if (mu == target) {
            if (iter == 100 || (failure != IllConditioned && failure != PrecisionLimit)) return failure;
            if (retry) {
                mu = retry;
                retry = centered = 0;
            } else if (!leading_step && target < 1e-3 && (!c.minimum_time() || coupled_bounds(c))) {
                leading_step = true;
            } else return failure;
            c.restore(c.seed);
        } else if (centered) {
            c.restore(center);
            mu += .5*(centered-mu);
            centered = 0;
        } else if (intermediate) {
            for (Index i=0; i<c.n; ++i) {
                double x = c.v[i].x;
                c.v[i].x = c.seed[i];
                c.seed[i] = x;
            }
            mu = intermediate;
            intermediate = 0;
            retry = target;
        } else {
            mu = target;
        }
    }
}

__device__ void clear(double *p, Index n) {
    for (Index i=0; i<n; ++i) p[i] = 0;
}

extern "C" __global__ void forward(double *state, double *output, Params p) {
    Index lane = blockIdx.x*blockDim.x+threadIdx.x;
    if (lane >= p.batch) return;
    double *s = state+lane*p.stride, *out = output+lane*p.width;
    Chain c(s,p);
    clear(out,p.width);
    Result status = Success;
    if (!(s[0] >= minimum && isfinite(s[0]))) status = Unsupported;
    else if (s[1] == 0) {
        Status phase = c.initialize();
        if (phase != Feasible) status = phase == Unresolved ? PrecisionLimit : Unsupported;
    } else if (s[1] != 1) status = Unsupported;
    if (status == Success) status = newton(c,s[0],out);
    out[0] = status;
    if (status != Success) clear(s,p.stride);
    else {
        s[1] = 2;
        for (Index i=0; i<c.n; ++i) out[4+i] = c.v[i].x;
    }
}

struct Mixed {
    double x, y, gap, low, high, span, a, b, barrier;
    Index at;

    __device__ Mixed(const double *r, double h, double x, double y, double mu)
        : x(x), y(y), span(h), a(r[0]), b(r[1]), barrier(mu), at(Index(r[4])) {
        RowValue value(r,h,x,y);
        Slacks slack(value,r);
        low = slack.low;
        high = slack.high;
        double dl = value.center-r[2], dt = value.center-r[3];
        gap = mu*((dl+dt)+(sum_error(value.center,-r[2],dl)
                +sum_error(value.center,-r[3],dt)+2*value.tail))/low/high;
    }

    __device__ double tangent(Index k, const double *d) const {
        double c = coefficient(a,b,span,at,k);
        double dc = coefficient(d[0],d[1],span,at,k);
        RowValue direction(d,span,x,y,at);
        double dl = direction.minus(d[2]), dt = direction.minus(d[3]);
        if (direction.uncertainty > 0x1p-40*fmin(fmax(low,fabs(dl)),fmax(high,fabs(dt))))
            return nan("");
        double lower = barrier*(c/low)*(dl/low);
        double upper = barrier*(c/high)*(dt/high);
        return __fma_rn(gap,dc,lower+upper);
    }
};

__device__ bool product(Chain c, double mu, double *d, double *loss, bool reverse) {
    Node *v = c.v;
    for (Index i=0; i<c.n; ++i) {
        double rhs = 0;
        if (reverse) {
            double left = i ? loss[c.n+i-1]/c.span(i-1) : 0;
            double right = i+1<c.n ? loss[c.n+i]/c.span(i) : 0;
            double edges = left-right;
            rhs = __fma_rn(loss[2*c.n-1],v[i].time,loss[i]);
            rhs = (rhs+edges)+(sum_error(left,-right,edges)+sum_error(rhs,edges,rhs+edges));
            d[i] = !c.free_node(i) && v[i].x > 0 ? rhs : 0;
        } else if (d[i] && (c.free_node(i) || !v[i].x)) return false;
        v[i].rhs = c.free_node(i) ? rhs : 0;
    }
    if (reverse && !solve(v,c.n)) return false;
    for (Index i=0; i+1<c.n; ++i) {
        for (Index k=0; k<2; ++k) {
            Index l = i+k, r = i+1-k;
            if (!c.free_node(l) || c.free_node(r) || !v[r].x) continue;
            if (reverse) d[r] = __fma_rn(-v[l].step,v[i].cross,d[r]);
            else v[l].rhs = __fma_rn(-d[r],v[i].cross,v[l].rhs);
        }
        for (Index j=c.begin(i); j<c.begin(i+1); ++j) {
            Mixed m(c.rows+5*j,c.span(i),v[i].x,v[i+1].x,mu);
            double *row = d+c.n+4*j;
            if (reverse) clear(row,4);
            for (Index k=0; k<2; ++k) {
                if (!c.free_node(i+k)) continue;
                Node &p = v[i+k];
                if (reverse) {
                    #pragma unroll
                    for (Index col=0; col<4; ++col) {
                        double basis[4] = {};
                        basis[col] = 1;
                        row[col] = __fma_rn(-p.step,m.tangent(k,basis),row[col]);
                    }
                } else p.rhs -= m.tangent(k,row);
            }
        }
    }
    if (c.cost) {
        double *w=d+c.n+4*c.capacity;
        if (reverse) w[0]=0;
        for (Index i=0;i<c.n;++i) {
            if (!c.free_node(i)) continue;
            if (reverse) w[0]-=v[i].step*v[i].time;
            else {
                v[i].rhs-=w[0]*v[i].time;
                double scale=fmax(fabs(v[i].rhs),v[i].scale*0x1p-12);
                v[i].rhs-=cost_gradient(c,w,i).value(scale,0x1p-42);
            }
        }
        if (reverse) for (Index i=0;i+1<c.n;++i) {
            double *q=w+1+5*i;
            double h=c.span(i),x=v[i].x,u=(v[i+1].x-x)/h;
            double a=(v[i].step-v[i+1].step)/h,b=-v[i].step;
            q[0]=a*u;
            q[2]=b*x; q[3]=a; q[4]=b;
            q[1]=mixed_cost(q,v[i].step,v[i+1].step,x,v[i+1].x,h,0x1p-42);
        }
    }
    if (reverse) return true;
    if (!solve(v,c.n)) return false;
    double time = 0;
    for (Index i=0; i<c.n; ++i) {
        loss[i] = v[i].step+d[i];
        time = __fma_rn(loss[i],v[i].time,time);
        if (i) loss[c.n+i-1] = (loss[i]-loss[i-1])/c.span(i-1);
    }
    loss[2*c.n-1] = time;
    return true;
}

extern "C" __global__ void products(double *state, double *output, Params p) {
    Index lane = blockIdx.x*blockDim.x+threadIdx.x;
    if (lane >= p.batch) return;
    double *s = state+lane*p.stride, *io = output+lane*p.width;
    if (!io[0]) return;
    bool reverse = io[0] == 2;
    bool ok = s[1] == 2 && (reverse || io[0] == 1);
    for (Index i=1; i<p.width && ok; ++i) ok = isfinite(io[i]);
    if (ok) ok = product(Chain(s,p),s[0],io+1,io+p.width-2*p.n,reverse);
    for (Index i=1; i<p.width && ok; ++i) ok = isfinite(io[i]);
    if (ok) io[0] = 1;
    else clear(io,p.width);
}

struct GridPoint { double kind, span, begin; };
struct DeviceLayout { double mu, inputs, fixed_count; };

__device__ void pack_chain(double *state, const double *input, const DeviceLayout &layout, Params p) {
    Index lane = blockIdx.x*blockDim.x+threadIdx.x;
    if (lane >= p.batch) return;
    double *s = state+lane*p.stride;
    clear(s,p.stride);
    Chain c(s,p);
    const GridPoint *grid = (const GridPoint *)(&layout+1);
    const double *ends = (const double *)(grid+p.n);
    const double *src = input+lane*Index(layout.inputs);
    for (Index i=0; i<p.n; ++i) {
        double kind = grid[i].kind;
        double fixed = kind > 0 ? src[Index(kind)-1] : kind < 0 ? 0 : -1;
        if (kind > 0 && !(fixed >= minimum && isfinite(fixed))) { clear(s,p.stride); return; }
        c.data[3*i] = fixed;
        c.data[3*i+1] = grid[i].span;
        c.data[3*i+2] = grid[i].begin;
    }
    for (Index j=0; j<c.capacity; ++j) {
        double *row = c.rows+5*j;
        for (Index k=0; k<4; ++k) {
            row[k] = src[Index(layout.fixed_count)+4*j+k];
            if (!isfinite(row[k])) { clear(s,p.stride); return; }
        }
        if (!(row[2] < row[3])) { clear(s,p.stride); return; }
        row[4] = Index(ends[j])&1;
    }
    if (c.cost) {
        const double *weights=src+Index(layout.fixed_count)+4*c.capacity;
        for (Index j=0;j<1+5*(p.n-1);++j) {
            if (!isfinite(weights[j])) return;
            c.cost[j]=weights[j];
        }
        if (weights[0]<0) return;
        for (Index j=1;j<1+5*(p.n-1);j+=5)
            if (!psd(weights[j],weights[j+1],weights[j+2])) return;
    }
    if (c.initialize() == Feasible) {
        s[0] = layout.mu;
        s[1] = 1;
    } else clear(s,p.stride);
}

extern "C" __global__ void pack_and_phase_one(double *state, const double *input,
        const DeviceLayout &layout, Params p, void *) {
    pack_chain(state,input,layout,p);
}
extern "C" __global__ void pack_small(double *state, const double *input,
        const DeviceLayout &layout, Params p) {
    pack_chain(state,input,layout,p);
}
extern "C" __global__ void pack_single(double *state, const double *input,
        const DeviceLayout &layout, Params p) {
    pack_chain(state,input,layout,p);
}

extern "C" __global__ void unpack_forward(double *output, bool *mask, const double *result,
        const double *input, const DeviceLayout &layout, Params p, double *state) {
    Index lane = blockIdx.x*blockDim.x+threadIdx.x;
    if (lane >= p.batch) return;
    double *s = state+lane*p.stride, *dst = output+lane*2*p.n;
    const double *out = result+lane*p.width;
    Chain c(s,p);
    bool ok = s[1] == 2 && out[0] == Success && out[2] <= tolerance
           && isfinite(out[1]) && out[1] > 0 && s[0] == layout.mu;
    for (Index i=0; i<p.n && ok; ++i) {
        dst[i] = out[4+i];
        ok = dst[i] == c.v[i].x;
        if (i) {
            dst[p.n+i-1] = (dst[i]-dst[i-1])/c.span(i-1);
            ok &= isfinite(dst[p.n+i-1]);
        }
    }
    dst[2*p.n-1] = out[1];
    if (!ok) {
        clear(s,p.stride);
        for (Index i=0; i<2*p.n; ++i) dst[i] = nan("");
    }
    mask[lane] = ok;
}

extern "C" __global__ void pack_vjp(double *scratch, const double *loss, const bool *mask, Params p) {
    Index lane = blockIdx.x*blockDim.x+threadIdx.x;
    if (lane >= p.batch) return;
    double *io = scratch+lane*p.width;
    clear(io,p.width);
    bool zero = true;
    for (Index i=0; i<2*p.n; ++i) {
        double x = loss[lane*2*p.n+i];
        io[p.width-2*p.n+i] = x;
        zero &= x == 0;
    }
    if (mask[lane]) io[0] = 2;
    else if (!zero) io[1] = nan("");
}

extern "C" __global__ void unpack_vjp(double *grad, const double *scratch, const bool *mask,
        const DeviceLayout &layout, Params p) {
    Index lane = blockIdx.x*blockDim.x+threadIdx.x;
    if (lane >= p.batch) return;
    const double *io = scratch+lane*p.width;
    const GridPoint *grid = (const GridPoint *)(&layout+1);
    double *dst = grad+lane*Index(layout.inputs);
    if (!mask[lane] || io[0] != 1) {
        for (Index i=0; i<Index(layout.inputs); ++i) dst[i] = mask[lane] ? nan("") : io[1];
        return;
    }
    for (Index i=0; i<p.n; ++i)
        if (grid[i].kind>0) dst[Index(grid[i].kind)-1] = io[1+i];
    for (Index i=Index(layout.fixed_count); i<Index(layout.inputs); ++i)
        dst[i] = io[1+p.n+i-Index(layout.fixed_count)];
}
