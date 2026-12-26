#ifdef REACH_FLOAT
using Real = float;
constexpr Real resolution = 0x1p-17f;
#define mul_down __fmul_rd
#define mul_up __fmul_ru
#define sub_down __fsub_rd
#define sub_up __fsub_ru
#define div_down __fdiv_rd
#define div_up __fdiv_ru
#define root sqrtf
#define lower __double2float_rd
#define upper __double2float_ru
#else
using Real = double;
constexpr Real resolution = 0x1p-46;
#define mul_down __dmul_rd
#define mul_up __dmul_ru
#define sub_down __dsub_rd
#define sub_up __dsub_ru
#define div_down __ddiv_rd
#define div_up __ddiv_ru
#define root sqrt
__device__ Real lower(double v) { return v; }
__device__ Real upper(double v) { return v; }
#endif

struct Params { unsigned batch, nodes, stride, width; };
struct Row { double a, b, lo, hi; };
struct Node { double span, begin, end; };
struct Plane { Real x, y, d; };
enum Pass { Positive, Negative, Backward, Forward };
enum Status { Ok, Infeasible, GreedyStop, Unbounded, Unresolved, Invalid };

__device__ Real inf() { return Real(__longlong_as_double(0x7ff0000000000000LL)); }

__device__ bool resolved(Real a, Real b) {
    return a == b || (isfinite(a) && isfinite(b) && fabs(a-b) <= resolution*(1+fabs(a)));
}

struct Range {
    Real lo, hi;
    __device__ bool empty() const { return lo > hi; }
    __device__ bool agrees(Range inner) const {
        if (empty() || inner.empty()) return empty() && inner.empty();
        return resolved(lo, inner.lo) && resolved(hi, inner.hi);
    }
    __device__ Range intersect(Range r) const {
        return {lo > r.lo ? lo : r.lo, hi < r.hi ? hi : r.hi};
    }
    __device__ void restrict_by(Real a, Real b, bool inner, bool &bad) {
        if (!isfinite(a) || !isfinite(b)) { bad = true; return; }
        if (a == 0) {
            if (b < 0) hi = -1;
            return;
        }
        Real v = (a > 0) == inner ? div_down(b,a) : div_up(b,a);
        if (!isfinite(v)) bad = true;
        if (a > 0 && v < hi) hi = v;
        if (a < 0 && v > lo) lo = v;
    }
};

__device__ Range bounds(const double *p, bool inner) {
    return inner ? Range{upper(p[0]),lower(p[1])} : Range{lower(p[0]),upper(p[1])};
}

struct Stage {
    const Row *rows;
    Node node;

    __device__ Plane plane(unsigned j, Pass pass, bool inner, Range other, bool &bad) const {
        if (j == 0) return {0,-1,-other.lo};
        if (j == 1) return {0,1,other.hi};
        Row r = rows[unsigned(node.begin)+(j-2)/2];
        double a = j&1 ? r.a : -r.a, b = j&1 ? r.b : -r.b, d = j&1 ? r.hi : -r.lo;
        if (isinf(d)) return {0,0,inf()};
        double x = b, y = a;
        if (pass == Negative) y = -a;
        if (pass == Forward || pass == Backward) {
            if (a != 0) {
                x = inner ? __fma_ru(node.span,b,-a) : __fma_rd(node.span,b,-a);
                d = inner ? __dmul_rd(node.span,d) : __dmul_ru(node.span,d);
            }
            if (pass == Forward) { double tmp = x; x = y; y = tmp; }
        }
        Plane p = inner ? Plane{upper(x),upper(y),lower(d)} : Plane{lower(x),lower(y),upper(d)};
        if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.d)) bad = true;
        return p;
    }

    __device__ Range project(Pass pass, Range x, Range other, bool inner, bool &bad) const {
        if (other.empty()) return {0,-1};
        unsigned count = 2+2*unsigned(node.end-node.begin);
        for (unsigned j=0; j<count && !x.empty(); ++j) {
            Plane p = plane(j,pass,inner,other,bad);
            if (isinf(p.d)) continue;
            if (p.y == 0) x.restrict_by(p.x,p.d,inner,bad);
            if (p.y >= 0) continue;
            for (unsigned k=1; k<count; ++k) {
                Plane q = plane(k,pass,inner,other,bad);
                if (q.y <= 0 || isinf(q.d)) continue;
                Real a = inner ? sub_up(mul_up(p.x,q.y),mul_down(q.x,p.y))
                               : sub_down(mul_down(p.x,q.y),mul_up(q.x,p.y));
                Real b = inner ? sub_down(mul_down(p.d,q.y),mul_up(q.d,p.y))
                               : sub_up(mul_up(p.d,q.y),mul_down(q.d,p.y));
                x.restrict_by(a,b,inner,bad);
            }
        }
        return x;
    }

    __device__ Range feasible(bool inner, bool &bad) const {
        Range all = {0,inf()};
        Range a = project(Positive,all,all,inner,bad);
        Range b = project(Negative,all,all,inner,bad);
        return a.empty() ? b : b.empty() ? a :
            Range{a.lo < b.lo ? a.lo : b.lo, a.hi > b.hi ? a.hi : b.hi};
    }

    __device__ Real successor(Real x, Range &envelope, Range next, Real ceiling,
                              bool &ties, bool &monotone, bool &bad) const {
        bool tied = false;
        Range best = {next.hi,ceiling};
        Real runner = inf();
        for (unsigned j=2; j<2+2*unsigned(node.end-node.begin); ++j) {
            Plane p = plane(j,Backward,true,next,bad);
            if (isinf(p.d) || p.y <= 0) continue;
            Plane q = plane(j,Backward,false,next,bad);
            if (q.y <= 0) { bad = true; return 0; }
            monotone &= p.x <= 0;
            Real low = div_down(sub_down(p.d,mul_up(p.x,p.x>0 ? envelope.hi : envelope.lo)),p.y);
            Real high = div_up(sub_up(q.d,mul_down(q.x,q.x>0 ? envelope.lo : envelope.hi)),q.y);
            if (low < best.lo) { runner = best.lo; best.lo = low; }
            else if (low < runner) runner = low;
            if (high < best.hi) best.hi = high;
            Real y = div_down(sub_down(p.d,mul_up(p.x,x)),p.y);
            if (!isfinite(y) || !isfinite(low) || !isfinite(high)) bad = true;
            if (y < next.hi) { next.hi = y; tied = false; }
            else if (y == next.hi) tied = true;
        }
        if (runner <= best.hi && isfinite(runner) &&
            !(tied && best.lo == best.hi && runner == best.lo)) bad = true;
        ties |= tied;
        if (next.empty() || !resolved(best.lo,next.hi) || !resolved(best.hi,next.hi)) bad = true;
        if (next.hi == 0 && best.hi > 0) bad = true;
        envelope = best;
        return next.hi;
    }
};

extern "C" __global__ void reachability(const double *input, Real *output, Params p) {
    unsigned lane = blockIdx.x*blockDim.x + threadIdx.x;
    if (lane >= p.batch) return;
    unsigned n = p.nodes;
    const double *data = input + lane*p.stride;
    const Node *nodes = (const Node *)(data+4);
    const Row *rows = (const Row *)(nodes+n);
    Real *out = output + lane*p.width;
    for (unsigned j=0; j<p.width; ++j) out[j] = 0;
    out[0] = Invalid;
    for (unsigned i=0; i<4; i+=2)
        if (!(data[i]>=0 && isfinite(data[i]) && data[i+1]>=data[i])) return;
    double begin = 0;
    for (unsigned i=0; i<n; ++i) {
        Node node = nodes[i];
        if (i+1<n && !(node.span>0 && isfinite(node.span))) return;
        if (!(node.begin==begin && node.end>=begin && node.end<=(p.stride-4-3*n)/4
                && node.end==unsigned(node.end))) return;
        for (unsigned j=unsigned(begin); j<unsigned(node.end); ++j) {
            Row r = rows[j];
            if (!isfinite(r.a) || !isfinite(r.b) || !(r.lo<=r.hi && r.lo<inf() && r.hi>-inf())
                || (i+1==n && r.a!=0)) return;
        }
        begin = node.end;
    }
    out[0] = Unresolved;
    out[1] = -1;
    out[2] = 1;
    Range *X = (Range *)(out+6), *K = X+n, *L = K+n, *inner = L+n;
    Real *x = (Real *)(inner+n), *u = x+n;
    Range all = {0,inf()};
    bool bad = false;
    for (unsigned i=n; i-- > 0;) {
        Stage s = {rows,nodes[i]};
        X[i] = s.feasible(false,bad);
        L[i] = s.feasible(true,bad);
        if (!X[i].agrees(L[i])) return;
        if (i == n-1) {
            K[i] = X[i].intersect(bounds(data+2,false));
            inner[i] = L[i].intersect(bounds(data+2,true));
        } else {
            K[i] = s.project(Backward,X[i],K[i+1],false,bad);
            inner[i] = s.project(Backward,all,inner[i+1],true,bad);
        }
        if (!K[i].agrees(inner[i])) return;
    }
    Range inside = L[0].intersect(bounds(data,true));
    L[0] = X[0].intersect(bounds(data,false));
    if (!L[0].agrees(inside)) return;
    for (unsigned i=1; i<n; ++i) {
        Stage s = {rows,nodes[i-1]};
        inside = s.project(Forward,L[i],inside,true,bad);
        L[i] = s.project(Forward,X[i],L[i-1],false,bad);
        if (!L[i].agrees(inside)) return;
    }
    if (bad) return;
    if (K[0].intersect(L[0]).empty()) {
        out[0] = Infeasible; out[2] = 0; return;
    }
    Range first = inner[0].intersect(bounds(data,true));
    if (first.empty()) return;
    Real current = first.hi, seconds = 0;
    Range envelope = {current, K[0].intersect(L[0]).hi};
    bool ties = false, monotone = true;
    if (isinf(current)) { x[0] = current; out[0] = Unbounded; out[1] = out[2] = 0; return; }
    x[0] = current;
    for (unsigned i=0; i+1<n; ++i) {
        Stage s = {rows,nodes[i]};
        Range previous = envelope;
        Real y = s.successor(current,envelope,inner[i+1],K[i+1].hi,ties,monotone,bad);
        out[3] = ties;
        if (bad) return;
        if (isinf(y) || (current == 0 && y == 0)) {
            out[0] = isinf(y) ? Unbounded : GreedyStop;
            out[1] = i; out[2] = 0; return;
        }
        Real span = Real(nodes[i].span);
        if (!(span > 0 && isfinite(span))) return;
        Real time = span / (root(current)+root(y));
        seconds += time;
        u[i] = (y-current)/span;
        Real dl = sub_down(envelope.lo,previous.hi), dh = sub_up(envelope.hi,previous.lo);
        Real sl = lower(nodes[i].span), sh = upper(nodes[i].span);
        if (!(sl > 0) || !isfinite(sh)) return;
        Real ulo = div_down(dl,dl < 0 ? sl : sh), uhi = div_up(dh,dh > 0 ? sl : sh);
        if (!resolved(u[i],ulo) || !resolved(u[i],uhi)) return;
        if (!(time > 0) || !isfinite(seconds) || !isfinite(u[i])) return;
        x[i+1] = current = y;
    }
    out[0] = Ok; out[2] = 0; out[4] = monotone; out[5] = seconds;
}
