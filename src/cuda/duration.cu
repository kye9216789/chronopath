
#ifdef REACH_FLOAT
constexpr Real time_tol = 0x1p-20f;
constexpr Real jump_tol = 0x1p-9f;
#else
constexpr Real time_tol = 0x1p-49;
constexpr Real jump_tol = duration_resolution;
#endif

__device__ bool physical_rows(const Row *rows, Node node, double x, double y, double u) {
    double dl = 0, dh = 0;
    if (node.span > 0) {
        dl = __ddiv_rd(__dsub_rd(y,x),node.span);
        dh = __ddiv_ru(__dsub_ru(y,x),node.span);
    }
    if (!isfinite(dl) || !isfinite(dh) || !isfinite(u)) return false;
    if (u < dl) dl = u;
    if (u > dh) dh = u;
    for (unsigned j=unsigned(node.begin); j<unsigned(node.end); ++j) {
        Row r = rows[j];
        double l = __fma_rd(r.a,r.a<0 ? dh : dl,__dmul_rd(r.b,x));
        double h = __fma_ru(r.a,r.a<0 ? dl : dh,__dmul_ru(r.b,x));
        if (!(l>=r.lo && h<=r.hi)) return false;
    }
    return true;
}

__device__ double jump_error(double x, double y, double jump) {
    return fabs(y)>=fabs(x) ? (y-jump)-x : y-(jump+x);
}

struct Sum {
    Real value = 0, c = 0;
    __device__ void add(Real x) {
        Real y = x-c, t = value+y;
        c = (t-value)-y;
        value = t;
    }
};

__device__ Range endpoint_time(const Node *nodes, const Range *limits, const Range *outer, unsigned n,
                               bool fast, Real &seconds) {
    Range t = {0,0};
    Sum sum;
    for (unsigned i=0; i+1<n; ++i) {
        Real a = fast ? limits[i].hi : limits[i].lo;
        Real b = fast ? limits[i+1].hi : limits[i+1].lo;
        Real high_x = fast ? outer[i].hi : a, high_y = fast ? outer[i+1].hi : b;
        Real low_x = fast ? a : outer[i].lo, low_y = fast ? b : outer[i+1].lo;
        if (high_x==0 && high_y==0) { seconds = inf(); return {inf(),inf()}; }
        Real s = Real(nodes[i].span);
        Real lo = div_down(lower(nodes[i].span),add_up(root_up(high_x),root_up(high_y)));
        Real hi = div_up(upper(nodes[i].span),add_down(root_down(low_x),root_down(low_y)));
        t = {add_down(t.lo,lo),add_up(t.hi,hi)};
        sum.add(s/(root(a)+root(b)));
    }
    seconds = sum.value;
    return t;
}

extern "C" __global__ void duration(const double *input, Real *output, Params p) {
    unsigned lane = blockIdx.x*blockDim.x+threadIdx.x;
    if (lane>=p.batch) return;
    unsigned n = p.nodes;
    const double *data = input+lane*p.stride;
    const Node *nodes = (const Node *)(data+4);
    const Row *rows = (const Row *)(nodes+n);
    Real *out = output+lane*p.width;
    for (unsigned j=0; j<p.width; ++j) out[j]=0;
    out[0]=Invalid;
    double requested=data[p.stride-1];
    if (!(requested>0 && isfinite(requested))) return;
    for (unsigned i=0; i<4; i+=2)
        if (!(data[i]>=0 && isfinite(data[i]) && data[i+1]>=data[i])) return;
    double begin=0;
    for (unsigned i=0; i<n; ++i) {
        Node v=nodes[i];
        if (i+1<n ? !(v.span>0 && isfinite(v.span)) : v.span!=0) return;
        if (!(v.begin==begin && v.end>=begin && v.end<=(p.stride-5-3*n)/4
                && v.end==unsigned(v.end))) return;
        for (unsigned j=unsigned(begin); j<unsigned(v.end); ++j) {
            Row r=rows[j];
            if (!isfinite(r.a) || !isfinite(r.b) || !(r.lo<=r.hi && r.lo<inf() && r.hi>-inf())
                || (i+1==n && r.a!=0)) return;
        }
        begin=v.end;
    }
    out[0]=Unresolved;
    Real target=Real(requested);
    if (!(target>=min_normal && isfinite(target))) return;
    Range *limits=(Range *)(out+6);
    Real *x=out+6+2*n, *u=x+n, *dx=u+n, *du=dx+n;
    Range *outer=limits+n;
    Range all={0,inf()};
    bool bad=false;
    for (unsigned i=n; i-- > 0;) {
        Stage s={rows,nodes[i]};
        if (i+1<n && lower(s.node.span)<min_normal) return;
        Range a=i+1==n ? s.feasible(false,bad).intersect(bounds(data+2,false))
                       : s.project(Backward,all,outer[i+1],false,bad);
        Range b=i+1==n ? s.feasible(true,bad).intersect(bounds(data+2,true))
                       : s.project(Backward,all,limits[i+1],true,bad);
        if (i==0) {
            a=a.intersect(bounds(data,false));
            b=b.intersect(bounds(data,true));
        }
        if (bad) return;
        if (a.empty()) { out[0]=Infeasible; return; }
        if (!a.agrees(b)) return;
        outer[i]=a;
        limits[i]=b;
    }
    for (unsigned i=1; i<n; ++i) {
        Stage s={rows,nodes[i-1]};
        Range a=s.project(Forward,outer[i],outer[i-1],false,bad);
        Range b=s.project(Forward,limits[i],limits[i-1],true,bad);
        if (bad || a.empty() || !a.agrees(b)) return;
        outer[i]=a;
        limits[i]=b;
    }
    Real slope_width=0;
    for (unsigned i=0; i+1<n; ++i) {
        Range a=limits[i], b=limits[i+1];
        Real width = add_up(sub_up(outer[i].hi,a.hi),sub_up(a.lo,outer[i].lo));
        Real next = add_up(sub_up(outer[i+1].hi,b.hi),sub_up(b.lo,outer[i+1].lo));
        Real uncertainty=add_up(width,next);
        Real jump=fmax(fabs(b.hi-a.hi),fabs(b.lo-a.lo));
        if (uncertainty>mul_down(jump_tol,jump)) return;
        slope_width=fmax(slope_width,div_up(uncertainty,lower(nodes[i].span)));
        if (slope_width>root_down(resolution)) return;
        if (!isfinite(a.hi) || !isfinite(b.hi) ||
            !physical_rows(rows,nodes[i],a.lo,b.lo,(b.lo-a.lo)/nodes[i].span) ||
            !physical_rows(rows,nodes[i],a.hi,b.hi,(b.hi-a.hi)/nodes[i].span)) return;
    }
    Range quick=endpoint_time(nodes,limits,outer,n,true,out[1]);
    Range slow=endpoint_time(nodes,limits,outer,n,false,out[2]);
    for (unsigned i=0; i<n; ++i) outer[i]={0,0};
    if (!isfinite(quick.hi) || quick.lo<min_normal ||
        (!isfinite(slow.hi) && slow.lo!=inf())) return;
    if (requested<quick.lo) {out[0]=2; return;}
    if (requested>slow.hi) {out[0]=3; return;}
    if (!(requested>quick.hi && requested<slow.lo)) return;
    Real low=0, high=1, a=Real(0.5);
    for (int iter=0; iter<1100; ++iter) {
        Sum time, slope;
        Real prev=0, dr=0;
        for (unsigned i=0; i<n; ++i) {
            Range r=limits[i];
            Real d=r.hi-r.lo;
            x[i]=r.lo+a*d;
            if (!(x[i]>=r.lo && x[i]<=r.hi) || (x[i]<min_normal && r.hi>0)) return;
            Real v=root(x[i]), dv=d==0 ? 0 : Real(0.5)*(d/v);
            if (i) {
                Real den=prev+v;
                if (!(den>0)) return;
                Real dt=Real(nodes[i-1].span)/den;
                time.add(dt);
                slope.add(-dt*((dr+dv)/den));
            }
            prev=v;
            dr=dv;
        }
        Real err=time.value-target;
        if (!isfinite(err) || !isfinite(slope.value) || slope.value>=0) return;
        if (fabs(time.value-requested)<=double(time_tol)*requested) {
            Real da=1/slope.value;
            if (!isfinite(da) || fabs(da)<min_normal || mul_up(fabs(da),slope_width)>root_down(resolution)) return;
            for (unsigned i=0; i<n; ++i) {
                dx[i]=da*(limits[i].hi-limits[i].lo);
                if (!isfinite(dx[i])) return;
                if (i) {
                    double span=nodes[i-1].span;
                    double df=double(limits[i].hi)-limits[i-1].hi;
                    double ds=double(limits[i].lo)-limits[i-1].lo;
                    double delta=df-ds;
                    double ef=jump_error(limits[i-1].hi,limits[i].hi,df);
                    double es=jump_error(limits[i-1].lo,limits[i].lo,ds);
                    double correction=jump_error(ds,df,delta)+(ef-es);
                    double mixed=(df<0 && ds>0) || (df>0 && ds<0)
                        ? __fma_rn(a,delta,ds)+__fma_rn(a,correction,es)
                        : __fma_rn(a,df,(1.0-a)*ds);
                    double tangent=double(da)*(delta+correction);
                    if ((mixed!=0 && fabs(mixed)<0x1p-1022) ||
                        (delta+correction!=0 && fabs(tangent)<0x1p-1022)) return;
                    u[i-1]=Real(mixed/span);
                    du[i-1]=Real(tangent/span);
                    if (!isfinite(du[i-1]) ||
                        !physical_rows(rows,nodes[i-1],x[i-1],x[i],u[i-1])) return;
                }
            }
            if (!physical_rows(rows,nodes[n-1],x[n-1],0,0)) return;
            out[3]=a; out[4]=time.value; out[5]=da; out[0]=Ok;
            return;
        }
        if (err>0) low=a; else high=a;
        Real next=a-err/slope.value, mid=low+Real(0.5)*(high-low);
        if (mid==low || mid==high) return;
        a=next>low && next<high ? next : mid;
    }
}
