__device__ double sum_error(double a, double b, double sum) {
    double t = sum-a;
    return (a-(sum-t))+(b-t);
}

struct CostNumber {
    double hi, lo, error;
    __device__ CostNumber(double h,double l=0,double e=0):hi(h),lo(l),error(e){}
    __device__ CostNumber add(CostNumber b) const {
        double s=hi+b.hi, r=sum_error(hi,b.hi,s);
        double t=r+(lo+b.lo), v=s+t;
        return {v,sum_error(s,t,v),error+b.error+0x1p-49*(fabs(r)+fabs(lo)+fabs(b.lo))};
    }
    __device__ CostNumber times(double b) const {
        double p=hi*b,r=__fma_rn(hi,b,-p),t=lo*b;
        double c=r+t,v=p+c;
        return {v,sum_error(p,c,v),error*fabs(b)+0x1p-49*(fabs(r)+fabs(t))};
    }
    __device__ CostNumber divide(double h) const {
        double v=hi/h,r=__fma_rn(-v,h,hi),t=(r+lo)/h;
        return {v+t,sum_error(v,t,v+t),(error+0x1p-49*(fabs(r)+fabs(lo)))/h};
    }
    __device__ double value(double scale,double tolerance) const {
        return isfinite(hi) && isfinite(error) && isfinite(scale)
            && error<=tolerance*fmax(fabs(hi),fabs(scale)) ? hi : nan("");
    }
};

struct StageCost {
    CostNumber d,e;
    double h;
    template<class T>
    __device__ StageCost(const T *q,double span)
        : d(CostNumber(q[1]).times(span).add(-double(q[0]))),
          e(CostNumber(q[2]).times(span).add(-double(q[1]))),h(span) {}
    __device__ CostNumber ll() const {
        return e.times(h).add(d.times(-1)).divide(h).divide(h);
    }
    __device__ CostNumber lr() const {return d.divide(h).divide(h);}
    __device__ CostNumber left(double x,double y) const {
        double delta=y-x;
        return d.times(delta).add(d.times(sum_error(y,-x,delta))).divide(h)
            .add(e.times(x)).divide(h);
    }
};

template<class T,class Span,class State>
__device__ CostNumber nodal_gradient(const T *cost,unsigned i,unsigned n,Span span,State x){
    CostNumber quadratic(0),linear(0);
    if(i){
        const T *q=cost+1+5*(i-1);
        double h=span(i-1),z=x(i-1);
        quadratic=CostNumber(x(i)).add(-z).times(q[0]).divide(h)
            .add(CostNumber(q[1]).times(z)).divide(h);
        linear=CostNumber(q[3]).divide(h);
    }
    if(i+1<n){
        const T *q=cost+1+5*i;
        double h=span(i);
        linear=linear.add(CostNumber(-double(q[3])).divide(h)).add(q[4]);
        quadratic=quadratic.add(StageCost(q,h).left(x(i),x(i+1)));
    }
    return quadratic.add(linear);
}

template<class T>
__device__ double mixed_cost(const T *q,double left,double right,double x,double y,double h,double tol){
    double scale=fmax(fabs(double(q[0])),fmax(fabs(double(q[2])),fmax(fabs(double(q[3])),fabs(double(q[4])))));
    return CostNumber(x).add(-y).add(x).times(left).add(CostNumber(-right).times(x))
        .divide(h).value(scale*0x1p-12,tol);
}
