#ifdef CONE_FLOAT
using R=float;
#define adjacent nextafterf
#define fused __fmaf_rn
#define unit_eps 0x1p-23f
#define root sqrtf
#define ln1 log1pf
#else
using R=double;
#define adjacent nextafter
#define fused __fma_rn
#define unit_eps 0x1p-52
#define root sqrt
__device__ __forceinline__ double ln1(double delta) {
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

#endif
#define D __device__ __forceinline__
struct Layout { unsigned batch,n,stride,width; };
D R binade(R x){
#ifdef CONE_FLOAT
    return __int_as_float(__float_as_int(fmaxf(x,0x1p-126f))&0x7f800000);
#else
    return __longlong_as_double(__double_as_longlong(fmax(x,0x1p-1022))&0x7ff0000000000000LL);
#endif
}
D R minor(R a,R b,R c,R d){
    R p=c*d;
    return fused(a,b,-p)-fused(c,d,-p);
}
struct V {
    R a,b,c;
    D V operator+(V y)const{return {a+y.a,b+y.b,c+y.c};}
    D V operator*(R y)const{return {a*y,b*y,c*y};}
    D V operator/(R y)const{return {a/y,b/y,c/y};}
    D R peak()const{return fmax(fabs(a),fmax(fabs(b),fabs(c)));}
    D R pivot(V axis)const{return fabs(axis.a)==axis.peak()?a:fabs(axis.b)==axis.peak()?b:c;}
    D V perpendicular(V v)const{
        R m=binade(peak());
        V u=*this/m,w=v/binade(v.peak());
        return (V{minor(u.b,w.c,u.c,w.b),minor(u.c,w.a,u.a,w.c),minor(u.a,w.b,u.b,w.a)}/w.norm())*m;
    }
    D R projection(V axis,R d)const{
        R m=binade(d);
        V w=axis/m;
        R x=a*w.a,y=b*w.b,z=c*w.c;
        R s=x+y,t=s+z,u=s-x,v=t-s;
        R error=((x-(s-u))+(y-u))+((s-(t-v))+(z-v));
        error+=fused(a,w.a,-x)+fused(b,w.b,-y)+fused(c,w.c,-z);
        return (t+error)/(d/m);
    }
    D R dot(V y)const{return a*y.a+b*y.b+c*y.c;}
    D R norm()const{
        R m=peak();
        if(m==0)return 0;
        V u={a/m,b/m,c/m};
        return m*root(u.dot(u));
    }
};
struct Row {
    R l,r,t,degree;
    V a,b,c;
    D Row(const double* p,R s){
        R u=R(p[0])/s;
        bool right=p[3]<0;
        l=u-(right?0:R(p[1])); r=-u-(right?R(p[1]):0);
        t=p[2];degree=fabs(R(p[3]));
        V m={R(p[4])/s,R(p[7])/s,R(p[10])/s};
        V v={R(p[5]),R(p[8]),R(p[11])};
        c={R(p[6]),R(p[9]),R(p[12])};
        a=m*(-1)+v*R(!right); b=m+v*R(right);
    }
};
D R restore(R w,R s0,R s1){
    R ratio=s0/s1;
    if(isfinite(ratio)&&ratio>=binade(0))return w*ratio;
    return s0>s1?w/s1*s0:w*s0/s1;
}
D bool cancelled(R value,R scale){
    return scale>0&&fabs(value)<=root(unit_eps)*scale;
}
struct Range{
    R lo,hi;
    D bool valid()const{return lo<=hi&&isfinite(lo);}
    D R gap()const{return hi-lo;}
    D void clip(bool &ambiguous,R offset,R h,V c0,V v,R fixed=0,R l=0,V slope={},bool exact_shift=false){
        R t=offset+l*fixed;
        V z=c0+slope*fixed;
        R d=v.norm(),n=z.norm();
        if(!(isfinite(t)&&isfinite(h)&&isfinite(d)&&isfinite(n))){lo=1;hi=-1;return;}
        if(d>0&&fabs(d-fabs(h))<=root(unit_eps)*d)ambiguous=true;
        R affine=fmax(fabs(offset),fabs(l*fixed));
        R scale=fmax(fmax(n,fabs(t)),fmax(affine,c0.peak()));
        if(d==0){
            if(fixed!=0&&slope.peak()!=0&&(l!=0||c0.peak()!=0))ambiguous=true;
            if(h==0){
                if(t<n){lo=1;hi=-1;}
                return;
            }
            if(n==0&&exact_shift)t=fused(l,fixed,offset);
            else if(cancelled(n-t,scale)||
                (scale>0&&fabs(n-t)<=16*root(unit_eps)*scale&&
                 fabs(h)*fabs(fixed)<=scale/4))ambiguous=true;
        }
        R s1=fmax(d,fabs(h)),s0=fmax(n,fabs(t));
        s1=binade(s1);s0=s0==0?s1:binade(s0);
        R perp=0;
        if(d>0){
            V constant=c0.perpendicular(v),linear=slope.perpendicular(v);
            V residual=constant+linear*fixed;
            if(constant.peak()>0&&residual.peak()<=8*unit_eps*constant.peak())ambiguous=true;
            R distance=residual.norm();
            if(distance>0&&distance<=8*unit_eps*fmax(n,c0.peak()))ambiguous=true;
            if(distance>0&&cancelled(n-fabs(t),scale)){
                bool single=(slope.a!=0)+(slope.b!=0)+(slope.c!=0)==1;
                bool symmetric=h==0&&l==0&&c0.peak()==0&&single&&v.pivot(slope)==0;
                if(!symmetric||slope.peak()>4*d)ambiguous=true;
            }
            if((cancelled(t,affine)||cancelled(n,c0.peak()))&&
                (fabs(h)-d)*fabs(fixed)<=root(unit_eps)*scale)ambiguous=true;
            perp=distance/s0;
        }
        if(d>0&&perp==0){
            R p=v.pivot(v),parallel=copysign(n/s0,z.pivot(v))*copysign(R(1),p);
            R axis=d/s1,tilt=h/s1;
            bool anchored=slope.pivot(v)==-p&&c0.pivot(v)==0;
            if(fabs(t)<R(0.5)*fabs(offset)||n<R(0.5)*c0.peak())ambiguous=true;
            bool tight=axis>0&&fabs(fused(axis,t/s0,-tilt*parallel))<=8*unit_eps*fmax(axis,fabs(tilt))*(n/s0);
            bool centered=tight||(anchored&&fabs(h)<=d);
            R center=0,slack=0;
            if(centered){
                R alpha=slope.pivot(v)/p,beta=c0.pivot(v)/p;
                center=-fused(alpha,fixed,beta);
                R intercept=fused(-h,beta,offset);
                R margin=fused(fused(-h,alpha,l),fixed,intercept);
                if(!isfinite(center)||!isfinite(margin)){ambiguous=true;return;}
                if(intercept!=0&&fabs(margin)<=8*unit_eps*fabs(intercept))ambiguous=true;
                slack=margin/s0;
                if(slack<0&&fabs(h)<=d){lo=1;hi=-1;return;}
            }
            for(int i=0;i<2;++i){
                R a=(i?-axis:axis)-tilt;
                R rhs=t/s0+(i?parallel:-parallel);
                bool cancellation=fabs(rhs)<R(0.5)*fmax(fabs(t/s0),n/s0);
                if(!centered&&cancellation)ambiguous=true;
                if(a==0){
                    if(!((centered?slack:rhs)>=0)){lo=1;hi=-1;return;}
                    continue;
                }
                R bound=centered?center+restore(slack/a,s0,s1):restore(rhs/a,s0,s1);
                if(centered&&cancellation&&fabs(bound)<R(0.5)*fabs(center)&&!(anchored&&h==0))ambiguous=true;
                if(isnan(bound)){lo=1;hi=-1;return;}
                if(a>0)hi=fmin(hi,bound);else lo=fmax(lo,bound);
            }
            return;
        }
        t/=s0;h/=s1;n/=s0;d/=s1;z=z/s0;v=v/s1;
        if(d==0){
            R y=restore((n-t)/h,s0,s1);
            if(isnan(y)){lo=1;hi=-1;return;}
            if(h>0)lo=fmax(lo,y);else hi=fmin(hi,y);
            return;
        }
        R a=(d-fabs(h))*(d+fabs(h)),b=z.dot(v)-t*h,c=(n-fabs(t))*(n+fabs(t));
        R parallel=z.dot(v/d),axial=d*t-h*parallel;
        R radial=root(fabs(a))*perp;
        R disc=a>0?(axial-radial)*(axial+radial):axial*axial+radial*radial;
        if(a==0){
            if(b*h>=0&&(b!=0||perp>0)){lo=1;hi=-1;return;}
            R y=restore(b==0?-t/h:-c/(2*b),s0,s1);
            if(isnan(y)){lo=1;hi=-1;return;}
            if(h>0)lo=fmax(lo,y);else hi=fmin(hi,y);
            return;
        }
        if(a>0&&(axial<radial)){lo=1;hi=-1;return;}
        R q=-b-copysign(root(fmax(R(0),disc)),b);
        R x=q/a,y=disc==0?x:q==0?0:c/q;
        x=restore(x,s0,s1);y=restore(y,s0,s1);
        if(isnan(x)||isnan(y)){lo=1;hi=-1;return;}
        if(a>0||h>0)lo=fmax(lo,a>0?fmin(x,y):fmax(x,y));
        if(a>0||h<0)hi=fmin(hi,a>0?fmax(x,y):fmin(x,y));
    }
};
struct Stage{
    const double *p,*rows;
    bool reverse;
    bool &ambiguous;
    D Range slice(R x,Range y,bool domain)const{
        for(int j=int(p[1]);j<int(p[2]);++j){
            Row f(rows+13*j,R(p[0]));
            R l=reverse?f.r:f.l,r=reverse?f.l:f.r;
            V a=reverse?f.b:f.a,b=reverse?f.a:f.b;
            if(domain){
                R d=b.norm();
                if(d>0&&fabs(fabs(r)-d)<=8*unit_eps*d)return {1,-1};
                if(fabs(r)>d)continue;
                if(d==0){y.clip(ambiguous,f.t,l,f.c,a);continue;}
                R k=r/d,s=root((1-k)*(1+k)),p=b.pivot(b);
                V slope=a.perpendicular(b),offset=f.c.perpendicular(b);
                R t=offset.peak()==0?fused(-r,f.c.pivot(b)/p,f.t):fused(-k,f.c.projection(b,d),f.t);
                R h=slope.peak()==0?fused(-r,a.pivot(b)/p,l):fused(-k,a.projection(b,d),l);
                if(cancelled(h,fabs(l))||cancelled(t,fabs(f.t)))ambiguous=true;
                y.clip(ambiguous,t,h,offset*s,slope*s);
            }else{
                const double *row=rows+13*j;
                bool exact_shift=row[1]==0&&row[2]==f.t&&row[0]==R(row[0])&&
                    p[0]==binade(R(p[0]))&&fabs(l)>=binade(0);
                y.clip(ambiguous,f.t,r,f.c,b,x,l,a,exact_shift);
            }
        }
        return y;
    }
    D Range project(Range bounds,Range other)const{
        if(other.lo==other.hi){
            Stage swapped={p,rows,!reverse,ambiguous};
            return swapped.slice(other.lo,bounds,false);
        }
        Range range=slice(0,bounds,true);
        if(!range.valid())return {1,-1};
        R l=range.lo,h=range.hi;
        R witness=l;
        if(!isfinite(h)){
            h=l+fmax(R(1),l);
            Range ray={isfinite(other.lo)?R(0):other.lo,isfinite(other.hi)?R(0):other.hi};
            for(int j=int(p[1]);j<int(p[2]);++j){
                Row f(rows+13*j,R(p[0]));
                ray.clip(ambiguous,reverse?f.r:f.l,reverse?f.l:f.r,reverse?f.b:f.a,reverse?f.a:f.b);
            }
            R previous=slice(l,other,false).gap();
            while(isfinite(h)){
                R g=slice(h,other,false).gap();
                if(ray.lo<=ray.hi&&g>=0)break;
                if(g<0&&g<=previous){range.hi=h;break;}
                previous=g;
                h*=2;
            }
            if(!isfinite(h))return {1,-1};
        }
        if(slice(l,other,false).gap()<0){
            witness=h;
            if(slice(h,other,false).gap()<0){
                for(int j=0;j<2200;++j){
                    R m=l+(h-l)/2;
                    if(m==l||m==h)break;
                    witness=m;
                    if(slice(m,other,false).gap()>=0)break;
                    R a=l+(m-l)/2,b=m+(h-m)/2;
                    if(slice(a,other,false).gap()>slice(b,other,false).gap())h=b;else l=a;
                }
            }
        }
        if(slice(witness,other,false).gap()<0)return {1,-1};
        for(int k=0;k<2;++k){
            R a=witness,b=k?range.hi:range.lo;
            if(!isfinite(b)||slice(b,other,false).gap()>=0)continue;
            for(int j=0;j<2200;++j){
                R m=a+(b-a)/2;
                if(m==a||m==b)break;
                if(slice(m,other,false).gap()>=0)a=m;else b=m;
            }
            if(k)range.hi=a;else range.lo=a;
        }
        return range;
    }
};
D bool valid_input(const double *in,Layout dim){
    if(!(in[0]>=0&&in[1]>=in[0]&&in[2]>=0&&in[3]>=in[2]))return false;
    const double *p=in+7,*rows=p+4*dim.n;
    int count=0;
    for(unsigned i=0;i<dim.n;++i,p+=4){
        if(!(p[0]>0&&isfinite(p[0])&&p[1]==count&&p[2]>=count&&p[2]<=(dim.stride-7-4*dim.n)/13&&int(p[2])==p[2]))return false;
#ifdef CONE_FLOAT
        if(!(R(p[0])>=0x1p-126f&&isfinite(R(p[0]))))return false;
#endif
        count=int(p[2]);
    }
    for(int j=0;j<13*count;++j)if(!isfinite(R(rows[j])))return false;
    return true;
}
D bool certified(const double *p,const double *rows,double x,double y,bool strict){
    double lo=__ddiv_rd(__dsub_rd(y,x),p[0]),hi=__ddiv_ru(__dsub_ru(y,x),p[0]);
    if(!isfinite(lo)||!isfinite(hi))return false;
    for(int j=int(p[1]);j<int(p[2]);++j){
        const double *f=rows+13*j;
        double v=f[3]<0?y:x;
        double t=__dsub_rd(__dsub_rd(f[2],__dmul_ru(f[0],f[0]<0?lo:hi)),__dmul_ru(f[1],v));
        if(!(t>=0&&isfinite(t)))return false;
        double sum=0;
        for(int k=4;k<13;k+=3){
            double a=__dadd_rd(__dadd_rd(__dmul_rd(f[k],f[k]<0?hi:lo),__dmul_rd(f[k+1],v)),f[k+2]);
            double b=__dadd_ru(__dadd_ru(__dmul_ru(f[k],f[k]<0?lo:hi),__dmul_ru(f[k+1],v)),f[k+2]);
            double z=fmax(fabs(a),fabs(b));
            sum=__dadd_ru(sum,__dmul_ru(z,z));
        }
        if(!isfinite(sum)||(strict?__dmul_rd(t,t)<=sum:__dmul_rd(t,t)<sum))return false;
    }
    return true;
}
D bool has_successor(Stage stage,R x,Range next){
    if(next.lo==next.hi)return certified(stage.p,stage.rows,x,next.lo,false);
    Range r=stage.slice(x,next,false);
    R lo=fmin(r.lo,next.hi),hi=fmax(r.hi,next.lo);
    R mid=isfinite(hi)?lo+(hi-lo)/2:lo+fmax(R(1),lo);
    return certified(stage.p,stage.rows,x,mid,false)||certified(stage.p,stage.rows,x,hi,false)||certified(stage.p,stage.rows,x,lo,false);
}
template<class Predicate>
D bool inward(R &edge,R limit,Predicate valid,bool reuse_limit=false){
    for(int j=0;j<16;++j){
        if(valid(edge))return true;
        if(edge==limit)return false;
        edge=adjacent(edge,limit);
    }
    R initial=edge;
    R witness=isfinite(limit)?edge+(limit-edge)/2:edge+fmax(R(1),edge);
    if(!valid(witness)){
        if(!reuse_limit||!isfinite(limit)||!valid(limit))return false;
        witness=limit;
    }
    for(;;){
        R mid=edge+(witness-edge)/2;
        if(mid==edge||mid==witness)break;
        if(valid(mid))witness=mid;else edge=mid;
    }
    edge=witness;
    return fabs(initial-edge)<=64*unit_eps*fmax(fabs(initial),fabs(edge));
}
extern "C" __global__ void cone_reach(const double *in,R *out,Layout dim){
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=dim.batch)return;
    in+=dim.stride*id;out+=dim.width*id;
    for(unsigned j=0;j<dim.width;++j)out[j]=0;
    out[0]=4;
    if(!valid_input(in,dim))return;
    int n=dim.n;
    const double *p=in+7,*rows=p+4*n;
    Range *f=(Range*)(out+2),*k=f+n,*l=k+n;
    R *x=out+2+6*n;
    R inf=R(1)/R(0);
    for(int pass=0;pass<3;++pass){
        for(int j=0;j<n;++j){
            int i=pass==1?n-1-j:j;
            if(pass&&j==0){
                int b=pass==1?2:0;
                Range a={fmax(f[i].lo,R(in[b])),fmin(f[i].hi,R(in[b+1]))};
                if(!a.valid())return;
                (pass==1?k:l)[i]=a;
                continue;
            }
            bool ambiguous=false;
            Stage stage={p+4*(i-(pass==2)),rows,pass==2,ambiguous};
            Range r=stage.project(pass==2?f[i]:Range{0,inf},pass==0?Range{-inf,inf}:pass==1?k[i+1]:l[i-1]);
            if(ambiguous||!r.valid())return;
            if(pass==1){
                auto valid=[&](R v){return has_successor(stage,v,k[i+1]);};
                if(!inward(r.lo,r.hi,valid)||(isfinite(r.hi)&&!inward(r.hi,r.lo,valid))||ambiguous)return;
            }
            (pass==0?f:pass==1?k:l)[i]=r;
        }
    }
    x[0]=fmin(k[0].hi,R(in[1]));
    if(x[0]<k[0].lo||x[0]<R(in[0])||!isfinite(x[0]))return;
    for(int i=0;i<n-1;++i){
        bool ambiguous=false;
        Stage stage={p+4*i,rows,false,ambiguous};
        Range r=k[i+1];
        if(r.lo!=r.hi)r=stage.slice(x[i],r,false);
        if(ambiguous||!isfinite(r.hi)||r.hi<k[i+1].lo)return;
        x[i+1]=r.hi;
        Stage future={p+4*i+4,rows,false,ambiguous};
        auto valid=[&](R y){
            return certified(stage.p,rows,x[i],y,false)&&(i+2>=n||has_successor(future,y,k[i+2]));
        };
        if(!inward(x[i+1],fmin(r.lo,r.hi),valid,true)||ambiguous)return;
        R sum=root(x[i])+root(x[i+1]);
        if(!(sum>0))return;
        out[1]+=R(p[4*i])/sum;
    }
    if(x[0]<in[0]||x[0]>in[1]||x[n-1]<in[2]||x[n-1]>in[3]||!certified(p+4*(n-1),rows,x[n-1],x[n-1],false)||!isfinite(out[1]))return;
    out[0]=0;
}
D void substitute(int n,const R* diag,const R* sub,R* v){
    for(int i=1;i<n;++i)v[i]-=sub[i-1]*v[i-1];
    for(int i=0;i<n;++i)v[i]/=diag[i];
    for(int i=n-2;i>=0;--i)v[i]-=sub[i]*v[i+1];
}
extern "C" __global__ void cone_products(const double* in,R* out,Layout dim){
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=dim.batch)return;
    in+=dim.stride*id;out+=dim.width*id;
    int n=dim.n;
    for(int i=0;i<2*n;++i)out[n+i]=R(in[i]);
    substitute(n,out+n,out+2*n,out);
}
extern "C" __global__ void cone_barrier(const double *in,R *out,Layout dim){
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=dim.batch)return;
    in+=dim.stride*id;out+=dim.width*id;
    for(unsigned j=0;j<dim.width;++j)out[j]=0;
    out[0]=4;
    if(!valid_input(in,dim))return;
    int n=dim.n;
    const double *p=in+7,*rows=p+4*n;
    R *x=out+2,*diag=x+n,*sub=diag+n,*g=sub+n,*scale=g+n,*d=scale+n,*y=d+n;
    for(int i=0;i<n;++i)x[i]=R(p[4*i+3]);
    R target=R(in[4]),tol=R(in[5]);
    if(!(target>0&&tol>0))return;
    R mu=target<R(.001)?fmin(target*16384,R(.02)):target;
    for(int iter=0;iter<int(in[6]);++iter){
        for(int i=0;i<n;++i){
            bool free=i>0&&i<n-1;
            if(!isfinite(x[i])||x[i]<0||(free&&x[i]==0))return;
            g[i]=free?-mu/x[i]:0;scale[i]=-g[i];diag[i]=free?scale[i]/x[i]:1;sub[i]=0;
        }
        for(int i=0;i<n-1;++i){
            R span=R(p[4*i]),a=root(x[i]),b=root(x[i+1]),sum=a+b;
            if(!(span>0&&sum>0))return;
            R c=R(.5)*span/sum/sum;
            if(i>0){R v=c/a;g[i]-=v;scale[i]+=v;diag[i]+=v*(R(.5)/x[i]+1/a/sum);}
            if(i<n-2){R v=c/b;g[i+1]-=v;scale[i+1]+=v;diag[i+1]+=v*(R(.5)/x[i+1]+1/b/sum);}
            if(i>0&&i<n-2)sub[i]=c/sum/a/b;
            for(int j=int(p[4*i+1]);j<int(p[4*i+2]);++j){
                Row f(rows+13*j,span);
                R t=f.t+f.l*x[i]+f.r*x[i+1];
                V z=f.c+f.a*x[i]+f.b*x[i+1];
                R radius=z.norm(),lo=t-radius,hi=t+radius;
                if(!(lo>0&&isfinite(hi)))return;
                R m=f.degree*mu,w=m/lo/hi;
                R u=(t*f.l-z.dot(f.a))/lo/hi,v=(t*f.r-z.dot(f.b))/lo/hi;
                if(i>0){
                    g[i]-=m*u;scale[i]+=fabs(m*u);
                    diag[i]+=2*m*u*u-w*(f.l*f.l-f.a.dot(f.a));
                }
                if(i<n-2){
                    g[i+1]-=m*v;scale[i+1]+=fabs(m*v);
                    diag[i+1]+=2*m*v*v-w*(f.r*f.r-f.b.dot(f.b));
                }
                if(i>0&&i<n-2)sub[i]+=2*m*u*v-w*(f.l*f.r-f.a.dot(f.b));
            }
        }
        R res=0;
        for(int i=0;i<n;++i){
            if(!isfinite(g[i])||!isfinite(scale[i])||!isfinite(diag[i])||!(diag[i]>0))return;
            if(scale[i]>0)res=fmax(res,fabs(g[i])/scale[i]);
            d[i]=-g[i];
            if(i<n-1){
                R e=sub[i];sub[i]=e/diag[i];diag[i+1]-=e*sub[i];
            }
        }
        if(mu>target&&res<=R(.05)){mu=fmax(target,mu/R(8));continue;}
        if(mu==target&&res<=tol){
            for(int i=0;i<n;++i)if(!certified(p+4*i,rows,x[i],x[i<n-1?i+1:i],true))return;
            out[0]=0;out[1]=res;return;
        }
        substitute(n,diag,sub,d);
        R alpha=1;
        bool ok=false;
        for(int back=0;back<64;++back,alpha*=R(.5)){
            R delta=0,slope=0;
            bool feasible=true;
            for(int i=0;i<n;++i){
                y[i]=x[i]+alpha*d[i];
                if(i>0&&i<n-1){
                    if(!(y[i]>0)){feasible=false;break;}
                    slope+=g[i]*(y[i]-x[i]);
                    delta-=mu*ln1((y[i]-x[i])/x[i]);
                }
            }
            if(!feasible||!(slope<0))continue;
            for(int i=0;i<n-1&&feasible;++i){
                R s=R(p[4*i]),a=root(x[i]),b=root(x[i+1]),c=root(y[i]),e=root(y[i+1]);
                R diff=(a>0?(x[i]-y[i])/(a+c):0)+(b>0?(x[i+1]-y[i+1])/(b+e):0);
                delta+=s/(a+b)/(c+e)*diff;
                for(int j=int(p[4*i+1]);j<int(p[4*i+2]);++j){
                    Row f(rows+13*j,s);
                    R t=f.t+f.l*x[i]+f.r*x[i+1],u=f.t+f.l*y[i]+f.r*y[i+1];
                    R z=(f.c+f.a*x[i]+f.b*x[i+1]).norm(),v=(f.c+f.a*y[i]+f.b*y[i+1]).norm();
                    if(!(u>v)){feasible=false;break;}
                    R dx=y[i]-x[i],dy=y[i+1]-x[i+1];
                    V dz=f.a*dx+f.b*dy;
                    V total=f.c*2+f.a*(x[i]+y[i])+f.b*(x[i+1]+y[i+1]);
                    R change=(f.l*dx+f.r*dy)*(u+t)-dz.dot(total);
                    delta-=mu*f.degree*R(.5)*ln1(change/(t-z)/(t+z));
                }
            }
            if(feasible&&isfinite(delta)&&delta<=R(.0001)*slope){
                for(int i=0;i<n;++i)x[i]=y[i];
                ok=true;break;
            }
        }
        if(!ok)return;
    }
}
