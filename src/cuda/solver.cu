typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef uint32_t uint;
typedef uint16_t ushort;
#define NAN __uint_as_float(0x7fc00000u)
#define INFINITY __uint_as_float(0x7f800000u)
#define FLT_MAX 0x1.fffffep127f
#define FLT_EPSILON 0x1p-23f

struct Pair {
    float x,y;
    __device__ Pair(float a,float b): x(a),y(b) {}
    __device__ explicit Pair(float a): x(a),y(a) {}
    __device__ float operator[](uint k) const { return k ? y : x; }
};
struct Node { float x, fixed, span, g, diag, off, scale, step, trial, pivot, lower, time; };
struct Row { float endpoint, scale, a, b, lo, hi, left_d, right_d; };
struct Params {
    uint batch, n, stride, width;
    __device__ uint cost_size() const {return (stride&1)?1+5*(n-1):0;}
    __device__ uint rows() const {return (stride-2-12*n)/8-((stride&1)?n:0);}
    __device__ float *cost(float *s) const {return (stride&1)?s+stride-1-8*n:nullptr;}
};
__device__ bool endpoints(Row& r){
    return abs((uint(r.endpoint)&1)?r.right_d:r.left_d)<=abs(r.b);
}
__device__ float value(Row& r,Node *v,bool trial){
    uint i=(uint(r.endpoint)>>1);
    float x=trial?v[i].trial:v[i].x, y=trial?v[i+1].trial:v[i+1].x;
    if(endpoints(r))return fmaf(r.left_d,x,r.right_d*y);
    return fmaf(r.a,(y-x)/v[i].span,r.b*((uint(r.endpoint)&1)?y:x));
}
__device__ Pair slacks(Row& r,Node *v,bool trial){
    if(r.b!=0){
        float y=value(r,v,trial);
        return Pair(y-r.lo,r.hi-y);
    }
    uint i=uint(r.endpoint)>>1;
    float slope=trial ? (v[i+1].trial-v[i].trial)/v[i].span
                      : (v[i+1].x-v[i].x)/v[i].span;
    return Pair(fmaf(r.a,slope,-r.lo),fmaf(-r.a,slope,r.hi));
}
__device__ bool valid_slacks(float l,float h){
    return l>0 && h>0 && isfinite(l) && isfinite(h);
}
__device__ void add_term(Node& v,float g,float h){
    if (!v.fixed){ v.g+=g; v.scale+=abs(g); v.diag+=h; }
}
struct Wide { float m; int e; };
__device__ Wide wide(float x,int shift=0){
    if(!isfinite(x))return {NAN,0};
    if(x==0)return {0,0};
    if(fabsf(x)<0x1p-126f){
        x=__fmul_rn(x,0x1p24f);
        shift-=24;
    }
    uint bits=__float_as_uint(x);
    return {__uint_as_float((bits&0x807fffffu)|0x3f800000u),
            int((bits>>23)&255)-127+shift};
}
__device__ Wide operator*(Wide a,Wide b){return wide(a.m*b.m,a.e+b.e);}
__device__ Wide operator/(Wide a,Wide b){return wide(a.m/b.m,a.e-b.e);}
__device__ Wide operator-(Wide a){return {-a.m,a.e};}
__device__ Wide operator+(Wide a,Wide b){
    if(!a.m)return b;
    if(!b.m)return a;
    if(a.e<b.e){Wide t=a;a=b;b=t;}
    float align=a.e-b.e>25?0:__uint_as_float(uint(127+b.e-a.e)<<23);
    return wide(a.m+b.m*align,a.e);
}
__device__ Wide operator-(Wide a,Wide b){return a+(-b);}
__device__ float rounded(Wide a){
    if(!isfinite(a.m))return NAN;
    if(!a.m || a.e < -150)return copysignf(0.0f,a.m);
    if(a.e>127)return copysignf(INFINITY,a.m);
    if(a.e>=-126)return a.m*__uint_as_float(uint(a.e+127)<<23);
    uint units=uint(rintf(abs(a.m)*__uint_as_float(uint(a.e+276)<<23)));
    return __uint_as_float((__float_as_uint(a.m)&0x80000000u)|units);
}
__device__ bool modest(float x){return x==0 || (abs(x)>=0x1p-12f && abs(x)<0x1p12f);}
__device__ float reciprocal_gap(Row &r,float y,float l,float h,float a,float b,Node *v,uint i){
    bool centered=r.lo<=0 && r.hi>=0 && min(l,h)>=0.5f*max(l,h);
    float center=r.lo+r.hi;
    if(modest(r.a)&&modest(r.b)&&modest(a)&&modest(b)&&modest(l)&&modest(h)){
        return centered ? ((y+(y-center))/max(l,h))/min(l,h) : 1/h-1/l;
    }
    Wide z;
    if(centered){
        Wide value=endpoints(r)
            ? wide(r.left_d)*wide(v[i].x)+wide(r.right_d)*wide(v[i+1].x)
            : wide(r.a)*wide(a)+wide(r.b)*wide(b);
        z=(value+value-wide(center))/wide(l)/wide(h);
    }else z=wide(1)/wide(h)-wide(1)/wide(l);
    if(z.e>=-32 && z.e<12)return rounded(z);
    r.endpoint+=float((z.e+1024)*2048);
    return z.m;
}
__device__ double sum_error(double a,double b,double sum){
    double z=sum-a;
    return (a-(sum-z))+(b-z);
}
__device__ double widened(float x){return x;}
__device__ double widened(Wide x){return ldexp(double(x.m),x.e);}
__device__ float mixed_cost(double left,double right,double x,double y,double h){
    double p=2*left*x,t=-right*x,r=-left*y;
    double sum=p+t,total=sum+r;
    double lo=sum_error(p,t,sum)+sum_error(sum,r,total);
    return float((total+lo)/h);
}
struct StageCost {
    double h,a,b,d,e,linear,cu,dd,de,dl;
    __device__ StageCost(const float *q,float span)
        : h(span),a(q[0]),b(q[1]),d(__fma_rn(b,h,-a)),e(__fma_rn(double(q[2]),h,-b)),
          linear(__fma_rn(double(q[4]),h,-double(q[3]))),cu(q[3]),
          dd(sum_error(b*h,-a,d)),de(sum_error(double(q[2])*h,-b,e)),
          dl(sum_error(double(q[4])*h,-cu,linear)) {}
    __device__ float ll() const {
        double main=__fma_rn(e,h,-d),correction=__fma_rn(de,h,-dd);
        double result=main+correction;
        return 0x1p-50*(fabs(main)+fabs(correction))>0x1p-24*fabs(result)?NAN:float(result/h/h);
    }
    __device__ float lr() const {return float(d/h/h);}
    __device__ float gradient(double slope,double offset,double bias,double x,double y,bool first) const {
        double delta=y-x,tail=sum_error(y,-x,delta);
        double u=delta/h,r=(__fma_rn(-u,h,delta)+tail)/h;
        double p=slope*u,t=offset*x,sum=p+t,q=sum+bias;
        double pe=__fma_rn(slope,u,-p),te=__fma_rn(offset,x,-t);
        double se=sum_error(p,t,sum),le=sum_error(sum,bias,q);
        double correction=pe+te+se+le+r*slope;
        double radius=fabs(pe)+fabs(te)+fabs(se)+fabs(le)+fabs(r*slope);
        if(first){
            correction+=dd*u+de*x+dl;
            radius+=fabs(dd*u)+fabs(de*x)+fabs(dl);
        }
        double result=q+correction;
        if(0x1p-48*radius>0x1p-24*fabs(result))return NAN;
        return float(result/h);
    }
    __device__ float left(double x,double y) const {return gradient(d,e,linear,x,y,true);}
    __device__ float right(double x,double y) const {return gradient(a,b,cu,x,y,false);}
};
struct ProductRow { float endpoint, scale, slope, gap, l, h, left_d, right_d; };
__device__ bool assemble(Node *v,Row *rows,uint n,uint m,float mu,float& time,bool product,const float *cost){
    time=0;
    for(uint i=0;i<n;i++){
        Node &p=v[i];
        p.g=p.off=p.scale=p.time=0; p.diag=p.fixed;
        if(!p.fixed) add_term(p,-mu/p.x,mu/p.x/p.x);
    }
    for(uint i=0;i+1<n;i++){
        float a=sqrtf(v[i].x),b=sqrtf(v[i+1].x),s=a+b,t=v[i].span/s;
        if(!(t>0 && isfinite(t)))return false;
        time+=t;
        for(uint k=0;k<2;k++){
            Node &p=v[i+k];
            if(p.fixed)continue;
            float speed=k?b:a,g=0.5f*t/s/speed;
            p.time=product && (g<0x1p-126f || p.time>0) ? 1 : p.time-g;
            if(cost)g*=cost[0];
            add_term(p,-g,g*(0.5f/p.x+1/speed/s));
            if(!k && !v[i+1].fixed)v[i].off=g/b/s;
        }
        if(cost){
            StageCost q(cost+1+5*i,v[i].span);
            float x=v[i].x,y=v[i+1].x;
            add_term(v[i],q.left(x,y),q.ll());
            add_term(v[i+1],q.right(x,y),float(q.a/q.h/q.h));
            if(!v[i].fixed && !v[i+1].fixed)v[i].off+=q.lr();
        }
    }
    for(uint j=0;j<m;j++){
        Row &r=rows[j]; uint i=(uint(r.endpoint)>>1);
        Pair bounds=slacks(r,v,product);
        float l=bounds.x,h=bounds.y;
        if(product){
            Pair dx=Pair(v[i].step,v[i+1].step);
            float shift=r.left_d*dx.x+r.right_d*dx.y;
            l+=shift;h-=shift;
            float delta=(v[i+1].trial-v[i].trial)+(dx.y-dx.x);
            float a=delta/v[i].span;
            bool deferred=r.a==0 && (!isfinite(a) || (a==0 && delta!=0));
            float b=v[i+(uint(r.endpoint)&1)].x;
            float gap=reciprocal_gap(r,value(r,v,true)+shift,l,h,deferred?0:a,b,v,i);
            if(!isfinite(gap) || !isfinite(delta) || (!deferred && !isfinite(a)))return false;
            if(deferred)r.scale=-r.scale;
            r.a=deferred?delta:a;r.b=gap;r.lo=l;r.hi=h;
        }
        if(!valid_slacks(l,h))return false;
        Pair d=Pair(r.left_d,r.right_d);
        Pair low(d.x/l,d.y/l),high(d.x/h,d.y/h);
        for(uint k=0;k<2;k++){
            Node &p=v[i+k];
            if(p.fixed)continue;
            p.g+=mu*(high[k]-low[k]);
            p.scale+=mu*(abs(high[k])+abs(low[k]));
            p.diag+=(mu*low[k])*low[k]+(mu*high[k])*high[k];
        }
        if(!v[i].fixed && !v[i+1].fixed)
            v[i].off+=(mu*low.x)*low.y+(mu*high.x)*high.y;
    }
    return isfinite(time);
}
__device__ bool factor(Node *v,uint n){
    for(uint i=0;i<n;i++){
        Node &p=v[i];
        p.pivot=p.diag;
        if(i){p.lower=v[i-1].off/v[i-1].pivot;p.pivot-=p.lower*v[i-1].off;}
        if(!(isfinite(p.diag)&&p.pivot>1e-5f*p.diag))return false;
    }
    return true;
}
__device__ void solve(Node *v,uint n){
    for(uint i=1;i<n;i++)v[i].step-=v[i].lower*v[i-1].step;
    for(uint i=0;i<n;i++)v[i].step/=v[i].pivot;
    for(uint i=n-1;i>0;i--)v[i-1].step-=v[i].lower*v[i].step;
}
__device__ float log_delta(float x){
    float y=1+x;
    return y==1 ? x : logf(y)*(x/(y-1));
}
__device__ bool search(Node *v,Row *rows,uint n,uint m,float mu,float alpha,const float *cost){
    float change=0,slope=0;
    for(uint i=0;i<n;i++){
        Node &p=v[i];
        p.trial=fmaf(alpha,p.step,p.x);
        if(!isfinite(p.trial)||(!p.fixed && p.trial<=0))return false;
        float d=p.trial-p.x;
        slope+=d*p.g;
        if(!p.fixed)change-=mu*log_delta(d/p.x);
    }
    for(uint i=0;i+1<n;i++){
        float a=0,b=0,d=0;
        for(uint k=0;k<2;k++){
            Node &p=v[i+k];
            float x=sqrtf(p.x),y=sqrtf(p.trial);
            a+=x;b+=y;
            if(x+y>0)d+=(p.trial-p.x)/(x+y);
        }
        change-=(cost?cost[0]:1.0f)*(v[i].span/a*(d/b));
        if(cost){
            StageCost q(cost+1+5*i,v[i].span);
            double dx=double(v[i].trial)-v[i].x,dy=double(v[i+1].trial)-v[i+1].x;
            double x=v[i].x+.5*dx,y=v[i+1].x+.5*dy;
            if(dx)change=fmaf(float(dx),q.left(x,y),change);
            if(dy)change=fmaf(float(dy),q.right(x,y),change);
        }
    }
    for(uint j=0;j<m;j++){
        Row &r=rows[j];
        Pair next=slacks(r,v,true);
        if(!valid_slacks(next.x,next.y))return false;
        Pair current=slacks(r,v,false);
        uint i=(uint(r.endpoint)>>1);
        float d=r.left_d*(v[i].trial-v[i].x)+r.right_d*(v[i+1].trial-v[i+1].x);
        change-=mu*(log_delta(d/current.x)+log_delta(-d/current.y));
    }
    return slope<0 && isfinite(change) && change<=1e-4f*slope;
}
__device__ bool ordinary_row_products(ProductRow &r,float mu,float span){
    if(modest(r.slope) && modest(r.gap))return true;
    if(!(abs(r.slope)<0x1p12f && abs(r.gap)<0x1p12f))return false;
    float d=min(r.left_d?abs(r.left_d):1.0f,r.right_d?abs(r.right_d):1.0f);
    float slack=max(1.0f,max(r.l,r.h));
    float common=mu*min(1.0f,r.scale);
    float slope_factor=common*min(1.0f,d)/slack/slack;
    float gap_factor=common/max(1.0f,span);
    return (!r.slope || abs(r.slope)*slope_factor>=0x1p-68f)
        && (!r.gap || abs(r.gap)*gap_factor>=0x1p-68f);
}
__device__ bool ordinary_factors(Node *v,ProductRow *rows,uint n,uint m,float mu){
    bool fast=modest(mu);
    for(uint i=0;i<n;i++){
        fast=fast && modest(v[i].span) && modest(v[i].x) && v[i].time<=0 && modest(v[i].time)
             && (v[i].pivot>=0x1p-20f && v[i].pivot<=0x1p32f) && modest(v[i].lower);
    }
    for(uint j=0;j<m && fast;j++){
        ProductRow &r=rows[j];
        fast=r.endpoint<2048 && r.scale>0 && modest(r.scale)
            && modest(r.l) && modest(r.h) && modest(r.left_d) && modest(r.right_d)
            && ordinary_row_products(r,mu,v[uint(r.endpoint)>>1].span);
    }
    return fast;
}
__device__ bool local_step(Node *v,uint n,float tolerance=0x1p-12f){
    for(uint i=0;i<n;i++)if(!(abs(v[i].step)<=tolerance*v[i].x))return false;
    return true;
}
__device__ bool newton_system(Node *v,Row *rows,uint n,uint m,float mu,
                   float &t,float &res,const float *cost){
    if(!assemble(v,rows,n,m,mu,t,false,cost)||!factor(v,n))return false;
    res=0;
    for(uint i=0;i<n;i++){
        if(!isfinite(v[i].g)||!isfinite(v[i].scale))return false;
        if(!v[i].fixed)res=max(res,abs(v[i].g)/v[i].scale);
        v[i].step=-v[i].g;
    }
    return true;
}
__device__ void restart_at_target(Node *v,float *seed,uint n,float &mu,float target){
    mu=target;
    for(uint i=0;i<n;i++)v[i].x=seed[i];
}
extern "C" __global__ void forward(float *state,float *output,
                    Params p) {
    uint lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= p.batch) return;
    float *s=state+lane*p.stride,*out=output+lane*p.width;
    out[0]=1;
    if(s[0]<=0)return;
    uint n=p.n,m=uint(s[1]);float target=s[0],mu=target<1e-3f?min(target*16384,0.02f):target;
    Node *v=(Node *)(s+2);
    Row *rows=(Row *)(v+n);
    const float *cost=p.cost(s);
    float *seed=out+4;
    if(mu>target)for(uint i=0;i<n;i++)seed[i]=v[i].x;
    for(uint it=0;it<=80;){
        if(it==80)mu=target;
        float t,res;
        if(!newton_system(v,rows,n,m,mu,t,res,cost)){
            if(mu==target){out[0]=2;return;}
            restart_at_target(v,seed,n,mu,target);
            continue;
        }
        if(mu>target && res<=0.05f){
            mu=max(target,mu*0.125f);
            continue;
        }
        if(res<=4e-5f){
            out[0]=0;out[1]=t;out[2]=res;out[3]=float(it);
            for(uint i=0;i<n;i++)out[4+i]=v[i].x;
            solve(v,n);
            bool local=local_step(v,n);
            if(!local && search(v,rows,n,m,mu,1,cost)){
                for(uint i=0;i<n;i++)v[i].x=v[i].trial;
                if(!assemble(v,rows,n,m,mu,t,false,cost)||!factor(v,n)){out[0]=2;return;}
                for(uint i=0;i<n;i++)v[i].step=-v[i].g;
                solve(v,n);
                local=local_step(v,n);
            }
            for(uint i=0;i<n;i++){
                v[i].trial=v[i].x;
                if(!local)v[i].step=0;
                v[i].x+=v[i].step;
            }
            if(local && !local_step(v,n,FLT_EPSILON) && assemble(v,rows,n,m,mu,t,false,cost)){
                float polished=0;
                for(uint i=0;i<n;i++)if(!v[i].fixed){
                    float r=abs(v[i].g)/v[i].scale;
                    if(!isfinite(r) || !isfinite(v[i].scale)){polished=INFINITY;break;}
                    polished=max(polished,r);
                }
                if(polished<res){
                    out[1]=t;out[2]=polished;
                    for(uint i=0;i<n;i++)out[4+i]=v[i].x;
                }
            }
            if(!assemble(v,rows,n,m,mu,t,true,cost)||!factor(v,n))out[0]=2;
            else if(!ordinary_factors(v,(ProductRow *)rows,n,m,mu))s[0]=-mu;
            return;
        }
        solve(v,n);
        if(it==80)break;
        float alpha=1;bool accepted=false;
        for(uint k=0;k<28;k++,alpha*=0.5f){
            if(search(v,rows,n,m,mu,alpha,cost)){accepted=true;break;}
            if(k==1 && local_step(v,n,FLT_EPSILON))break;
        }
        if(!accepted){
            if(mu>target){
                restart_at_target(v,seed,n,mu,target);
                continue;
            }
            for(uint i=0;i<n;i++)if(!isfinite(v[i].step)){out[0]=2;return;}
            if(!local_step(v,n,FLT_EPSILON)){out[0]=3;return;}
            out[0]=5;out[1]=t;out[2]=res;out[3]=float(it);
            for(uint i=0;i<n;i++)out[4+i]=v[i].x;
            return;
        }
        it++;
        for(uint i=0;i<n;i++)v[i].x=v[i].trial;
    }
    out[0]=4;
}
__device__ bool conditioned(Node *v,uint n,float &inverse_bound){
    float sign=1,norm=0,inv=0;
    for(uint i=0;i<n;i++){
        float sum=1;
        if(i){sum+=abs(v[i-1].off)/sqrtf(v[i-1].diag)/sqrtf(v[i].diag);if(v[i-1].off>0)sign=-sign;}
        if(i+1<n)sum+=abs(v[i].off)/sqrtf(v[i+1].diag)/sqrtf(v[i].diag);
        if(!v[i].fixed)norm=max(norm,sum);
        v[i].step=v[i].fixed?0:sign*sqrtf(v[i].diag);
    }
    solve(v,n);
    for(uint i=0;i<n;i++){
        if(!isfinite(v[i].step))return false;
        inv=max(inv,abs(v[i].step)*sqrtf(v[i].diag));
    }
    inverse_bound=0;
    if(norm*inv<=2896)return true;
    if(!(norm*inv*FLT_EPSILON<=0x1p-7f))return false;
    for(uint i=0;i<n;i++){
        if(v[i].fixed)continue;
        float root=sqrtf(v[i].diag);
        float margin=root*abs(v[i].step);
        if(i)margin-=abs(v[i-1].off)*abs(v[i-1].step)/root;
        if(i+1<n){
            float edge=abs(v[i].off)/root;
            float coupling=edge/sqrtf(v[i+1].diag);
            if(1+coupling>2896*(1-coupling))return false;
            margin-=edge*abs(v[i+1].step);
        }
        if(!(margin>=0.75f && isfinite(margin)))return false;
    }
    inverse_bound=2*inv;
    return true;
}
__device__ bool checked_residual(Node *v,uint n,bool ordinary){
    float err=0,size=0;
    for(uint i=0;i<n;i++){
        if(ordinary && v[i].step && (abs(v[i].step)<0x1p-32f || abs(v[i].step)>0x1p32f))return false;
        float t=v[i].diag*v[i].step,b=v[i].trial;
        float z=t-b,d=abs(t)+abs(b);
        if(i){float a=v[i-1].off*v[i-1].step;z+=a;d+=abs(a);}
        if(i+1<n){float a=v[i].off*v[i+1].step;z+=a;d+=abs(a);}
        if(!isfinite(z))return false;
        d=min(d,FLT_MAX);
        err=max(err,abs(z));size=max(size,d);
        if(v[i].off==0){
            if(err>1.526e-5f*size)return false;
            err=size=0;
        }
    }
    return err<=1.526e-5f*size;
}
__device__ bool checked_solve(Node *v,uint n){
    for(uint i=0;i<n;i++)v[i].trial=v[i].step;
    solve(v,n);
    return checked_residual(v,n,true);
}
template<typename T> __device__ T number(float x);
template<> __device__ float number<float>(float x){return x;}
template<> __device__ Wide number<Wide>(float x){return wide(x);}
__device__ float rounded(float x){return x;}
__device__ void save(Node &p,float z){p.step=z;}
__device__ void save(Node &p,Wide z){p.step=z.m;p.scale=float(z.e);}
template<typename T> __device__ T current(Node &p);
template<> __device__ float current<float>(Node &p){return p.step;}
template<> __device__ Wide current<Wide>(Node &p){return {p.step,int(p.scale)};}
__device__ Wide magnitude(Wide a){return {abs(a.m),a.e};}
__device__ Wide bigger(Wide a,Wide b){return (a-b).m>0?a:b;}
__device__ bool extended_solve(Node *v,uint n){
    for(uint i=0;i<n;i++){
        Node &p=v[i];
        p.g=p.step;p.trial=p.scale;
        if(i)save(p,current<Wide>(p)-wide(p.lower)*current<Wide>(v[i-1]));
    }
    for(uint i=0;i<n;i++)save(v[i],current<Wide>(v[i])/wide(v[i].pivot));
    for(uint i=n-1;i>0;i--)
        save(v[i-1],current<Wide>(v[i-1])-wide(v[i].lower)*current<Wide>(v[i]));
    Wide err=wide(0),size=wide(0);
    for(uint i=0;i<n;i++){
        Node &p=v[i];
        Wide t=wide(p.diag)*current<Wide>(p),b={p.g,int(p.trial)};
        Wide z=t-b,d=magnitude(t)+magnitude(b);
        if(i){
            Wide a=wide(v[i-1].off)*current<Wide>(v[i-1]);
            z=z+a;d=d+magnitude(a);
        }
        if(i+1<n){
            Wide a=wide(p.off)*current<Wide>(v[i+1]);
            z=z+a;d=d+magnitude(a);
        }
        err=bigger(err,magnitude(z));size=bigger(size,d);
        if(p.off==0){
            if((err-wide(1.526e-5f)*size).m>0)return false;
            err=size=wide(0);
        }
    }
    return true;
}
__device__ Pair subtract_product(Pair sum,float a,float b){
    float p=__fmul_rn(a,b);
    float hi=__fsub_rn(sum.x,p);
    float z=__fsub_rn(hi,sum.x);
    float lo=__fsub_rn(__fsub_rn(sum.x,__fsub_rn(hi,z)),__fadd_rn(p,z));
    return Pair(hi,__fadd_rn(sum.y,__fsub_rn(lo,fmaf(a,b,-p))));
}
__device__ float residual(Node *v,uint i,uint n,bool corrected){
    Pair r=Pair(v[i].trial,0);
    for(uint j=i?i-1:i;j<=min(i+1,n-1);j++){
        float a=i==j?v[i].diag:v[min(i,j)].off;
        r=subtract_product(r,a,v[j].step);
        if(corrected)r=subtract_product(r,a,v[j].g);
    }
    return r.x+r.y;
}
template<bool extended>
__device__ bool refined_solve(Node *v,uint n,float inverse_bound){
    int shift=0;
    if(extended){
        bool nonzero=false;
        for(uint i=0;i<n;i++)if(v[i].step){
            shift=nonzero?max(shift,int(v[i].scale)):int(v[i].scale);
            nonzero=true;
        }
    }
    for(uint i=0;i<n;i++){
        Node &p=v[i];
        if(!(p.diag>=0x1p-32f && p.diag<=0x1p48f))return false;
        if(extended && p.step){
            int e=int(p.scale)-shift;
            if(e < -64)return false;
            p.step*=__uint_as_float(uint(127+e)<<23);
        }
        p.trial=p.step;
    }
    solve(v,n);
    for(uint i=0;i<n;i++)v[i].g=residual(v,i,n,false);
    for(uint i=0;i<n;i++){
        float x=v[i].step;
        v[i].step=v[i].g;
        v[i].g=x;
    }
    solve(v,n);
    float err=0,size=0,terms=0;
    for(uint i=0;i<n;i++){
        float root=sqrtf(v[i].diag);
        float r=residual(v,i,n,true)/root;
        float y=(v[i].g+v[i].step)*root;
        if(!isfinite(r)||!isfinite(y))return false;
        err=max(err,abs(r));
        size=max(size,abs(y));
        terms=max(terms,(abs(v[i].g)+abs(v[i].step))*root+abs(v[i].trial)/root);
        if(!v[i].off){
            float rounding=128*FLT_EPSILON*FLT_EPSILON*terms;
            if(inverse_bound*(err+rounding)>0x1p-15f*size)return false;
            err=size=terms=0;
        }
    }
    for(uint i=0;i<n;i++){
        v[i].step+=v[i].g;
    }
    if(!checked_residual(v,n,!extended))return false;
    if(extended)for(uint i=0;i<n;i++)save(v[i],wide(v[i].step,shift));
    return true;
}
template<typename T,bool extended> __device__ T time_column(Node *v,uint i,uint n){
    if(!v[i].fixed && (!extended || v[i].time<=0))return number<T>(v[i].time);
    if(!v[i].x)return number<T>(0);
    float speed=sqrtf(v[i].x);
    T sum=number<T>(0);
    if(i){
        T pair=number<T>(speed+sqrtf(v[i-1].x));
        sum=sum-number<T>(v[i-1].span)/pair/pair;
    }
    if(i+1<n){
        T pair=number<T>(speed+sqrtf(v[i+1].x));
        sum=sum-number<T>(v[i].span)/pair/pair;
    }
    return sum/number<T>(speed)/number<T>(2);
}
template<typename T> __device__ T mixed_time(Node *v,uint i,const float *cost){
    float a=sqrtf(v[i].x),b=sqrtf(v[i+1].x),s=a+b;
    if(!a || !b)return number<T>(0);
    T mixed=number<T>(v[i].span)/number<T>(2)/number<T>(s)/number<T>(s)/
           number<T>(s)/number<T>(a)/number<T>(b);
    if(!cost)return mixed;
    return mixed*number<T>(cost[0])+number<T>(StageCost(cost+1+5*i,v[i].span).lr());
}
template<typename T> __device__ T gap(ProductRow &r);
template<> __device__ float gap<float>(ProductRow &r){return r.gap;}
template<> __device__ Wide gap<Wide>(ProductRow &r){
    int code=int(r.endpoint)>>11;
    return wide(r.gap,code?code-1024:0);
}
__device__ bool use_endpoint(float selected,float b){return abs(selected)<=abs(b);}
__device__ bool use_endpoint(Wide selected,Wide b){
    return !selected.m || (b.m && (selected.e<b.e ||
        (selected.e==b.e && abs(selected.m)<=abs(b.m))));
}
__device__ float selected_seed(float da,float db,float span,float sum){
    return abs(sum)<abs(db) ? fmaf(db,span,da)/span : sum;
}
__device__ Wide selected_seed(Wide da,Wide db,Wide span,Wide sum){
    int shift=da.e-db.e-span.e;
    if(!da.m || !db.m || shift < -1 || shift > 2)return sum;
    float aligned=da.m*__uint_as_float(uint(127+shift)<<23);
    return wide(fmaf(db.m,span.m,aligned),db.e+span.e)/span;
}
template<typename T> __device__ T correction(float *pair);
template<> __device__ float correction<float>(float *pair){return pair[0];}
template<> __device__ Wide correction<Wide>(float *pair){return wide(pair[0],int(pair[1])-512);}
template<typename T,bool extended>
__device__ bool product(Node *v,ProductRow *rows,uint n,uint m,float barrier,float inverse_bound,
             float *f,float *dr,float *x,float *u,const float *cost,bool reverse,uint corrected=0){
    T zero=number<T>(0),mu=number<T>(barrier);
    for(uint i=0;i<n;i++){
        T rhs=zero;
        if(reverse && !v[i].fixed){
            rhs=number<T>(x[i])+number<T>(u[n-1])*time_column<T,extended>(v,i,n);
            if(i)rhs=rhs+number<T>(u[i-1])/number<T>(v[i-1].span);
            if(i+1<n)rhs=rhs-number<T>(u[i])/number<T>(v[i].span);
        }else if(!v[i].fixed){
            if(i && f[i-1])rhs=rhs-mixed_time<T>(v,i-1,cost)*number<T>(f[i-1]);
            if(i+1<n && f[i+1])rhs=rhs-mixed_time<T>(v,i,cost)*number<T>(f[i+1]);
        }
        save(v[i],v[i].fixed?zero:rhs);
    }
    for(uint pass=0;pass<2;pass++){
        if(bool(pass)==reverse){
            if(cost){
                float *w=dr+4*m;
                T dt=zero;
                for(uint i=0;i<n;i++)if(!v[i].fixed){
                    T t=time_column<T,extended>(v,i,n);
                    if(reverse)dt=dt-current<T>(v[i])*t;
                    else save(v[i],current<T>(v[i])-number<T>(w[0])*t);
                }
                if(reverse)w[0]=rounded(dt);
                for(uint i=0;i+1<n;i++){
                    float *q=w+1+5*i;
                    T h=number<T>(v[i].span),z=number<T>(v[i].x);
                    T rate=(number<T>(v[i+1].x)-z)/h;
                    if(reverse){
                        T left=v[i].fixed?zero:current<T>(v[i]);
                        T right=v[i+1].fixed?zero:current<T>(v[i+1]);
                        T a=(left-right)/h,b=-left;
                        q[0]=rounded(a*rate);
                        q[1]=mixed_cost(widened(left),widened(right),v[i].x,v[i+1].x,v[i].span);
                        q[2]=rounded(b*z);
                        q[3]=rounded(a);q[4]=rounded(b);
                    }else{
                        StageCost seed(q,v[i].span);
                        float x=v[i].x,y=v[i+1].x;
                        if(!v[i].fixed)save(v[i],current<T>(v[i])-number<T>(seed.left(x,y)));
                        if(!v[i+1].fixed)save(v[i+1],current<T>(v[i+1])-number<T>(seed.right(x,y)));
                    }
                }
            }
            for(uint j=0;j<m;j++){
                ProductRow &r=rows[j];
                uint i=(uint(r.endpoint)&2047)>>1,right=uint(r.endpoint)&1;
                T l=number<T>(r.l),h=number<T>(r.h),span=number<T>(v[i].span);
                T a=number<T>(r.slope),b=number<T>(v[i+right].x),scale=number<T>(abs(r.scale));
                if(extended && r.scale<0)a=a/span;
                T d[2]={number<T>(r.left_d),number<T>(r.right_d)};
                T z=mu*gap<T>(r),lo=zero,hi=zero,da=zero,db=zero;
                float *row=dr+4*j;
                if(reverse){
                    T left=v[i].fixed?zero:current<T>(v[i]);
                    T right_step=v[i+1].fixed?zero:current<T>(v[i+1]);
                    T q=mu*(left*d[0]+right_step*d[1]);
                    lo=q/l/l;hi=q/h/h;
                    da=(right_step-left)/span;
                    db=right?right_step:left;
                    row[0]=rounded(-scale*((lo+hi)*a+z*da));
                    row[1]=rounded(-scale*((lo+hi)*b+z*db));
                    row[2]=rounded(scale*lo);row[3]=rounded(scale*hi);
                    if(v[i].fixed!=v[i+1].fixed){
                        uint k=v[i].fixed?0:1;
                        Node &p=v[i+k];
                        if(p.x){
                            T cross=mu*d[0]*d[1]/l/l+mu*d[0]*d[1]/h/h;
                            save(p,current<T>(p)-cross*(k?left:right_step));
                        }
                    }
                }else{
                    da=number<T>(row[0]);db=number<T>(row[1]);
                    T rate=da/span;
                    T selected=right?rate:-rate;
                    float *pairs=dr+4*m+(cost?1+5*(n-1):0);
                    if(extended && j<corrected && pairs[2*j+1]!=0)
                        selected=correction<T>(pairs+2*j);
                    else selected=selected_seed(right?da:-da,db,span,selected+db);
                    T dy=use_endpoint(selected,db)
                        ? (right?-rate:selected)*number<T>(v[i].x)+(right?selected:rate)*number<T>(v[i+1].x)
                        : da*a+db*b;
                    lo=mu*(dy-number<T>(row[2]))/l/l;
                    hi=mu*(dy-number<T>(row[3]))/h/h;
                    #pragma unroll
                    for(uint k=0;k<2;k++){
                        Node &p=v[i+k];
                        if(p.fixed)continue;
                        uint other=i+1-k;
                        T rhs=current<T>(p)-scale*((lo+hi)*d[k]+z*(k==right?selected:(k?rate:-rate)));
                        if(f[other]){
                            T cross=mu*d[0]*d[1]/l/l+mu*d[0]*d[1]/h/h;
                            rhs=rhs-cross*number<T>(f[other]);
                        }
                        save(p,rhs);
                    }
                }
            }
        }
        if(pass==0){
            if(inverse_bound){
                if(!refined_solve<extended>(v,n,inverse_bound))return false;
            }else if(!(extended?extended_solve(v,n):checked_solve(v,n)))return false;
        }
    }
    T dt=zero,prev=zero;
    for(uint i=0;i<n;i++){
        T y=current<T>(v[i]);
        if(reverse){
            if(!v[i].fixed || !v[i].x)continue;
            y=y+number<T>(x[i])+number<T>(u[n-1])*time_column<T,extended>(v,i,n);
            if(i){
                y=y+number<T>(u[i-1])/number<T>(v[i-1].span);
                if(!v[i-1].fixed)y=y-mixed_time<T>(v,i-1,cost)*current<T>(v[i-1]);
            }
            if(i+1<n){
                y=y-number<T>(u[i])/number<T>(v[i].span);
                if(!v[i+1].fixed)y=y-mixed_time<T>(v,i,cost)*current<T>(v[i+1]);
            }
            f[i]=rounded(y);
        }else{
            y=y+number<T>(f[i]);
            x[i]=rounded(y);dt=dt+time_column<T,extended>(v,i,n)*y;
            if(i)u[i-1]=rounded((y-prev)/number<T>(v[i-1].span));
            prev=y;
        }
    }
    if(!reverse)u[n-1]=rounded(dt);
    return true;
}
extern "C" __global__ void products(float *state,float *output,
                     Params p) {
    uint lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= p.batch) return;
    float *s=state+lane*p.stride,*io=output+lane*p.width;
    if(io[0]==0)return;
    uint corrected=uint(max(0.0f,-io[0]-2));
    bool ordinary=io[0]>0,reverse=abs(io[0])==2;
    io[0]=-1;
    uint n=p.n,m=uint(s[1]);float mu=abs(s[0]);
    Node *v=(Node *)(s+2);
    ProductRow *rows=(ProductRow *)(v+n);
    float *f=io+1,*dr=f+n,*x=io+p.width-2*n,*u=x+n;
    float inverse_bound;
    if(!conditioned(v,n,inverse_bound)){io[0]=-2;return;}
    bool fast=s[0]>0 && ordinary;
    if(!reverse)for(uint i=0;i<n;i++)
        if(f[i]!=0 && (!v[i].fixed || v[i].x==0))return;
    if(fast){
        bool ok=reverse?product<float,false>(v,rows,n,m,mu,inverse_bound,f,dr,x,u,p.cost(s),true)
                       :product<float,false>(v,rows,n,m,mu,inverse_bound,f,dr,x,u,p.cost(s),false);
        if(ok){io[0]=1;return;}
    }
    if(product<Wide,true>(v,rows,n,m,mu,inverse_bound,f,dr,x,u,p.cost(s),reverse,corrected))io[0]=1;
}
struct GridPoint { float kind, span, tail, remainder, begin; };
struct Layout { float mu, inputs, fixed_count; };
__device__ bool representable(float x){
    uint bits=__float_as_uint(x)&0x7fffffffu;
    return bits==0 || (bits>=0x00800000u && bits<0x7f800000u);
}
__device__ Wide selected_derivative(float a,float b,const GridPoint& grid){
    Wide slope=wide(a)/wide(grid.span), state=wide(b);
    if(!a || !b || abs(slope.e-state.e)>2)return slope+state;
    int shift=wide(grid.span).e+state.e;
    float head=fmaf(state.m,wide(grid.span).m,rounded(wide(a,-shift)));
    float tail=rounded(wide(grid.tail,-wide(grid.span).e));
    float last=rounded(wide(grid.remainder,-wide(grid.span).e));
    float sum=fmaf(state.m,tail,head)+state.m*last;
    return wide(sum,shift)/wide(grid.span);
}
__device__ Wide velocity_coefficient(float b){
    uint bits=__float_as_uint(b),fraction=bits&0x7fffffffu;
    if(fraction>=0x00800000u)return wide(b);
    return wide((bits>>31)?-float(fraction):float(fraction),-149);
}
__device__ bool pack_row(Row& r,const float *data,float endpoint,
              const GridPoint& grid){
    bool right=uint(endpoint)&1;
    float a=data[0],b=data[1],lo=data[2],hi=data[3];
    if(!(lo<hi) || !representable(a) || !representable(lo) || !representable(hi)
       || (!representable(b) && (a || !isfinite(b))))return false;
    Wide slope=wide(a)/wide(grid.span);
    Wide selected=a?selected_derivative(right?a:-a,b,grid):velocity_coefficient(b);
    if(!isfinite(selected.m) || (a && (slope.e < -126 || slope.e>127)))return false;
    int shift=selected.m?max(0,-126-selected.e):0;
    if(shift && !a)shift=max(shift,-wide(max(abs(lo),abs(hi))).e);
    if(!shift){
        int largest=-126,smallest=127;
        for(uint i=0;i<6;i++){
            Wide entry=i<4?wide(data[i]):(i==4?slope:selected);
            if(entry.m){
                largest=max(largest,entry.e);
                smallest=min(smallest,entry.e);
            }
        }
        shift=max(-126,-largest);
        if(smallest+shift < -126)shift=0;
    }
    if(shift>127)return false;
    float scale=__uint_as_float(uint(127+shift)<<23);
    float d=rounded(wide(selected.m,selected.e+shift));
    float t=rounded(wide(slope.m,slope.e+shift));
    float l=right?-t:d,h=right?d:t;
    if(!isfinite(l)||!isfinite(h)||!isfinite(a*scale)||!isfinite(b*scale)
       || !isfinite(lo*scale)||!isfinite(hi*scale))return false;
    if(!l && !h && !(lo<0 && hi>0))return false;
    r.endpoint=endpoint;r.scale=scale;r.a=a*scale;r.b=a?b*scale:d;
    r.lo=lo*scale;r.hi=hi*scale;r.left_d=l;r.right_d=h;
    return true;
}
__device__ bool restrict_range(Pair& range,float a,float b){
    if(!isfinite(a)||!isfinite(b))return false;
    if(a>0)range.y=min(range.y,b/a);
    else if(a<0)range.x=max(range.x,b/a);
    else if(b<0)return false;
    return range.x<=range.y;
}
__device__ float slope_of(const Row& r){
    return -r.left_d/r.right_d;
}
__device__ Pair line_of(const Row& r,bool lower){
    float b=r.right_d;
    return Pair(slope_of(r),((b>0)==lower?r.lo:r.hi)/b);
}
__device__ void sift_slopes(ushort *indices,uint i,uint n,const Row *rows){
    ushort root=indices[i];
    float slope=slope_of(rows[root]);
    while(2*i+1<n){
        uint child=2*i+1;
        if(child+1<n && slope_of(rows[indices[child]])<slope_of(rows[indices[child+1]]))child++;
        if(slope>=slope_of(rows[indices[child]]))break;
        indices[i]=indices[child];
        i=child;
    }
    indices[i]=root;
}
__device__ int64_t product_word(uint word,float x,float y){
    if(!x || !y)return 0;
    uint a=__float_as_uint(x),b=__float_as_uint(y);
    uint ea=(a>>23)&255,eb=(b>>23)&255;
    uint64_t ma=(a&0x7fffff)|(ea?0x800000:0);
    uint64_t mb=(b&0x7fffff)|(eb?0x800000:0);
    uint64_t product=ma*mb;
    uint bit=max(ea,1u)+max(eb,1u)-2;
    uint i=bit/32,shift=bit%32;
    int64_t sign=((a^b)>>31)?-1:1;
    if(word==i)return sign*int64_t(uint(product<<shift));
    uint64_t rest=product>>(32-shift);
    if(word==i+1)return sign*int64_t(uint(rest));
    return word==i+2?sign*int64_t(rest>>32):0;
}
__device__ bool earlier(Pair a,Pair b,Pair c,Pair d){
    float lhs=(a.y-b.y)*(d.x-c.x),rhs=(c.y-d.y)*(b.x-a.x);
    float scale=max(abs(lhs),abs(rhs));
    if(isfinite(scale) && scale>=0x1p-96f && abs(lhs-rhs)>0x1p-19f*scale
        && min(min(abs(a.y-b.y),abs(d.x-c.x)),min(abs(c.y-d.y),abs(b.x-a.x)))>=0x1p-126f)
        return lhs<rhs;
    int64_t carry=0;
    #pragma unroll 1
    for(uint i=0;i<18;i++){
        carry+=product_word(i,a.y,d.x)+product_word(i,-a.y,c.x)
              +product_word(i,-b.y,d.x)+product_word(i,b.y,c.x)
              +product_word(i,-c.y,b.x)+product_word(i,c.y,a.x)
              +product_word(i,d.y,b.x)+product_word(i,-d.y,a.x);
        carry>>=32;
    }
    return carry<0;
}
__device__ uint build_hull(ushort *ids,uint n,const Row *rows,bool lower){
    uint size=0;
    for(uint j=0;j<n;j++){
        ushort id=ids[j];
        Pair next=line_of(rows[id],lower);
        if(size){
            Pair last=line_of(rows[ids[size-1]],lower);
            if(last.x==next.x){
                if(lower?last.y>=next.y:last.y<=next.y)continue;
                size--;
            }
        }
        while(size>=2){
            Pair a=line_of(rows[ids[size-2]],lower),b=line_of(rows[ids[size-1]],lower);
            if(earlier(a,b,b,next))break;
            size--;
        }
        ids[size++]=id;
    }
    return size;
}
__device__ bool sweep_range(Pair& range,const Row *rows,uint count,ushort *low){
    uint n=0;
    for(uint j=0;j<count;j++)if(rows[j].left_d && rows[j].right_d)low[n++]=ushort(j);
    if(n<2)return true;
    Pair bottom(-INFINITY),top(INFINITY);
    for(uint j=0;j<n;j++){
        const Row& r=rows[low[j]];
        Pair l=line_of(r,true),h=line_of(r,false);
        if(!isfinite(l.x) || !isfinite(l.y) || !isfinite(h.y))return false;
        bottom.x=fmaxf(bottom.x,fmaf(l.x,range.x,l.y));
        bottom.y=fmaxf(bottom.y,fmaf(l.x,range.y,l.y));
        top.x=fminf(top.x,fmaf(h.x,range.x,h.y));
        top.y=fminf(top.y,fmaf(h.x,range.y,h.y));
    }
    if(isfinite(range.y) && bottom.x<top.x && bottom.y<top.y)return true;
    for(uint i=n/2;i-->0;)sift_slopes(low,i,n,rows);
    for(uint i=n-1;i>0;i--){
        ushort last=low[0];
        low[0]=low[i];
        low[i]=last;
        sift_slopes(low,0,i,rows);
    }
    ushort *high=low+n;
    for(uint i=0;i<n;i++)high[i]=low[n-1-i];
    uint nl=build_hull(low,n,rows,true),nh=build_hull(high,n,rows,false);
    uint i=0,j=0;
    while(true){
        Pair l=line_of(rows[low[i]],true),h=line_of(rows[high[j]],false);
        if(!restrict_range(range,l.x-h.x,h.y-l.y))return false;
        if(i+1==nl && j+1==nh)return true;
        if(j+1==nh || (i+1<nl && earlier(l,line_of(rows[low[i+1]],true),
                                         line_of(rows[high[j+1]],false),h)))i++;
        else j++;
    }
}
template<uint max_rows>
__device__ bool project_range(Pair& range,Pair neighbor,Row *rows,uint count,ushort *scratch){
    for(uint j=0;j<count;j++){
        if(rows[j].left_d || !rows[j].right_d)continue;
        if(!restrict_range(neighbor,rows[j].right_d,rows[j].hi)
           || !restrict_range(neighbor,-rows[j].right_d,-rows[j].lo))return false;
    }
    for(uint j=0;j<count;j++){
        Row& r=rows[j];
        float a=r.left_d,b=r.right_d;
        if(!a)continue;
        if(!b){
            if(!restrict_range(range,a,r.hi)||!restrict_range(range,-a,-r.lo))return false;
            continue;
        }
        float low=b>0?r.lo:r.hi,high=b>0?r.hi:r.lo;
        if(!restrict_range(range,copysignf(1.0f,b)*a,
                           copysignf(1.0f,b)*fmaf(-b,neighbor.x,high)))return false;
        if(isfinite(neighbor.y) && !restrict_range(range,-copysignf(1.0f,b)*a,
                           copysignf(1.0f,b)*fmaf(b,neighbor.y,-low)))return false;
        if constexpr (max_rows==1) continue;
        if(max_rows>4 && count>4)continue;
        for(uint other=0;other+1<count;other++){
            uint k=other+uint(other>=j);
            if(!rows[k].left_d || !rows[k].right_d)continue;
            float c=rows[k].right_d;
            float upper=c>0?rows[k].hi:rows[k].lo;
            if(!restrict_range(range,rows[k].left_d/c-a/b,upper/c-low/b))return false;
        }
    }
    return max_rows<=4 || count<=4 || sweep_range(range,rows,count,scratch);
}
__device__ float sum_error(float a,float b,float sum){
    float part=__fsub_rn(sum,a);
    return __fadd_rn(__fsub_rn(a,__fsub_rn(sum,part)),__fsub_rn(b,part));
}
__device__ Pair physical_gaps(float x,float y,const GridPoint& grid,
                     float a,float b,float lo,float hi,bool right){
    float delta=y-x,u=delta/grid.span;
    float residual=fmaf(-u,grid.span,delta)+sum_error(y,-x,delta);
    float du=fmaf(-u,grid.tail,residual)/grid.span;
    float z=right?y:x;
    float ax=a*u,bx=b*z,head=ax+bx;
    float tail=sum_error(ax,bx,head)+fmaf(a,u,-ax)+fmaf(b,z,-bx)+a*du;
    return Pair((head-lo)+tail,(hi-head)-tail);
}
template<uint max_rows>
__device__ void pack_chain(float *state,const float *input,const Layout& layout,
                Params p,ushort *scratch,uint lane){
    float *s=state+lane*p.stride;
    s[0]=0;
    uint n=p.n,m=p.rows();
    Node *v=(Node *)(s+2);
    Row *rows=(Row *)(v+n);
    const GridPoint *grid=(const GridPoint *)(&layout+1);
    const float *ends=(const float *)(grid+n);
    const float *data=input+lane*uint(layout.inputs);
    if(float *cost=p.cost(s)){
        for(uint j=0;j<p.cost_size();j++){
            float value=data[uint(layout.fixed_count)+4*m+j];
            if(!isfinite(value))return;
            cost[j]=value;
        }
        if(cost[0]<0)return;
        for(uint j=1;j<p.cost_size();j+=5){
            double a=cost[j],b=cost[j+1],c=cost[j+2];
            if(a<0 || c<0 || a*c<b*b)return;
        }
    }
    for(uint j=0;j<uint(layout.fixed_count);j++)if(!representable(data[j]))return;
    for(uint i=0;i<n;i++){
        float kind=grid[i].kind;
        float x=kind>0?data[uint(kind)-1]:0;
        if(kind>0 && !(x>0))return;
        if(i && kind<0 && grid[i-1].kind<0)return;
        v[i].fixed=kind!=0;v[i].span=grid[i].span;
        v[i].lower=0.0f;
        v[i].x=x;v[i].trial=kind!=0?x:INFINITY;
    }
    for(uint j=0;j<m;j++){
        uint i=uint(ends[j])>>1;
        if(!pack_row(rows[j],data+uint(layout.fixed_count)+4*j,ends[j],grid[i]))return;
    }
    for(uint i=n-1;i-->0;){
        if(v[i].fixed)continue;
        uint start=uint(grid[i].begin),end=uint(grid[i+1].begin);
        Pair range(v[i].x,v[i].trial);
        if(!project_range<max_rows>(range,Pair(v[i+1].x,v[i+1].trial),rows+start,end-start,max_rows<=4?nullptr:scratch+2*lane*p.width))return;
        v[i].x=range.x;v[i].trial=range.y;
    }
    for(uint i=0;i<n;i++){
        Pair range(v[i].x,v[i].trial);
        if(i)for(uint j=uint(grid[i-1].begin);j<uint(grid[i].begin);j++){
            Row& r=rows[j];
            float x=v[i-1].x;
            if(!restrict_range(range,r.right_d,fmaf(-r.left_d,x,r.hi))
               || !restrict_range(range,-r.right_d,fmaf(r.left_d,x,-r.lo)))return;
        }
        if(!isfinite(range.y)||(!v[i].fixed && range.x>=range.y))return;
        v[i].x=range.x+0.5f*(range.y-range.x);
        if(!v[i].fixed && !(v[i].x>0))return;
    }
    for(uint j=0;j<m;j++){
        Row& r=rows[j];
        uint i=uint(r.endpoint)>>1;
        Pair gap=physical_gaps(v[i].x,v[i+1].x,grid[i],r.a,r.b,r.lo,r.hi,uint(r.endpoint)&1);
        if(!valid_slacks(gap.x,gap.y))return;
        gap=slacks(r,v,false);
        if(!valid_slacks(gap.x,gap.y))return;
    }
    s[1]=float(m);s[0]=layout.mu;
}
extern "C" __global__ void pack_and_phase_one(float *state,
        const float *input,const Layout& layout,
        Params p,ushort *scratch) {
    uint lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= p.batch) return;
    pack_chain<8192>(state,input,layout,p,scratch,lane);
}
extern "C" __global__ void pack_small(float *state,
        const float *input,const Layout& layout,
        Params p) {
    uint lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= p.batch) return;
    pack_chain<4>(state,input,layout,p,nullptr,lane);
}
extern "C" __global__ void pack_single(float *state,
        const float *input,const Layout& layout,
        Params p) {
    uint lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= p.batch) return;
    pack_chain<1>(state,input,layout,p,nullptr,lane);
}
extern "C" __global__ void unpack_forward(float *output,bool *mask,
        const float *result,const float *input,
        const Layout& layout,Params p,
        float *state) {
    uint lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= p.batch) return;
    uint n=p.n;
    const GridPoint *grid=(const GridPoint *)(&layout+1);
    const float *ends=(const float *)(grid+n);
    const float *data=input+lane*uint(layout.inputs);
    const float *out=result+lane*p.width,*x=out+4;
    float *y=output+lane*2*n;
    Node *v=(Node *)(state+lane*p.stride+2);
    ProductRow *rows=(ProductRow *)(v+n);
    const float *cost=p.cost(state+lane*p.stride);
    bool ok=out[0]==0;
    if(ok){
        ok=isfinite(out[1]) && out[1]>0 && out[2]<=4e-5f;
        float time=0;
        for(uint i=0;i<n;i++){
            float kind=grid[i].kind;
            ok=ok && isfinite(x[i]) && (kind==0?x[i]>0:x[i]==(kind<0?0:data[uint(kind)-1]));
            y[i]=x[i];
            float g=kind==0?layout.mu/x[i]:0;
            v[i].g=-g;v[i].scale=g;
        }
        for(uint i=0;i+1<n;i++){
            float u=(x[i+1]-x[i])/grid[i].span;
            ok=ok && isfinite(u);
            y[n+i]=u;
            float speed=sqrtf(x[i])+sqrtf(x[i+1]),t=grid[i].span/speed;
            time+=t;
            for(uint k=i;k<=i+1;k++)if(!v[k].fixed){
                float g=0.5f*t/speed/sqrtf(x[k]);
                if(cost)g*=cost[0];
                v[k].g-=g;v[k].scale+=g;
            }
            if(cost){
                StageCost q(cost+1+5*i,grid[i].span);
                float g=q.right(x[i],x[i+1]),left=q.left(x[i],x[i+1]);
                if(!v[i].fixed){v[i].g+=left;v[i].scale+=abs(left);}
                if(!v[i+1].fixed){v[i+1].g+=g;v[i+1].scale+=abs(g);}
            }
        }
        ok=ok && isfinite(time) && abs(time-out[1])<=2*n*FLT_EPSILON*time;
        y[2*n-1]=out[1];
        for(uint j=0;j<p.rows() && ok;j++){
            uint endpoint=uint(ends[j]),i=endpoint>>1;
            const float *r=data+uint(layout.fixed_count)+4*j;
            float scale=abs(rows[j].scale);
            Pair gap=physical_gaps(x[i],x[i+1],grid[i],r[0]*scale,
                                     r[0]?r[1]*scale:rounded(velocity_coefficient(r[1])*wide(scale)),
                                     r[2]*scale,r[3]*scale,endpoint&1);
            ok=valid_slacks(gap.x,gap.y);
            for(uint k=0;k<2 && ok;k++)if(!v[i+k].fixed){
                float d=k?rows[j].right_d:rows[j].left_d;
                float l=layout.mu*(d/gap.x),h=layout.mu*(d/gap.y);
                v[i+k].g+=h-l;v[i+k].scale+=abs(l)+abs(h);
            }
        }
        for(uint i=0;i<n && ok;i++)if(!v[i].fixed){
            ok=isfinite(v[i].g) && isfinite(v[i].scale) && v[i].scale>0
               && abs(v[i].g)<=1e-4f*v[i].scale;
        }
    }
    if(!ok){
        for(uint i=0;i<2*n;i++)y[i]=NAN;
        for(uint i=0;i<p.stride;i++)state[lane*p.stride+i]=0;
    }
    mask[lane]=ok;
}
extern "C" __global__ void pack_vjp(float *scratch,const float *loss,
        const bool *mask,Params p) {
    uint lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= p.batch) return;
    float *io=scratch+lane*p.width;
    for(uint i=1;i<=p.n;i++)io[i]=0;
    bool ordinary=true,zero=true,valid=true;
    for(uint i=0;i<2*p.n;i++){
        float x=loss[lane*2*p.n+i];
        io[p.width-2*p.n+i]=x;
        ordinary=ordinary && modest(x);
        valid=valid && representable(x);
        zero=zero && !(__float_as_uint(x)&0x7fffffffu);
    }
    io[0]=mask[lane] && valid?(ordinary?2:-2):0;
    if(!mask[lane])io[1]=zero?0:NAN;
}
extern "C" __global__ void unpack_vjp(float *grad,const float *scratch,
        const bool *mask,const Layout& layout,
        Params p) {
    uint lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= p.batch) return;
    const float *io=scratch+lane*p.width;
    const GridPoint *grid=(const GridPoint *)(&layout+1);
    float *dst=grad+lane*uint(layout.inputs);
    bool ok=io[0]==1;
    for(uint i=1;i<p.width && ok;i++)ok=isfinite(io[i]);
    if(!ok){
        float fill=mask[lane]?NAN:io[1];
        for(uint i=0;i<uint(layout.inputs);i++)dst[i]=fill;
        return;
    }
    for(uint i=0;i<p.n;i++)if(grid[i].kind>0)dst[uint(grid[i].kind)-1]=io[1+i];
    for(uint i=uint(layout.fixed_count);i<uint(layout.inputs);i++)
        dst[i]=io[1+p.n+i-uint(layout.fixed_count)];
}
