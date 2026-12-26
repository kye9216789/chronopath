#include <metal_stdlib>
using namespace metal;
// Each thread owns one chain, including its final LDLT factors.
struct Node { float x, fixed, span, g, diag, off, scale, step, trial, pivot, lower, time; };
struct Row { float endpoint, scale, a, b, lo, hi, left_d, right_d; };
struct Params { uint batch, n, stride, width; };

// If the selected endpoint coefficient shrinks, forming the difference
// first can erase the opposite state. Keep differences for short spans
// with nearly equal states and a small velocity coefficient.
bool endpoints(device Row& r){
    return abs((uint(r.endpoint)&1)?r.right_d:r.left_d)<=abs(r.b);
}
float value(device Row& r,device Node *v,bool trial){
    uint i=(uint(r.endpoint)>>1);
    float x=trial?v[i].trial:v[i].x, y=trial?v[i+1].trial:v[i+1].x;
    if(endpoints(r))return fma(r.left_d,x,r.right_d*y);
    return fma(r.a,(y-x)/v[i].span,r.b*((uint(r.endpoint)&1)?y:x));
}
float2 slacks(device Row& r,device Node *v,bool trial){
    if(r.b!=0){
        float y=value(r,v,trial);
        return float2(y-r.lo,r.hi-y);
    }
    uint i=uint(r.endpoint)>>1;
    float slope=trial ? (v[i+1].trial-v[i].trial)/v[i].span
                      : (v[i+1].x-v[i].x)/v[i].span;
    return float2(fma(r.a,slope,-r.lo),fma(-r.a,slope,r.hi));
}
bool valid_slacks(float l,float h){
    return l>0 && h>0 && isfinite(l) && isfinite(h);
}
void add_term(device Node& v,float g,float h){
    if (!v.fixed){ v.g+=g; v.scale+=abs(g); v.diag+=h; }
}
// Extended range, binary32 precision. Each nonzero value is m*2^e,
// 1 <= |m| < 2. Products and pivot divisions operate only on mantissas.
// Align sums before rounding and defer IEEE range conversion to the ABI.
struct Wide { float m; int e; };
Wide wide(float x,int shift=0){
    // Never decode the reserved IEEE exponent as a finite binade.
    if(!isfinite(x))return {NAN,0};
    if(x==0)return {0,0};
    uint bits=as_type<uint>(x);
    return {as_type<float>((bits&0x807fffffu)|0x3f800000u),
            int((bits>>23)&255)-127+shift};
}
Wide operator*(Wide a,Wide b){return wide(a.m*b.m,a.e+b.e);}
Wide operator/(Wide a,Wide b){return wide(a.m/b.m,a.e-b.e);}
Wide operator-(Wide a){return {-a.m,a.e};}
Wide operator+(Wide a,Wide b){
    if(!a.m)return b;
    if(!b.m)return a;
    if(a.e<b.e){Wide t=a;a=b;b=t;}
    // Keep exceptional mantissas in the arithmetic even when the smaller
    // term rounds away. With fast math disabled NaN * 0 propagates.
    float align=a.e-b.e>25?0:as_type<float>(uint(127+b.e-a.e)<<23);
    return wide(a.m+b.m*align,a.e);
}
Wide operator-(Wide a,Wide b){return a+(-b);}
float rounded(Wide a){
    if(!isfinite(a.m))return NAN;
    if(!a.m || a.e < -150)return copysign(0.0f,a.m);
    if(a.e>127)return copysign(INFINITY,a.m);
    if(a.e>=-126)return a.m*as_type<float>(uint(a.e+127)<<23);
    uint units=uint(rint(abs(a.m)*as_type<float>(uint(a.e+276)<<23)));
    return as_type<float>((as_type<uint>(a.m)&0x80000000u)|units);
}
// A product row has no spare word. The low 11 bits select the
// endpoint, the remaining exact integer bits encode a signed shift.
bool modest(float x){return x==0 || (abs(x)>=0x1p-12f && abs(x)<0x1p12f);}
float reciprocal_gap(device Row &r,float y,float l,float h,float a,float b,device Node *v,uint i){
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
// Reuse the eight floats of each forward row once Newton has converged.
// The last correction can be below one ulp of x yet appreciable relative
// to an active slack. Apply it directly to both slacks and update their
// curvature in the saved factors, without changing the reported profile.
struct ProductRow { float endpoint, scale, slope, gap, l, h, left_d, right_d; };
bool assemble(device Node *v,device Row *rows,uint n,uint m,float mu,thread float& time,bool product){
    time=0;
    for(uint i=0;i<n;i++){
        device Node &p=v[i];
        p.g=p.off=p.scale=p.time=0; p.diag=p.fixed;
        if(!p.fixed) add_term(p,-mu/p.x,mu/p.x/p.x);
    }
    for(uint i=0;i+1<n;i++){
        float a=sqrt(v[i].x),b=sqrt(v[i+1].x),s=a+b,t=v[i].span/s;
        if(!(t>0 && isfinite(t)))return false;
        time+=t;
        for(uint k=0;k<2;k++){
            device Node &p=v[i+k];
            // Fixed time derivatives are not needed by Newton. Their
            // unweighted values need not fit even when the product does.
            if(p.fixed)continue;
            float speed=k?b:a,g=0.5f*t/s/speed;
            // The exact partial is strictly positive. If any edge
            // flushed, mark the entire cached column for Wide replay.
            // A positive tag cannot be a time derivative.
            p.time=product && (g==0 || p.time>0) ? 1 : p.time-g;
            add_term(p,-g,g*(0.5f/p.x+1/speed/s));
            if(!k && !v[i+1].fixed)v[i].off=g/b/s;
        }
    }
    for(uint j=0;j<m;j++){
        device Row &r=rows[j]; uint i=(uint(r.endpoint)>>1);
        float2 bounds=slacks(r,v,product);
        float l=bounds.x,h=bounds.y;
        if(product){
            float2 dx=float2(v[i].step,v[i+1].step);
            float shift=dot(float2(r.left_d,r.right_d),dx);
            l+=shift;h-=shift;
            float delta=(v[i+1].trial-v[i].trial)+(dx.y-dx.x);
            float a=delta/v[i].span;
            // A velocity-only row never uses the slope in its value, but
            // the derivative wrt acceleration still needs it. Preserve the
            // polished numerator if the quotient exceeds the ALU range.
            bool deferred=r.a==0 && (!isfinite(a) || (a==0 && delta!=0));
            float b=v[i+(uint(r.endpoint)&1)].x;
            float gap=reciprocal_gap(r,value(r,v,true)+shift,l,h,deferred?0:a,b,v,i);
            if(!isfinite(gap) || !isfinite(delta) || (!deferred && !isfinite(a)))return false;
            // Scale is a positive power of two. Its sign marks a saved
            // numerator and forces the extended product path.
            if(deferred)r.scale=-r.scale;
            r.a=deferred?delta:a;r.b=gap;r.lo=l;r.hi=h;
        }
        if(!valid_slacks(l,h))return false;
        // Form dimensionless ratios before multiplication. mu/slack² can
        // vanish or overflow even when every curvature entry is ordinary.
        float2 d=float2(r.left_d,r.right_d);
        float2 low=d/l,high=d/h;
        for(uint k=0;k<2;k++){
            device Node &p=v[i+k];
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
bool factor(device Node *v,uint n){
    for(uint i=0;i<n;i++){
        device Node &p=v[i];
        p.pivot=p.diag;
        if(i){p.lower=v[i-1].off/v[i-1].pivot;p.pivot-=p.lower*v[i-1].off;}
        if(!(isfinite(p.diag)&&p.pivot>1e-5f*p.diag))return false;
    }
    return true;
}
void solve(device Node *v,uint n){
    for(uint i=1;i<n;i++)v[i].step-=v[i].lower*v[i-1].step;
    for(uint i=0;i<n;i++)v[i].step/=v[i].pivot;
    for(uint i=n-1;i>0;i--)v[i-1].step-=v[i].lower*v[i].step;
}
float log_delta(float x){
    float y=1+x;
    return y==1 ? x : log(y)*(x/(y-1));
}
bool search(device Node *v,device Row *rows,uint n,uint m,float mu,float alpha){
    float change=0,slope=0;
    for(uint i=0;i<n;i++){
        device Node &p=v[i];
        p.trial=fma(alpha,p.step,p.x);
        if(!isfinite(p.trial)||(!p.fixed && p.trial<=0))return false;
        float d=p.trial-p.x;
        slope+=d*p.g;
        if(!p.fixed)change-=mu*log_delta(d/p.x);
    }
    for(uint i=0;i+1<n;i++){
        float a=0,b=0,d=0;
        for(uint k=0;k<2;k++){
            device Node &p=v[i+k];
            float x=sqrt(p.x),y=sqrt(p.trial);
            a+=x;b+=y;
            if(x+y>0)d+=(p.trial-p.x)/(x+y);
        }
        change-=v[i].span/a*(d/b);
    }
    for(uint j=0;j<m;j++){
        device Row &r=rows[j];
        float2 next=slacks(r,v,true);
        if(!valid_slacks(next.x,next.y))return false;
        float2 current=slacks(r,v,false);
        uint i=(uint(r.endpoint)>>1);
        float d=r.left_d*(v[i].trial-v[i].x)+r.right_d*(v[i+1].trial-v[i+1].x);
        change-=mu*(log_delta(d/current.x)+log_delta(-d/current.y));
    }
    return slope<0 && isfinite(change) && change<=1e-4f*slope;
}
bool ordinary_row_products(device ProductRow &r,float mu,float span){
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

// Classify the immutable factors once. A negative stored barrier marks
// an exceptional lane after convergence. The host retains the original mu.
bool ordinary_factors(device Node *v,device ProductRow *rows,uint n,uint m,float mu){
    // Seven factors of at most 12 exponent bits plus 13 bits for
    // row accumulation leave room for the residual. Retry from intact
    // inputs before contracting any solution outside the output budget.
    bool fast=modest(mu);
    for(uint i=0;i<n;i++){
        fast=fast && modest(v[i].span) && modest(v[i].x) && v[i].time<=0 && modest(v[i].time)
             && (v[i].pivot>=0x1p-20f && v[i].pivot<=0x1p32f) && modest(v[i].lower);
    }
    for(uint j=0;j<m && fast;j++){
        device ProductRow &r=rows[j];
        fast=r.endpoint<2048 && r.scale>0 && modest(r.scale)
            && modest(r.l) && modest(r.h) && modest(r.left_d) && modest(r.right_d)
            && ordinary_row_products(r,mu,v[uint(r.endpoint)>>1].span);
    }
    return fast;
}

bool local_step(device Node *v,uint n,float tolerance=0x1p-12f){
    for(uint i=0;i<n;i++)if(!(abs(v[i].step)<=tolerance*v[i].x))return false;
    return true;
}

bool newton_system(device Node *v,device Row *rows,uint n,uint m,float mu,
                   thread float &t,thread float &res){
    if(!assemble(v,rows,n,m,mu,t,false)||!factor(v,n))return false;
    res=0;
    for(uint i=0;i<n;i++){
        if(!isfinite(v[i].g)||!isfinite(v[i].scale))return false;
        if(!v[i].fixed)res=max(res,abs(v[i].g)/v[i].scale);
        v[i].step=-v[i].g;
    }
    return true;
}

void restart_at_target(device Node *v,device float *seed,uint n,thread float &mu,float target){
    mu=target;
    for(uint i=0;i<n;i++)v[i].x=seed[i];
}

kernel void forward(device float *state [[buffer(0)]],device float *output [[buffer(1)]],
                    constant Params& p [[buffer(2)]],uint lane [[thread_position_in_grid]]){
    device float *s=state+lane*p.stride,*out=output+lane*p.width;
    out[0]=1;
    if(s[0]<=0)return;
    uint n=p.n,m=uint(s[1]);float target=s[0],mu=target<1e-3f?min(target*16384,0.02f):target;
    device Node *v=(device Node *)(s+2);
    device Row *rows=(device Row *)(v+n);
    device float *seed=out+4;
    if(mu>target)for(uint i=0;i<n;i++)seed[i]=v[i].x;
    for(uint it=0;it<=80;){
        if(it==80)mu=target;
        float t,res;
        if(!newton_system(v,rows,n,m,mu,t,res)){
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
            if(!local && search(v,rows,n,m,mu,1)){
                for(uint i=0;i<n;i++)v[i].x=v[i].trial;
                if(!assemble(v,rows,n,m,mu,t,false)||!factor(v,n)){out[0]=2;return;}
                for(uint i=0;i<n;i++)v[i].step=-v[i].g;
                solve(v,n);
                local=local_step(v,n);
            }
            for(uint i=0;i<n;i++){
                v[i].trial=v[i].x;
                if(!local)v[i].step=0;
                v[i].x+=v[i].step;
            }
            if(!assemble(v,rows,n,m,mu,t,true)||!factor(v,n))out[0]=2;
            else if(!ordinary_factors(v,(device ProductRow *)rows,n,m,mu))s[0]=-mu;
            return;
        }
        solve(v,n);
        if(it==80)break;
        float alpha=1;bool accepted=false;
        for(uint k=0;k<28;k++,alpha*=0.5f){
            if(search(v,rows,n,m,mu,alpha)){accepted=true;break;}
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

bool conditioned(device Node *v,uint n,thread float &inverse_bound){
    float sign=1,norm=0,inv=0;
    for(uint i=0;i<n;i++){
        float sum=1;
        if(i){sum+=abs(v[i-1].off)/sqrt(v[i-1].diag)/sqrt(v[i].diag);if(v[i-1].off>0)sign=-sign;}
        if(i+1<n)sum+=abs(v[i].off)/sqrt(v[i+1].diag)/sqrt(v[i].diag);
        if(!v[i].fixed)norm=max(norm,sum);
        v[i].step=v[i].fixed?0:sign*sqrt(v[i].diag);
    }
    solve(v,n);
    for(uint i=0;i<n;i++){
        if(!isfinite(v[i].step))return false;
        inv=max(inv,abs(v[i].step)*sqrt(v[i].diag));
    }
    inverse_bound=0;
    if(norm*inv<=2896)return true;
    if(!(norm*inv*FLT_EPSILON<=0x1p-7f))return false;
    for(uint i=0;i<n;i++){
        if(v[i].fixed)continue;
        float root=sqrt(v[i].diag);
        float margin=root*abs(v[i].step);
        if(i)margin-=abs(v[i-1].off)*abs(v[i-1].step)/root;
        if(i+1<n){
            float edge=abs(v[i].off)/root;
            float coupling=edge/sqrt(v[i+1].diag);
            if(1+coupling>2896*(1-coupling))return false;
            margin-=edge*abs(v[i+1].step);
        }
        if(!(margin>=0.75f && isfinite(margin)))return false;
    }
    inverse_bound=2*inv;
    return true;
}
// Check each independent solve in its own units.
bool checked_residual(device Node *v,uint n,bool ordinary){
    float err=0,size=0;
    for(uint i=0;i<n;i++){
        if(ordinary && v[i].step && (abs(v[i].step)<0x1p-32f || abs(v[i].step)>0x1p32f))return false;
        float t=v[i].diag*v[i].step,b=v[i].trial;
        float z=t-b,d=abs(t)+abs(b);
        if(i){float a=v[i-1].off*v[i-1].step;z+=a;d+=abs(a);}
        if(i+1<n){float a=v[i].off*v[i+1].step;z+=a;d+=abs(a);}
        if(!isfinite(z))return false;
        // A finite residual can have a denominator larger than MAX.
        // Capping that positive sum only tightens the backward-error test.
        d=min(d,FLT_MAX);
        err=max(err,abs(z));size=max(size,d);
        // Fixed nodes split the factorization into independent blocks.
        if(v[i].off==0){
            if(err>1.526e-5f*size)return false;
            err=size=0;
        }
    }
    return err<=1.526e-5f*size;
}

bool checked_solve(device Node *v,uint n){
    for(uint i=0;i<n;i++)v[i].trial=v[i].step;
    solve(v,n);
    return checked_residual(v,n,true);
}

template<typename T> T number(float x);
template<> float number<float>(float x){return x;}
template<> Wide number<Wide>(float x){return wide(x);}
float rounded(float x){return x;}
void save(device Node &p,float z){p.step=z;}
void save(device Node &p,Wide z){p.step=z.m;p.scale=float(z.e);}
template<typename T> T current(device Node &p);
template<> float current<float>(device Node &p){return p.step;}
template<> Wide current<Wide>(device Node &p){return {p.step,int(p.scale)};}
Wide magnitude(Wide a){return {abs(a.m),a.e};}
Wide bigger(Wide a,Wide b){return (a-b).m>0?a:b;}

bool extended_solve(device Node *v,uint n){
    for(uint i=0;i<n;i++){
        device Node &p=v[i];
        p.g=p.step;p.trial=p.scale;
        if(i)save(p,current<Wide>(p)-wide(p.lower)*current<Wide>(v[i-1]));
    }
    for(uint i=0;i<n;i++)save(v[i],current<Wide>(v[i])/wide(v[i].pivot));
    for(uint i=n-1;i>0;i--)
        save(v[i-1],current<Wide>(v[i-1])-wide(v[i].lower)*current<Wide>(v[i]));
    Wide err=wide(0),size=wide(0);
    for(uint i=0;i<n;i++){
        device Node &p=v[i];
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

float2 subtract_product(float2 sum,float a,float b){
    float p=a*b;
    float hi=sum.x-p;
    float z=hi-sum.x;
    float lo=(sum.x-(hi-z))-(p+z);
    return float2(hi,sum.y+(lo-fma(a,b,-p)));
}

float residual(device Node *v,uint i,uint n,bool corrected){
    float2 r=float2(v[i].trial,0);
    for(uint j=i?i-1:i;j<=min(i+1,n-1);j++){
        float a=i==j?v[i].diag:v[min(i,j)].off;
        r=subtract_product(r,a,v[j].step);
        if(corrected)r=subtract_product(r,a,v[j].g);
    }
    return r.x+r.y;
}

template<bool extended>
bool refined_solve(device Node *v,uint n,float inverse_bound){
    int shift=0;
    if(extended){
        bool nonzero=false;
        for(uint i=0;i<n;i++)if(v[i].step){
            shift=nonzero?max(shift,int(v[i].scale)):int(v[i].scale);
            nonzero=true;
        }
    }
    for(uint i=0;i<n;i++){
        device Node &p=v[i];
        if(!(p.diag>=0x1p-32f && p.diag<=0x1p48f))return false;
        if(extended && p.step){
            int e=int(p.scale)-shift;
            if(e < -64)return false;
            p.step*=as_type<float>(uint(127+e)<<23);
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
        float root=sqrt(v[i].diag);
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

// d(span/(sqrt(x)+sqrt(y)))/dx. A prescribed stop has no column.
// Evaluate incident edges in product units before rounding, including
// both sides of an interior fixed node. Reuse a free sum only when
// every incident contribution survived assembly.
template<typename T,bool extended> T time_column(device Node *v,uint i,uint n){
    if(!v[i].fixed && (!extended || v[i].time<=0))return number<T>(v[i].time);
    if(!v[i].x)return number<T>(0);
    float speed=sqrt(v[i].x);
    T sum=number<T>(0);
    if(i){
        T pair=number<T>(speed+sqrt(v[i-1].x));
        sum=sum-number<T>(v[i-1].span)/pair/pair;
    }
    if(i+1<n){
        T pair=number<T>(speed+sqrt(v[i+1].x));
        sum=sum-number<T>(v[i].span)/pair/pair;
    }
    return sum/number<T>(speed)/number<T>(2);
}

template<typename T> T mixed_time(device Node *v,uint i){
    float a=sqrt(v[i].x),b=sqrt(v[i+1].x),s=a+b;
    if(!a || !b)return number<T>(0);
    return number<T>(v[i].span)/number<T>(2)/number<T>(s)/number<T>(s)/
           number<T>(s)/number<T>(a)/number<T>(b);
}
template<typename T> T gap(device ProductRow &r);
template<> float gap<float>(device ProductRow &r){return r.gap;}
template<> Wide gap<Wide>(device ProductRow &r){
    int code=int(r.endpoint)>>11;
    return wide(r.gap,code?code-1024:0);
}

bool use_endpoint(float selected,float b){return abs(selected)<=abs(b);}
bool use_endpoint(Wide selected,Wide b){
    return !selected.m || (b.m && (selected.e<b.e ||
        (selected.e==b.e && abs(selected.m)<=abs(b.m))));
}

// Near cancellation, rounding da/span before adding db may give a
// spurious zero. Fuse the numerator in common units before division.
float selected_seed(float da,float db,float span,float sum){
    return abs(sum)<abs(db) ? fma(db,span,da)/span : sum;
}
Wide selected_seed(Wide da,Wide db,Wide span,Wide sum){
    int shift=da.e-db.e-span.e;
    // Outside adjacent binades cancellation cannot remove leading bits.
    if(!da.m || !db.m || shift < -1 || shift > 2)return sum;
    float aligned=da.m*as_type<float>(uint(127+shift)<<23);
    return wide(fma(db.m,span.m,aligned),db.e+span.e)/span;
}

template<typename T> T correction(device float *pair);
template<> float correction<float>(device float *pair){return pair[0];}
template<> Wide correction<Wide>(device float *pair){return wide(pair[0],int(pair[1])-512);}

// Both directions use the same mixed columns. In particular, varying a
// zero primal coefficient still differentiates the row's spatial gradient.
template<typename T,bool extended>
bool product(device Node *v,device ProductRow *rows,uint n,uint m,float barrier,float inverse_bound,
             device float *f,device float *dr,device float *x,device float *u,bool reverse,uint corrected=0){
    T zero=number<T>(0),mu=number<T>(barrier);
    for(uint i=0;i<n;i++){
        T rhs=zero;
        if(reverse && !v[i].fixed){
            rhs=number<T>(x[i])+number<T>(u[n-1])*time_column<T,extended>(v,i,n);
            if(i)rhs=rhs+number<T>(u[i-1])/number<T>(v[i-1].span);
            if(i+1<n)rhs=rhs-number<T>(u[i])/number<T>(v[i].span);
        }else if(!v[i].fixed){
            if(i && f[i-1])rhs=rhs-mixed_time<T>(v,i-1)*number<T>(f[i-1]);
            if(i+1<n && f[i+1])rhs=rhs-mixed_time<T>(v,i)*number<T>(f[i+1]);
        }
        save(v[i],v[i].fixed?zero:rhs);
    }
    for(uint pass=0;pass<2;pass++){
        if(bool(pass)==reverse){
            for(uint j=0;j<m;j++){
                device ProductRow &r=rows[j];
                uint i=(uint(r.endpoint)&2047)>>1,right=uint(r.endpoint)&1;
                T l=number<T>(r.l),h=number<T>(r.h),span=number<T>(v[i].span);
                T a=number<T>(r.slope),b=number<T>(v[i+right].x),scale=number<T>(abs(r.scale));
                if(extended && r.scale<0)a=a/span;
                T d[2]={number<T>(r.left_d),number<T>(r.right_d)};
                T z=mu*gap<T>(r),lo=zero,hi=zero,da=zero,db=zero;
                device float *row=dr+4*j;
                if(reverse){
                    // A fixed slot accumulates parameter gradients and
                    // never participates in the free adjoint contraction.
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
                        device Node &p=v[i+k];
                        if(p.x){
                            T cross=mu*d[0]*d[1]/l/l+mu*d[0]*d[1]/h/h;
                            save(p,current<T>(p)-cross*(k?left:right_step));
                        }
                    }
                }else{
                    da=number<T>(row[0]);db=number<T>(row[1]);
                    // The seed may cancel independently of the primal row.
                    T rate=da/span;
                    T dd[2]={-rate,rate};
                    // Host corrections use the original span. Only read
                    // entries that fit before the end of the profile.
                    device float *pairs=dr+4*m;
                    if(extended && j<corrected && pairs[2*j+1]!=0)
                        dd[right]=correction<T>(pairs+2*j);
                    else dd[right]=selected_seed(right?da:-da,db,span,dd[right]+db);
                    T dy=use_endpoint(dd[right],db)
                        ? dd[0]*number<T>(v[i].x)+dd[1]*number<T>(v[i+1].x)
                        : da*a+db*b;
                    lo=mu*(dy-number<T>(row[2]))/l/l;
                    hi=mu*(dy-number<T>(row[3]))/h/h;
                    for(uint k=0;k<2;k++){
                        device Node &p=v[i+k];
                        if(p.fixed)continue;
                        uint other=i+1-k;
                        T rhs=current<T>(p)-scale*((lo+hi)*d[k]+z*dd[k]);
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
                if(!v[i-1].fixed)y=y-mixed_time<T>(v,i-1)*current<T>(v[i-1]);
            }
            if(i+1<n){
                y=y-number<T>(u[i])/number<T>(v[i].span);
                if(!v[i+1].fixed)y=y-mixed_time<T>(v,i)*current<T>(v[i+1]);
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

kernel void products(device float *state [[buffer(0)]],device float *output [[buffer(1)]],
                     constant Params& p [[buffer(2)]],uint lane [[thread_position_in_grid]]){
    device float *s=state+lane*p.stride,*io=output+lane*p.width;
    if(io[0]==0)return;
    uint corrected=uint(max(0.0f,-io[0]-2));
    bool ordinary=io[0]>0,reverse=abs(io[0])==2;
    io[0]=-1;
    uint n=p.n,m=uint(s[1]);float mu=abs(s[0]);
    device Node *v=(device Node *)(s+2);
    device ProductRow *rows=(device ProductRow *)(v+n);
    device float *f=io+1,*dr=f+n,*x=io+p.width-2*n,*u=x+n;
    float inverse_bound;
    if(!conditioned(v,n,inverse_bound)){io[0]=-2;return;}
    bool fast=s[0]>0 && ordinary;
    if(!reverse)for(uint i=0;i<n;i++)
        if(f[i]!=0 && (!v[i].fixed || v[i].x==0))return;
    if(fast){
        bool ok=reverse?product<float,false>(v,rows,n,m,mu,inverse_bound,f,dr,x,u,true)
                       :product<float,false>(v,rows,n,m,mu,inverse_bound,f,dr,x,u,false);
        if(ok){io[0]=1;return;}
    }
    if(product<Wide,true>(v,rows,n,m,mu,inverse_bound,f,dr,x,u,reverse,corrected))io[0]=1;
}

#ifdef CHRONOPATH_TORCH
struct GridPoint { float kind, span, tail, remainder, begin; };
struct Layout { float mu, inputs, fixed_count; };

bool representable(float x){
    uint bits=as_type<uint>(x)&0x7fffffffu;
    return bits==0 || (bits>=0x00800000u && bits<0x7f800000u);
}

Wide selected_derivative(float a,float b,device const GridPoint& grid){
    Wide slope=wide(a)/wide(grid.span), state=wide(b);
    if(!a || !b || abs(slope.e-state.e)>2)return slope+state;
    int shift=wide(grid.span).e+state.e;
    float head=fma(state.m,wide(grid.span).m,rounded(wide(a,-shift)));
    float tail=rounded(wide(grid.tail,-wide(grid.span).e));
    float last=rounded(wide(grid.remainder,-wide(grid.span).e));
    float sum=fma(state.m,tail,head)+state.m*last;
    return wide(sum,shift)/wide(grid.span);
}

Wide velocity_coefficient(float b){
    uint bits=as_type<uint>(b),fraction=bits&0x7fffffffu;
    if(fraction>=0x00800000u)return wide(b);
    return wide((bits>>31)?-float(fraction):float(fraction),-149);
}
bool pack_row(device Row& r,device const float *data,float endpoint,
              device const GridPoint& grid){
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
    float scale=as_type<float>(uint(127+shift)<<23);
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

bool restrict_range(thread float2& range,float a,float b){
    if(!isfinite(a)||!isfinite(b))return false;
    if(a>0)range.y=min(range.y,b/a);
    else if(a<0)range.x=max(range.x,b/a);
    else if(b<0)return false;
    return range.x<=range.y;
}

float slope_of(device const Row& r){
    return -r.left_d/r.right_d;
}

float2 line_of(device const Row& r,bool lower){
    float b=r.right_d;
    return float2(slope_of(r),((b>0)==lower?r.lo:r.hi)/b);
}

void sift_slopes(device ushort *indices,uint i,uint n,device const Row *rows){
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

void accumulate_product(thread long *bins,float x,float y){
    if(!x || !y)return;
    uint a=as_type<uint>(x),b=as_type<uint>(y);
    uint ea=(a>>23)&255,eb=(b>>23)&255;
    ulong ma=(a&0x7fffff)|(ea?0x800000:0);
    ulong mb=(b&0x7fffff)|(eb?0x800000:0);
    ulong product=ma*mb;
    uint bit=max(ea,1u)+max(eb,1u)-2;
    uint i=bit/32,shift=bit%32;
    long sign=((a^b)>>31)?-1:1;
    bins[i]+=sign*long(uint(product<<shift));
    ulong rest=product>>(32-shift);
    bins[i+1]+=sign*long(uint(rest));
    bins[i+2]+=sign*long(rest>>32);
}

bool earlier(float2 a,float2 b,float2 c,float2 d){
    float lhs=(a.y-b.y)*(d.x-c.x),rhs=(c.y-d.y)*(b.x-a.x);
    float scale=max(abs(lhs),abs(rhs));
    if(isfinite(scale) && scale>=0x1p-96f && abs(lhs-rhs)>0x1p-19f*scale
        && min(min(abs(a.y-b.y),abs(d.x-c.x)),min(abs(c.y-d.y),abs(b.x-a.x)))>=0x1p-126f)
        return lhs<rhs;
    long bins[18]={};
    accumulate_product(bins,a.y,d.x);
    accumulate_product(bins,-a.y,c.x);
    accumulate_product(bins,-b.y,d.x);
    accumulate_product(bins,b.y,c.x);
    accumulate_product(bins,-c.y,b.x);
    accumulate_product(bins,c.y,a.x);
    accumulate_product(bins,d.y,b.x);
    accumulate_product(bins,-d.y,a.x);
    for(uint i=0;i<17;i++)bins[i+1]+=bins[i]>>32;
    return bins[17]<0;
}

uint build_hull(device ushort *ids,uint n,device const Row *rows,bool lower){
    uint size=0;
    for(uint j=0;j<n;j++){
        ushort id=ids[j];
        float2 next=line_of(rows[id],lower);
        if(size){
            float2 last=line_of(rows[ids[size-1]],lower);
            if(last.x==next.x){
                if(lower?last.y>=next.y:last.y<=next.y)continue;
                size--;
            }
        }
        while(size>=2){
            float2 a=line_of(rows[ids[size-2]],lower),b=line_of(rows[ids[size-1]],lower);
            if(earlier(a,b,b,next))break;
            size--;
        }
        ids[size++]=id;
    }
    return size;
}

bool sweep_range(thread float2& range,device const Row *rows,uint count,device ushort *low){
    uint n=0;
    for(uint j=0;j<count;j++)if(rows[j].left_d && rows[j].right_d)low[n++]=ushort(j);
    if(n<2)return true;
    float2 bottom(-INFINITY),top(INFINITY);
    for(uint j=0;j<n;j++){
        device const Row& r=rows[low[j]];
        float2 l=line_of(r,true),h=line_of(r,false);
        if(!all(isfinite(l)) || !isfinite(h.y))return false;
        bottom=max(bottom,fma(float2(l.x),range,float2(l.y)));
        top=min(top,fma(float2(h.x),range,float2(h.y)));
    }
    if(isfinite(range.y) && all(bottom<top))return true;
    for(uint i=n/2;i-->0;)sift_slopes(low,i,n,rows);
    for(uint i=n-1;i>0;i--){
        ushort last=low[0];
        low[0]=low[i];
        low[i]=last;
        sift_slopes(low,0,i,rows);
    }
    device ushort *high=low+n;
    for(uint i=0;i<n;i++)high[i]=low[n-1-i];
    uint nl=build_hull(low,n,rows,true),nh=build_hull(high,n,rows,false);
    uint i=0,j=0;
    while(true){
        float2 l=line_of(rows[low[i]],true),h=line_of(rows[high[j]],false);
        if(!restrict_range(range,l.x-h.x,h.y-l.y))return false;
        if(i+1==nl && j+1==nh)return true;
        if(j+1==nh || (i+1<nl && earlier(l,line_of(rows[low[i+1]],true),
                                         line_of(rows[high[j+1]],false),h)))i++;
        else j++;
    }
}

template<uint max_rows>
bool project_range(thread float2& range,float2 neighbor,device Row *rows,uint count,device ushort *scratch){
    for(uint j=0;j<count;j++){
        if(rows[j].left_d || !rows[j].right_d)continue;
        if(!restrict_range(neighbor,rows[j].right_d,rows[j].hi)
           || !restrict_range(neighbor,-rows[j].right_d,-rows[j].lo))return false;
    }
    for(uint j=0;j<count;j++){
        device Row& r=rows[j];
        float a=r.left_d,b=r.right_d;
        if(!a)continue;
        if(!b){
            if(!restrict_range(range,a,r.hi)||!restrict_range(range,-a,-r.lo))return false;
            continue;
        }
        float low=b>0?r.lo:r.hi,high=b>0?r.hi:r.lo;
        if(!restrict_range(range,copysign(1.0f,b)*a,
                           copysign(1.0f,b)*fma(-b,neighbor.x,high)))return false;
        if(isfinite(neighbor.y) && !restrict_range(range,-copysign(1.0f,b)*a,
                           copysign(1.0f,b)*fma(b,neighbor.y,-low)))return false;
        if(max_rows==1 || (max_rows>4 && count>4))continue;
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

float sum_error(float a,float b,float sum){
    float part=sum-a;
    return (a-(sum-part))+(b-part);
}

float2 physical_gaps(float x,float y,device const GridPoint& grid,
                     float a,float b,float lo,float hi,bool right){
    float delta=y-x,u=delta/grid.span;
    float residual=fma(-u,grid.span,delta)+sum_error(y,-x,delta);
    float du=fma(-u,grid.tail,residual)/grid.span;
    float z=right?y:x;
    float ax=a*u,bx=b*z,head=ax+bx;
    float tail=sum_error(ax,bx,head)+fma(a,u,-ax)+fma(b,z,-bx)+a*du;
    return float2((head-lo)+tail,(hi-head)-tail);
}

template<uint max_rows>
void pack_chain(device float *state,device const float *input,device const Layout& layout,
                constant Params& p,device ushort *scratch,uint lane){
    device float *s=state+lane*p.stride;
    s[0]=0;
    uint n=p.n,m=(p.stride-2-12*n)/8;
    device Node *v=(device Node *)(s+2);
    device Row *rows=(device Row *)(v+n);
    device const GridPoint *grid=(device const GridPoint *)(&layout+1);
    device const float *ends=(device const float *)(grid+n);
    device const float *data=input+lane*uint(layout.inputs);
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
        float2 range(v[i].x,v[i].trial);
        if(!project_range<max_rows>(range,float2(v[i+1].x,v[i+1].trial),rows+start,end-start,max_rows<=4?nullptr:scratch+2*lane*p.width))return;
        v[i].x=range.x;v[i].trial=range.y;
    }
    for(uint i=0;i<n;i++){
        float2 range(v[i].x,v[i].trial);
        if(i)for(uint j=uint(grid[i-1].begin);j<uint(grid[i].begin);j++){
            device Row& r=rows[j];
            float x=v[i-1].x;
            if(!restrict_range(range,r.right_d,fma(-r.left_d,x,r.hi))
               || !restrict_range(range,-r.right_d,fma(r.left_d,x,-r.lo)))return;
        }
        if(!isfinite(range.y)||(!v[i].fixed && range.x>=range.y))return;
        v[i].x=range.x+0.5f*(range.y-range.x);
        if(!v[i].fixed && !(v[i].x>0))return;
    }
    for(uint j=0;j<m;j++){
        device Row& r=rows[j];
        uint i=uint(r.endpoint)>>1;
        float2 gap=physical_gaps(v[i].x,v[i+1].x,grid[i],r.a,r.b,r.lo,r.hi,uint(r.endpoint)&1);
        if(!valid_slacks(gap.x,gap.y))return;
        gap=slacks(r,v,false);
        if(!valid_slacks(gap.x,gap.y))return;
    }
    s[1]=float(m);s[0]=layout.mu;
}

kernel void pack_and_phase_one(device float *state [[buffer(0)]],
        device const float *input [[buffer(1)]],device const Layout& layout [[buffer(2)]],
        constant Params& p [[buffer(3)]],device ushort *scratch [[buffer(4)]],
        uint lane [[thread_position_in_grid]]){
    pack_chain<8192>(state,input,layout,p,scratch,lane);
}

kernel void pack_small(device float *state [[buffer(0)]],
        device const float *input [[buffer(1)]],device const Layout& layout [[buffer(2)]],
        constant Params& p [[buffer(3)]],uint lane [[thread_position_in_grid]]){
    pack_chain<4>(state,input,layout,p,nullptr,lane);
}

kernel void pack_single(device float *state [[buffer(0)]],
        device const float *input [[buffer(1)]],device const Layout& layout [[buffer(2)]],
        constant Params& p [[buffer(3)]],uint lane [[thread_position_in_grid]]){
    pack_chain<1>(state,input,layout,p,nullptr,lane);
}

kernel void unpack_forward(device float *output [[buffer(0)]],device bool *mask [[buffer(1)]],
        device const float *result [[buffer(2)]],device const float *input [[buffer(3)]],
        device const Layout& layout [[buffer(4)]],constant Params& p [[buffer(5)]],
        device float *state [[buffer(6)]],
        uint lane [[thread_position_in_grid]]){
    uint n=p.n;
    device const GridPoint *grid=(device const GridPoint *)(&layout+1);
    device const float *ends=(device const float *)(grid+n);
    device const float *data=input+lane*uint(layout.inputs);
    device const float *out=result+lane*p.width,*x=out+4;
    device float *y=output+lane*2*n;
    device Node *v=(device Node *)(state+lane*p.stride+2);
    device ProductRow *rows=(device ProductRow *)(v+n);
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
            float speed=sqrt(x[i])+sqrt(x[i+1]),t=grid[i].span/speed;
            time+=t;
            for(uint k=i;k<=i+1;k++)if(!v[k].fixed){
                float g=0.5f*t/speed/sqrt(x[k]);
                v[k].g-=g;v[k].scale+=g;
            }
        }
        ok=ok && isfinite(time) && abs(time-out[1])<=2*n*FLT_EPSILON*time;
        y[2*n-1]=out[1];
        for(uint j=0;j<(p.stride-2-12*n)/8 && ok;j++){
            uint endpoint=uint(ends[j]),i=endpoint>>1;
            device const float *r=data+uint(layout.fixed_count)+4*j;
            float scale=abs(rows[j].scale);
            float2 gap=physical_gaps(x[i],x[i+1],grid[i],r[0]*scale,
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

kernel void pack_vjp(device float *scratch [[buffer(0)]],device const float *loss [[buffer(1)]],
        device const bool *mask [[buffer(2)]],constant Params& p [[buffer(3)]],
        uint lane [[thread_position_in_grid]]){
    device float *io=scratch+lane*p.width;
    for(uint i=1;i<=p.n;i++)io[i]=0;
    bool ordinary=true,zero=true,valid=true;
    for(uint i=0;i<2*p.n;i++){
        float x=loss[lane*2*p.n+i];
        io[p.width-2*p.n+i]=x;
        ordinary=ordinary && modest(x);
        valid=valid && representable(x);
        zero=zero && !(as_type<uint>(x)&0x7fffffffu);
    }
    io[0]=mask[lane] && valid?(ordinary?2:-2):0;
    if(!mask[lane])io[1]=zero?0:NAN;
}

kernel void unpack_vjp(device float *grad [[buffer(0)]],device const float *scratch [[buffer(1)]],
        device const bool *mask [[buffer(2)]],device const Layout& layout [[buffer(3)]],
        constant Params& p [[buffer(4)]],uint lane [[thread_position_in_grid]]){
    device const float *io=scratch+lane*p.width;
    device const GridPoint *grid=(device const GridPoint *)(&layout+1);
    device float *dst=grad+lane*uint(layout.inputs);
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
#endif
