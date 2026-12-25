#include <metal_stdlib>
using namespace metal;
// Each thread owns one chain, including its final LDLT factors.
struct Node { float x, fixed, span, g, diag, off, scale, step, trial, pivot, lower, time; };
struct Row { float endpoint, scale, a, b, lo, hi, left_d, right_d; };
struct Params { uint batch, n, stride, width; };

float value(device Row& r,device Node *v,bool trial){
    uint i=(uint(r.endpoint)>>1);
    float x=trial?v[i].trial:v[i].x, y=trial?v[i+1].trial:v[i+1].x;
    // A cancelled endpoint is structurally absent. Forming y-(y-x)
    // loses the active slack when x is much smaller than y.
    if(r.left_d==0)return r.right_d*y;
    if(r.right_d==0)return r.left_d*x;
    return fma(r.a,(y-x)/v[i].span,r.b*((uint(r.endpoint)&1)?y:x));
}
bool valid_slacks(float l,float h){
    return l>0 && h>0 && isfinite(l) && isfinite(h);
}
void add_term(device Node& v,float g,float h){
    if (!v.fixed){ v.g+=g; v.scale+=abs(g); v.diag+=h; }
}
// Avoid subtracting two nearly equal rounded reciprocals. With opposite
// bounds their sum is safe, and y can be evaluated before the ALU flushes it.
// Away from the midpoint the direct difference is well conditioned.
float reciprocal_gap(device Row &r,float y,float l,float h,float a,float b,bool lift){
    if(lift)y=fma(r.a*0x1p96f,a,(r.b*0x1p96f)*b);
    if(r.lo<=0 && r.hi>=0 && min(l,h)>=0.5f*max(l,h)){
        float center=r.lo+r.hi;
        if(lift)center*=0x1p96f;
        // Halve first in the top binade so 2*y cannot overflow.
        if(max(abs(y),abs(center))>=0x1p126f)
            return ((y-0.5f*center)/max(l,h))/min(l,h)*2;
        return ((y+(y-center))/max(l,h))/min(l,h);
    }
    return (1/h-1/l)*(lift?0x1p96f:1);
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
            if(p.x==0)continue;
            float speed=k?b:a,g=0.5f*t/s/speed;
            p.time-=g;
            add_term(p,-g,g*(0.5f/p.x+1/speed/s));
            if(!k && !p.fixed && !v[i+1].fixed)v[i].off=g/b/s;
        }
    }
    for(uint j=0;j<m;j++){
        device Row &r=rows[j]; uint i=(uint(r.endpoint)>>1);
        float y=value(r,v,product),l=y-r.lo,h=r.hi-y;
        // A separately rounded product can move a narrow slack by
        // many ulps even when x is accurate. Fuse the bound subtraction
        // on acceleration-only rows, including nonbinary row scales.
        if(r.b==0){
            float slope=product ? (v[i+1].trial-v[i].trial)/v[i].span
                                : (v[i+1].x-v[i].x)/v[i].span;
            l=fma(r.a,slope,-r.lo);
            h=fma(-r.a,slope,r.hi);
        }
        if(product){
            float2 dx=float2(v[i].step,v[i+1].step);
            float shift=dot(float2(r.left_d,r.right_d),dx);
            l+=shift;h-=shift;
            float a=((v[i+1].trial-v[i].trial)+(dx.y-dx.x))/v[i].span;
            float b=v[i+(uint(r.endpoint)&1)].x;
            bool weak=max(abs(r.left_d),abs(r.right_d))<0x1p-64f;
            float gap=reciprocal_gap(r,y+shift,l,h,a,b,weak);
            r.a=a;r.b=gap;r.lo=l;r.hi=h;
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
        float y=value(r,v,true),x=value(r,v,false);
        if(!valid_slacks(y-r.lo,r.hi-y))return false;
        uint i=(uint(r.endpoint)>>1);
        float d=r.left_d*(v[i].trial-v[i].x)+r.right_d*(v[i+1].trial-v[i+1].x);
        change-=mu*(log_delta(d/(x-r.lo))+log_delta(-d/(r.hi-x)));
    }
    return slope<0 && isfinite(change) && change<=1e-4f*slope;
}
kernel void forward(device float *state [[buffer(0)]],device float *output [[buffer(1)]],
                    constant Params& p [[buffer(2)]],uint lane [[thread_position_in_grid]]){
    device float *s=state+lane*p.stride,*out=output+lane*p.width;
    out[0]=1;
    if(s[0]<=0)return;
    uint n=p.n,m=uint(s[1]);float mu=s[0];
    device Node *v=(device Node *)(s+2);
    device Row *rows=(device Row *)(v+n);
    for(uint it=0;it<=80;it++){
        float t;
        if(!assemble(v,rows,n,m,mu,t,false)||!factor(v,n)){out[0]=2;return;}
        float res=0;
        for(uint i=0;i<n;i++){
            if(!isfinite(v[i].g)||!isfinite(v[i].scale)){out[0]=2;return;}
            if(!v[i].fixed)res=max(res,abs(v[i].g)/v[i].scale);
            v[i].step=-v[i].g;
        }
        if(res<=4e-5f){
            out[0]=0;out[1]=t;out[2]=res;out[3]=float(it);
            for(uint i=0;i<n;i++)out[4+i]=v[i].x;
            solve(v,n);
            // Limit the optional polish to local steps (about six
            // times the convergence threshold). Keep the rounded
            // iterate for reconstructing the original row slacks.
            for(uint i=0;i<n;i++){
                v[i].trial=v[i].x;
                if(!isfinite(v[i].step) || abs(v[i].step)>0x1p-12f*v[i].x)
                    v[i].step=0;
                v[i].x+=v[i].step;
            }
            if(!assemble(v,rows,n,m,mu,t,true)||!factor(v,n))out[0]=2;
            return;
        }
        solve(v,n);
        float alpha=1;bool accepted=false;
        for(uint k=0;k<28;k++,alpha*=0.5f){
            if(search(v,rows,n,m,mu,alpha)){accepted=true;break;}
        }
        if(!accepted){out[0]=3;return;}
        for(uint i=0;i<n;i++)v[i].x=v[i].trial;
    }
    out[0]=4;
}

// Mixed free/fixed time curvature. Stops have no tangent.
float cross_time(device Node *v,uint i){
    float a=sqrt(v[i].x),b=sqrt(v[i+1].x),s=a+b;
    return a*b>0 ? 0.5f*v[i].span/s/s/s/a/b : 0;
}
bool conditioned(device Node *v,uint n){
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
    return norm*inv<=2896;
}
// Check each independent solve in its own units.
bool checked_solve(device Node *v,uint n){
    for(uint i=0;i<n;i++)v[i].trial=v[i].step;
    solve(v,n);
    float err=0,size=0;
    for(uint i=0;i<n;i++){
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

// Restore after applying the row scale. A lifted value below 2^-30
// represents an IEEE subnormal. Store its bits without using FTZ arithmetic.
float add_loss(float previous,float raw,float scale){
    float value=raw*scale;
    if(!isfinite(value))return previous+(raw*0x1p-96f)*scale;
    if(abs(value)>=0x1p31f || abs(previous)>=0x1p31f)
        return previous+value*0x1p-96f;
    // A preceding weak-row pass may itself have stored a subnormal.
    // Decode its bits before the ALU can flush it on the next addition.
    uint bits=as_type<uint>(previous),mag=bits&0x7fffffffu;
    float prior=mag<0x800000u ? float(mag)*((bits>>31)?-0x1p-53f:0x1p-53f)
                               : previous*0x1p96f;
    value+=prior;
    if(value==0 || abs(value)>=0x1p-30f)return value*0x1p-96f;
    float units=rint(abs(value)*0x1p53f);
    return as_type<float>((as_type<uint>(value)&0x80000000u)|uint(units));
}

float2 row_rhs(float4 seed,float a,float b,float span,uint right,
               float2 low,float2 high,float l,float h,float mu,float gap){
    float dy=seed.x*a+seed.y*b;
    float2 dd=float2(-seed.x,seed.x)/span;
    dd[right]+=seed.y;
    // An uncoupled endpoint contributes exactly zero even if the
    // opposite endpoint needs the overflow retry.
    float2 curvature=low*((dy-seed.z)/l)+high*((dy-seed.w)/h);
    return mu*(select(curvature,float2(0), (low==0)&(high==0))+dd*gap);
}

// Split only when both extremes are present. The two solves use the
// same factors. A large cotangent (even on another block) must not
// prevent a tiny one from being lifted before assembly and division.
float loss_component(float value,bool split,bool tiny){
    if(split && (abs(value)<0x1p-32f)!=tiny)return 0;
    return tiny ? value*0x1p96f : value;
}

bool pullback(device Node *v,device ProductRow *rows,uint n,uint m,float mu,
              device float *f,device float *dr,device float *x,device float *u,float mode){
    bool split=mode==4;
    for(uint pass=0;pass<=uint(split);pass++){
        bool tiny=mode==3 || pass==1;
        float time=loss_component(u[n-1],split,tiny);
        for(uint i=0;i<n;i++){
            float b=loss_component(x[i],split,tiny)+time*v[i].time;
            if(i)b+=loss_component(u[i-1],split,tiny)/v[i-1].span;
            if(i+1<n)b-=loss_component(u[i],split,tiny)/v[i].span;
            // Forward gradient storage is scratch after factorization.
            if(v[i].fixed && v[i].x>0)v[i].g=b;
            v[i].step=v[i].fixed?0:b;
        }
        if(!checked_solve(v,n))return false;
        for(uint j=0;j<m;j++){
            device ProductRow &r=rows[j];
            uint i=uint(r.endpoint)>>1,right=uint(r.endpoint)&1;
            float l=r.l,h=r.h,span=v[i].span,a=r.slope,b=v[i+right].x;
            float2 d=float2(r.left_d,r.right_d),low=d/l,high=d/h;
            float2 step=float2(v[i].step,v[i+1].step);
            // Weak rows can lose both the value and the contraction even
            // with ordinary loss weights. Lift the row independently.
            bool weak=max(abs(d.x),abs(d.y))<0x1p-64f;
            float gap=r.gap;
            float cross=(mu*low.x)*low.y+(mu*high.x)*high.y;
            if(weak){
                low=(d*0x1p96f)/l;
                high=(d*0x1p96f)/h;
            }
            // Cancel the row lift before contracting a large adjoint.
            bool lifted=weak && all(abs(step)<0x1p16f);
            float2 weight=weak && !lifted ? step*0x1p-96f : step;
            float dl=mu*dot(weight,low)/l,dh=mu*dot(weight,high)/h;
            float2 dd=float2((weight.y-weight.x)/span,weight[right]);
            float4 raw=float4(-(dl+dh)*float2(a,b)-mu*gap*dd,dl,dh);
            if(!tiny && !lifted){
                float4 grad=raw*r.scale;
                if(any((raw!=0) & (grad==0)))return false;
                for(uint t=0;t<4;t++)dr[4*j+t]=grad[t];
            }else{
                for(uint t=0;t<4;t++){
                    uint index=4*j+t;
                    float scale=r.scale;
                    if(tiny && lifted){
                        if(scale>=0x1p-30f)scale*=0x1p-96f;
                        else raw[t]*=0x1p-96f;
                    }
                    dr[index]=add_loss(dr[index],raw[t],scale);
                }
            }
            if(v[i].fixed && v[i].x>0)v[i].g-=step.y*cross;
            if(v[i+1].fixed && v[i+1].x>0)v[i+1].g-=step.x*cross;
        }
        for(uint i=0;i<n;i++){
            if(!v[i].fixed || v[i].x==0)continue;
            float g=v[i].g;
            if(i)g-=cross_time(v,i-1)*v[i-1].step;
            if(i+1<n)g-=cross_time(v,i)*v[i+1].step;
            f[i]=tiny ? add_loss(f[i],g,1) : g;
        }
    }
    return true;
}

// Accumulate moving endpoints in the same units as large row directions.
void fixed_rhs(float cross,float seed,thread float &rhs,device float &heavy,thread bool &large){
    float term=cross*seed;
    if(abs(term)<0x1p108f)rhs-=term;
    else{
        heavy-=cross*(seed*0x1p-96f);
        large=true;
    }
}

kernel void products(device float *state [[buffer(0)]],device float *output [[buffer(1)]],
                     constant Params& p [[buffer(2)]],uint lane [[thread_position_in_grid]]){
    device float *s=state+lane*p.stride,*io=output+lane*p.width;
    if(io[0]==0)return;
    float mode=io[0];
    io[0]=-1;
    uint n=p.n,m=uint(s[1]);float mu=s[0];
    device Node *v=(device Node *)(s+2);
    device ProductRow *rows=(device ProductRow *)(v+n);
    device float *f=io+1,*dr=f+n,*x=io+p.width-2*n,*u=x+n;
    // Only a successful final assemble can supply a product lane. It
    // checked and saved the corrected slacks. Products never change
    // x or the rows, so both directions reuse that finite-slack invariant.
    if(!conditioned(v,n)){io[0]=-2;return;}
    if(mode>=2){
        if(pullback(v,rows,n,m,mu,f,dr,x,u,mode))io[0]=1;
        return;
    }
    bool large=false,small=false;
    for(uint i=0;i<n;i++){
        float b=0;
        if(f[i]!=0 && (!v[i].fixed || v[i].x==0))return;
        if(!v[i].fixed && i && f[i-1]!=0)fixed_rhs(cross_time(v,i-1),f[i-1],b,x[i],large);
        if(!v[i].fixed && i+1<n && f[i+1]!=0)fixed_rhs(cross_time(v,i),f[i+1],b,x[i],large);
        v[i].g=0;
        v[i].step=v[i].fixed?0:b;
    }
    for(uint j=0;j<m;j++){
        device ProductRow &r=rows[j];
        uint i=uint(r.endpoint)>>1,right=uint(r.endpoint)&1;
        float l=r.l,h=r.h,span=v[i].span,a=r.slope,b=v[i+right].x;
        float2 d=float2(r.left_d,r.right_d),low=d/l,high=d/h;
        float cross=(mu*low.x)*low.y+(mu*high.x)*high.y;
        float4 input=float4(dr[4*j],dr[4*j+1],dr[4*j+2],dr[4*j+3]);
        // b multiplies a prescribed zero at a stop. Discard this exact
        // null column before unit conversion can turn it into Inf * 0.
        if(b==0)input.y=0;
        bool weak=max(abs(d.x),abs(d.y))<0x1p-64f;
        float gap=r.gap;
        if(weak){
            low=(d*0x1p96f)/l;
            high=(d*0x1p96f)/h;
        }
        float4 seed=input*r.scale;
        bool lift=weak;
        if(weak && any(abs(seed)>=0x1p16f)){
            seed=r.scale>1 ? input*(r.scale*0x1p-96f) : seed*0x1p-96f;
            lift=false;
        }else if(!weak && all(abs(seed)<0x1p-64f) && any(input!=0)){
            seed=r.scale>1 ? seed*0x1p96f : input*(r.scale*0x1p96f);
            lift=true;
        }
        if(any((input!=0) & (seed==0)))return;
        float2 rhs=row_rhs(seed,a,b,span,right,low,high,l,h,mu,gap);
        if(lift){
            // Keep tiny solutions lifted through differencing and time
            // contraction. A large tangent on a weak row may already
            // produce an ordinary result.
            for(uint k=0;k<2;k++){
                if(v[i+k].fixed)continue;
                if(abs(rhs[k])<0x1p32f){
                    v[i+k].g-=rhs[k];
                    small=true;
                    rhs[k]=0;
                }else rhs[k]*=0x1p-96f;
            }
        }
        // The mixed derivative can amplify even a modest seed by two
        // inverse slacks. Route by the actual RHS, leaving 20 bits for
        // summation (<=8192 rows) and the residual. On overflow recompute
        // in smaller units, before multiplying by the row scale.
        bool2 big=!(abs(rhs)<0x1p108f);
        if(any(big)){
            large=true;
            // A shift of 96 leaves the smallest routed magnitude at
            // 2^12, with headroom for both curvature and accumulation.
            float2 scaled=rhs*0x1p-96f;
            if(!all(isfinite(rhs))){
                float4 heavy=!weak && r.scale>1 ? input*(r.scale*0x1p-96f) : seed*0x1p-96f;
                scaled=row_rhs(heavy,a,b,span,right,low,high,l,h,mu,gap);
            }
            // The zeroed output slots hold a separate RHS. Never shrink
            // the other endpoint, other rows or prescribed directions.
            for(uint k=0;k<2;k++){
                if(!big[k] || v[i+k].fixed)continue;
                if(!isfinite(scaled[k]) || scaled[k]==0)return;
                x[i+k]-=scaled[k];
                rhs[k]=0;
            }
        }
        for(uint k=0;k<2;k++){
            if(v[i+k].fixed)continue;
            v[i+k].step-=rhs[k];
            uint z=i+1-k;
            if(f[z]!=0){
                float b0=v[i+k].step;
                fixed_rhs(cross,f[z],b0,x[i+k],large);
                v[i+k].step=b0;
            }
        }
    }
    if(!checked_solve(v,n))return;
    if(large){
        for(uint i=0;i<n;i++){
            float ordinary=v[i].step;
            v[i].step=x[i];
            x[i]=ordinary;
        }
        if(!checked_solve(v,n))return;
        for(uint i=0;i<n;i++)v[i].step=x[i]+v[i].step*0x1p96f;
    }
    float dt=0;
    for(uint i=0;i<n;i++){
        x[i]=v[i].step+f[i];dt+=v[i].time*x[i];
        if(i)u[i-1]=(x[i]-x[i-1])/v[i-1].span;
    }
    u[n-1]=dt;
    if(small){
        for(uint i=0;i<n;i++)v[i].step=v[i].g;
        if(!checked_solve(v,n))return;
        float time=0;
        for(uint i=0;i<n;i++){
            float dx=v[i].step;
            x[i]=add_loss(x[i],dx,1);
            time+=v[i].time*dx;
            if(i)u[i-1]=add_loss(u[i-1],(dx-v[i-1].step)/v[i-1].span,1);
        }
        u[n-1]=add_loss(dt,time,1);
    }
    io[0]=1;
}
