#include <metal_stdlib>
using namespace metal;
// Each thread owns one chain, including its final LDLT factors.
struct Node { float x, fixed, span, g, diag, off, scale, step, trial, pivot, lower, time; };
struct Row { float i, right, a, b, lo, hi, left_d, right_d; };
struct Params { uint batch, n, stride, width; };

float value(device Row& r,device Node *v,bool trial){
    uint i=uint(r.i);
    float x=trial?v[i].trial:v[i].x, y=trial?v[i+1].trial:v[i+1].x;
    return fma(r.a,(y-x)/v[i].span,r.b*(r.right?y:x));
}
void add_term(device Node& v,float g,float h){
    if (!v.fixed){ v.g+=g; v.scale+=abs(g); v.diag+=h; }
}
bool assemble(device Node *v,device Row *rows,uint n,uint m,float mu,thread float& time){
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
        device Row &r=rows[j]; uint i=uint(r.i);
        float y=value(r,v,false),l=y-r.lo,h=r.hi-y;
        if(!(l>0 && h>0))return false;
        float w=mu/h-mu/l,c=mu/l/l+mu/h/h;
        for(uint k=0;k<2;k++){
            float d=k?r.right_d:r.left_d;
            device Node &p=v[i+k];
            if(!p.fixed){p.g+=w*d;p.scale+=(mu/h+mu/l)*abs(d);p.diag+=c*d*d;}
        }
        if(!v[i].fixed && !v[i+1].fixed)v[i].off+=c*r.left_d*r.right_d;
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
        if(!(y>r.lo && y<r.hi))return false;
        uint i=uint(r.i);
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
        if(!assemble(v,rows,n,m,mu,t)||!factor(v,n)){out[0]=2;return;}
        float res=0;
        for(uint i=0;i<n;i++){
            if(!isfinite(v[i].g)||!isfinite(v[i].scale)){out[0]=2;return;}
            if(!v[i].fixed)res=max(res,abs(v[i].g)/v[i].scale);
            v[i].step=-v[i].g;
        }
        if(res<=4e-5f){
            out[0]=0;out[1]=t;out[2]=res;out[3]=float(it);
            for(uint i=0;i<n;i++)out[4+i]=v[i].x;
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
kernel void products(device float *state [[buffer(0)]],device float *output [[buffer(1)]],
                     constant Params& p [[buffer(2)]],uint lane [[thread_position_in_grid]]){
    device float *s=state+lane*p.stride,*io=output+lane*p.width;
    if(io[0]==0)return;
    bool reverse=io[0]==2;
    io[0]=-1;
    uint n=p.n,m=uint(s[1]);float mu=s[0];
    device Node *v=(device Node *)(s+2);
    device Row *rows=(device Row *)(v+n);
    device float *f=io+1,*dr=f+n,*x=io+p.width-2*n,*u=x+n;
    if(!conditioned(v,n)){io[0]=-2;return;}
    for(uint i=0;i<n;i++){
        float b=0;
        if(reverse){
            b=x[i]+u[n-1]*v[i].time;
            if(i)b+=u[i-1]/v[i-1].span;
            if(i+1<n)b-=u[i]/v[i].span;
            if(v[i].fixed && v[i].x>0)f[i]=b;
        }else{
            if(f[i]!=0 && (!v[i].fixed || v[i].x==0))return;
            if(i)b-=cross_time(v,i-1)*f[i-1];
            if(i+1<n)b-=cross_time(v,i)*f[i+1];
        }
        v[i].step=v[i].fixed?0:b;
    }
    for(uint pass=0;pass<2;pass++){
        if(uint(reverse)==pass){
            for(uint j=0;j<m;j++){
                device Row &r=rows[j];uint i=uint(r.i);
                float y=value(r,v,false),l=y-r.lo,h=r.hi-y;
                float w=mu/h-mu/l,L=mu/l/l,H=mu/h/h;
                float a=(v[i+1].x-v[i].x)/v[i].span,b=v[i+uint(r.right)].x;
                for(uint k=0;k<2;k++){
                    if(v[i+k].fixed)continue;
                    float d=k?r.right_d:r.left_d,other=k?r.left_d:r.right_d;
                    float c=(L+H)*d;
                    float4 mixed=float4(c*a+w*(k?1.f:-1.f)/v[i].span,
                        c*b+w*float(k==uint(r.right)),-L*d,-H*d);
                    uint z=i+1-k;
                    float cross=c*other;
                    if(reverse){
                        for(uint t=0;t<4;t++)dr[4*j+t]-=v[i+k].step*mixed[t];
                        if(v[z].fixed && v[z].x>0)f[z]-=v[i+k].step*cross;
                    }else{
                        for(uint t=0;t<4;t++)v[i+k].step-=dr[4*j+t]*mixed[t];
                        v[i+k].step-=cross*f[z];
                    }
                }
            }
        }
        if(!pass){
            for(uint i=0;i<n;i++)v[i].trial=v[i].step;
            solve(v,n);
            float err=0,size=0;
            for(uint i=0;i<n;i++){
                float t=v[i].diag*v[i].step,b=v[i].trial;
                float z=t-b,d=abs(t)+abs(b);
                if(i){float a=v[i-1].off*v[i-1].step;z+=a;d+=abs(a);}
                if(i+1<n){float a=v[i].off*v[i+1].step;z+=a;d+=abs(a);}
                if(!isfinite(z)||!isfinite(d))return;
                err=max(err,abs(z));size=max(size,d);
            }
            if(err>1.526e-5f*size)return;
        }
    }
    float dt=0;
    for(uint i=0;i<n;i++){
        if(reverse){
            if(v[i].fixed && v[i].x>0){
                if(i)f[i]-=cross_time(v,i-1)*v[i-1].step;
                if(i+1<n)f[i]-=cross_time(v,i)*v[i+1].step;
            }
        }else{
            x[i]=v[i].step+f[i];dt+=v[i].time*x[i];
            if(i)u[i-1]=(x[i]-x[i-1])/v[i-1].span;
        }
    }
    if(!reverse)u[n-1]=dt;
    io[0]=1;
}
