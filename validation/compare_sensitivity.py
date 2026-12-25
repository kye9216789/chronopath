"""Independent objective-only Decimal solves for fixed-mu directional checks."""
from decimal import Decimal as D, getcontext
import json
import random
import subprocess

getcontext().prec = 82
base = list(map(D, [.25, .36, 1, 0, -1, 1, 1, .2, -1, 1.2, 1, 0, -1, 1]))
spans = list(map(D, [.6, 2*(.85-.3), 2*(1.5-.85)]))
weights = list(map(D, [.3, -.1, .9, -.6, -.5, 1.2, .3, 1.4]))


def evaluate(p, x, y):
    z = [p[0], x, y, p[1]]
    controls, slacks = [], [x, y]
    time = D(0)
    for i, h in enumerate(spans):
        u = (z[i+1]-z[i])/h
        controls.append(u)
        time += h/(z[i].sqrt()+z[i+1].sqrt())
        a, b, lo, hi = p[2+4*i:6+4*i]
        value = a*u + b*z[i+(i == 1)]
        slacks.extend([value-lo, hi-value])
    assert min(slacks) > 0
    # One logarithm of the product keeps the finite-difference oracle small.
    product = D(1)
    for s in slacks:
        product *= s
    return time-D(.05)*product.ln(), z+controls+[time]


def solve(p):
    x, y, h = D('.75'), D('1.3'), D('1e-19')
    for _ in range(20):
        f = {(a,b): evaluate(p, x+a*h, y+b*h)[0]
             for a in (-1,0,1) for b in (-1,0,1)}
        gx = (f[1,0]-f[-1,0])/(2*h)
        gy = (f[0,1]-f[0,-1])/(2*h)
        if max(abs(gx),abs(gy)) < D('1e-32'):
            return evaluate(p,x,y)[1]
        xx = (f[1,0]+f[-1,0]-2*f[0,0])/h**2
        yy = (f[0,1]+f[0,-1]-2*f[0,0])/h**2
        xy = (f[1,1]+f[-1,-1]-f[1,-1]-f[-1,1])/(4*h**2)
        det = xx*yy-xy**2
        assert xx > 0 and det > 0
        x -= (yy*gx-xy*gy)/det
        y -= (xx*gy-xy*gx)/det
    raise AssertionError('Decimal solve')


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def run():
    rng = random.Random(1503)
    vectors = [[float(i==j) for i in range(14)] for j in range(14)]
    vectors += [[rng.uniform(-1,1) for _ in base] for _ in range(6)]
    data = ''.join(' '.join(map(str,v))+'\n' for v in vectors)
    lines = subprocess.check_output(['target/debug/examples/sensitivity'],input=data,text=True)
    grad,*jv = [list(map(D,json.loads(s))) for s in lines.splitlines()]
    h = D('1e-12')
    maxima = [D(0)]*3
    for direction,j in zip(vectors,jv,strict=True):
        d = list(map(D,direction))
        plus,minus = [solve([a+t*b for a,b in zip(base,d)]) for t in (h,-h)]
        ref = [(x-y)/(2*h) for x,y in zip(plus,minus)]
        loss = (dot(weights,plus)-dot(weights,minus))/(2*h)
        errors = [max(abs(a-b) for a,b in zip(j,ref,strict=True)),
                  abs(dot(grad,d)-loss),abs(dot(grad,d)-dot(weights,j))]
        maxima = list(map(max,maxima,errors))
    assert max(maxima)<D('1e-10'), maxima
    print('20 coupled directions JVP loss transpose',*(f'{x:.5E}' for x in maxima))


def scalar():
    def root(p, mu):
        lo, hi = D(0), min(D(1),p)
        for _ in range(210):
            x = (lo+hi)/2
            g = mu*(1/(p-x)+1/(1-x)-2/(1+x)-1/x)-1/(x*x.sqrt())
            if g > 0:
                hi = x
            else:
                lo = x
        return x, 2/x.sqrt()

    output = subprocess.check_output(['target/debug/examples/sensitivity','scalar'],text=True)
    assert len(output.splitlines()) == 15
    errors = [D(0)]*4
    h = D('1e-20')
    for line in output.splitlines():
        mu,p,z,dx,dt,loss = map(D,json.loads(line))
        xp,tp = root(p+h,mu)
        xm,tm = root(p-h,mu)
        x,t = (xp-xm)/(2*h),(tp-tm)/(2*h)
        ref = ((xp+D('1.3')*tp)-(xm+D('1.3')*tm))/(2*h)
        errors = list(map(max,errors,[abs(z-root(p,mu)[0]),abs(dx-x),abs(dt-t),abs(loss-ref)]))
    assert max(errors)<D('1e-9'), errors
    print('15 switches x dx dT loss',*(f'{x:.5E}' for x in errors))


if __name__ == '__main__':
    scalar()
    run()
