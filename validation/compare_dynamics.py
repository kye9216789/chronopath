"""Independent Decimal Euler-Lagrange replay of the Rust 2R fixtures."""
from decimal import Decimal as D, getcontext
from functools import lru_cache
from subprocess import check_output

getcontext().prec = 72
H = D('1e-17')


@lru_cache(maxsize=4096)
def trig(x):
    # The fixture keeps |x| below 2. The next omitted term is below 1e-75.
    assert abs(x) < 2
    sin, cos = x, D(1)
    a, b = x, D(1)
    for i in range(2, 82, 2):
        a *= -x*x / (i*(i+1))
        b *= -x*x / (i*(i-1))
        sin += a
        cos += b
    return sin, cos


def lagrange(q, v, mass):
    # Translational energies from Cartesian COM velocities, plus spin.
    s, c = trig(q[0])
    t, d = trig(sum(q))
    w, z = v[0], sum(v)
    vx = -D('.8')*s*w-D('.3')*t*z
    vy = D('.8')*c*w+D('.3')*d*z
    k = (2*((D('.4')*s*w)**2+(D('.4')*c*w)**2)
         + mass*(vx*vx+vy*vy)+D('.11')*w*w+D('.036')*z*z)/2
    potential = D('9.81')*(2*D('.4')*s+mass*(D('.8')*s+D('.3')*t))
    return k-potential


def torque(q, v, a, mass=D('1.2')):
    def delta(fn):
        return (fn(H)-fn(-H))/(2*H)

    def component(i):
        def shift(x, h):
            return [x[j]+(h if j == i else 0) for j in range(2)]

        def momentum(t):
            pos = [x+t*y+t*t*z/2 for x,y,z in zip(q,v,a)]
            vel = [y+t*z for y,z in zip(v,a)]
            return delta(lambda h: lagrange(pos,shift(vel,h),mass))
        return delta(momentum)-delta(lambda h: lagrange(shift(q,h),v,mass))
    return [component(0),component(1)]


def run():
    lines = check_output(['target/debug/examples/replay'],text=True).splitlines()
    assert len(lines) == 1320
    groups = {}
    for line in lines:
        fields = line.split()
        n, i, j = map(int, [fields[0], *fields[2:4]])
        start = D(fields[1])
        s,x,u,p0,p1,r0,r1 = map(lambda z: D(float(z)),fields[4:])
        assert s == (D(i)+D(j)/32)/n and x >= 0
        q = [D('.2')+D('.7')*s-D('.2')*s*s, -D('.6')+D('.3')*s+D('.35')*s*s]
        tangent = [D('.7')-D('.4')*s,D('.3')+D('.7')*s]
        v = [t*x.sqrt() for t in tangent]
        a = [t*u+k*x for t,k in zip(tangent,[D('-.4'),D('.7')])]
        ref = torque(q,v,a)
        model = torque(q,v,a,D('1.212'))
        tracking = torque([q[0]+D('.001'),q[1]],v,a)
        group = groups.setdefault((n,start,i),[])
        assert len(group) == j
        group.append((ref,[p0,p1],[r0,r1],model,tracking))
    print('N joint projection replay interpolation mass angle peak node_peak excess (N m)')
    for n in [4,16]:
        for axis in [0,1]:
            maxima = [D(0)]*8
            for start in [D(0), D(".25")]:
                for stage in range(n):
                    rows = groups[n,start,stage]
                    assert len(rows)==33
                    lo,hi = rows[0][0][axis],rows[-1][0][axis]
                    for j,row in enumerate(rows):
                        ref,p,r,m,t = [v[axis] for v in row]
                        interp = lo+(hi-lo)*j/32
                        metrics = [abs(p-ref),abs(r-ref),abs(interp-ref),abs(m-ref),
                                   abs(t-ref),abs(ref),max(abs(lo),abs(hi)),
                                   max(D(0),abs(ref)-[22,4][axis])]
                        maxima = list(map(max,maxima,metrics))
            assert max(maxima[:2]) < D('1e-12')
            assert min(maxima[2:5]) > 0 and maxima[6] <= [22,4][axis]
            if (n,axis) == (4,1):
                assert D('.0023') < maxima[7] < D('.0025')
            else:
                assert maxima[7] == 0
            print(n,axis+1,*(format(x,'.6E') if x else '0' for x in maxima))


if __name__ == '__main__':
    run()
