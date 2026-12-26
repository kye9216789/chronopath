import gc
import json
import os
import subprocess
from dataclasses import replace

import numpy as np
import pytest
import chronopath as cp

SPEC = cp.Problem((0., .3, .85, 1.5), ("fixed", "free", "free", "fixed"),
                  ((0, False), (1, True), (2, False)), .05, tolerance=1e-12)
P = np.array([.25, .36, 1, 0, -1, 1, 1, .2, -1, 1.2, 1, 0, -1, 1])
W = np.array([.3, -.1, .9, -.6, -.5, 1.2, .3, 1.4])


def test_rust():
    data = ''.join(' '.join(map(str, v))+'\n' for v in np.eye(14))
    lines = subprocess.check_output([os.environ["CP_RUST"]], text=True, input=data)
    grad, *jac = map(json.loads, lines.splitlines())
    np.testing.assert_array_equal(SPEC.vjp(P, W).require(), grad)
    np.testing.assert_array_equal(SPEC.jvp(np.broadcast_to(P, (14,14)), np.eye(14)).require(), jac)
    scalar = cp.Problem((0, .5, 1), ("stop", "free", "stop"), ((0, True), (0, True)))
    for line in subprocess.check_output([os.environ["CP_RUST"], "scalar"], text=True).splitlines():
        mu, p, x, dx, dt, loss = json.loads(line)
        s = replace(scalar, mu=mu, tolerance=1e-11)
        a = np.array([0.,1,-1,1,0,1,-1,p])
        assert s.solve(a).require()[1] == x
        assert s.jvp(a, np.eye(8)[-1]).require()[-1] == dt


def test_layout_lifetime():
    a = np.empty(28)
    a[::-2] = P
    a.flags.writeable = False
    y = SPEC.solve(a[::-2], budget=1.)
    del a
    gc.collect()
    assert y.values.flags.owndata and y.budget == ("Met",)
    assert y.diagnostics[0]["scaled_residual"] < 1e-12
    np.testing.assert_array_equal(y.require(), SPEC.solve(P).require())
    for bad in [P.tolist(), P.astype('f'), P.astype('>f8'), P.astype(bool)]:
        with pytest.raises(TypeError):
            SPEC.solve(bad)
    for bad in [P[:-1], P[None,None,:], np.empty((0,14))]:
        with pytest.raises(ValueError):
            SPEC.solve(bad)
    with pytest.raises(ValueError):
        SPEC.jvp(P, P[None,:])
    with pytest.raises(ValueError):
        replace(SPEC, rows=((2,False),(1,False)))
    with pytest.raises(ValueError):
        replace(SPEC, mu=True)


def test_isolation():
    p = np.tile(P,(3,1))
    p[1,3] = np.nan
    r = SPEC.solve(p)
    assert r.status[0] == r.status[2] == "Converged"
    assert np.isnan(r.values[1]).all()
    with pytest.raises(RuntimeError):
        r.require()
    for fn, v in [(SPEC.jvp,P),(SPEC.vjp,W)]:
        y = fn(p, np.tile(v,(3,1)))
        assert y.status[0] == y.status[2] == "Ok"
        assert np.isnan(y.values[1]).all()
    s = replace(SPEC, iterations=0)
    r = s.solve(P,budget=1e6)
    assert r.status == ("IterationLimit",) and r.budget == ("Met",)
    assert 'NotConverged' in s.vjp(P,W).status[0]
    loose = replace(SPEC,tolerance=.2)
    assert loose.solve(P).status == ('Converged',)
    assert loose.jvp(P,P).status == ('InsufficientAccuracy',)


def test_metal():
    s = cp.Problem((0.,.5,1.),("stop","free","stop"),((0,False),(1,False)),.02,"metal")
    p = np.array([1.,0,-1,1]*2,dtype='f')
    if not cp.has_metal():
        with pytest.raises(RuntimeError):
            s.solve(p)
        return
    c = replace(s,backend="cpu")
    for name, arg in [('solve',None),('jvp',p),('vjp',np.ones(6,dtype='f'))]:
        params = np.tile(p,(3,1))
        params[1,2] = np.nan
        y = getattr(s,name)(params,*([] if arg is None else [np.tile(arg,(3,1))]))
        ref = getattr(c,name)(p.astype('d'),*([] if arg is None else [arg.astype('d')])).require()
        assert y.values.dtype == np.float32 and np.isnan(y.values[1]).all()
        np.testing.assert_allclose(y.values[0],ref,atol=1e-5)
        np.testing.assert_array_equal(y.values[0],y.values[2])
    n=16
    hard=cp.Problem(tuple(np.linspace(0,1,n+1)),('stop',)+('free',)*(n-1)+('stop',),
                    tuple((i,False) for i in range(n)),1e-6,'metal')
    a=np.tile(p,n//2)
    result = hard.solve(a, budget=.04)
    assert result.status == ("PrecisionLimit",)
    assert result.budget == ("Met",)
    assert result.diagnostics[0]["mu_used"] == hard.mu
    assert result.diagnostics[0]["device_residual"] > 4e-5
    assert result.diagnostics[0]["iterations"] < 50
    assert 0 < result.values[-1] - 2 < result.diagnostics[0]["total"]
    with pytest.raises(RuntimeError, match="PrecisionLimit"):
        result.require()
    for product in (hard.jvp(a, a), hard.vjp(a, np.ones(hard.outputs, 'f'))):
        assert product.status == ("PrecisionLimit",)
        assert np.isnan(product.values).all()


@pytest.mark.skipif(not cp.has_metal(), reason="Metal wheel required")
def test_invalid_status_matches_cpu():
    spec = cp.Problem((0., .5, 1.), ("stop", "free", "stop"),
                      ((0, False), (1, False)), .02)
    p = np.tile([1., 0., -1., 1.] * 2, (3, 1))
    p[1, 2] = np.nan
    for method, arg in [('solve', None), ('jvp', p), ('vjp', np.ones((3, 6)))]:
        def invoke(s):
            return getattr(s, method)(p.astype(s.dtype),
                                      *([] if arg is None else [arg.astype(s.dtype)]))
        cpu = invoke(spec)
        metal = invoke(replace(spec, backend='metal'))
        assert cpu.status[1] == 'InvalidInput'
        assert metal.status == cpu.status
        assert np.isnan(metal.values[1]).all()
        np.testing.assert_array_equal(metal.values[0], metal.values[2])
