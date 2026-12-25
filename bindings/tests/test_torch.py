from dataclasses import replace

import numpy as np
import pytest
torch = pytest.importorskip("torch")
from chronopath.torch import solve, solve_with_status
import chronopath as cp
from test_binding import P, W, SPEC


def test_gradcheck():
    p = torch.tensor(P, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v: solve(SPEC,v), (p,), eps=1e-5,
                                    atol=1e-8, rtol=1e-6)
    w = torch.tensor(W)
    g, = torch.autograd.grad(solve(SPEC,p) @ w,p)
    rng = np.random.default_rng(2301)
    for h in (1e-3, 1e-4, 1e-5, 1e-6):
        errs = []
        for d in rng.normal(size=(4,len(P))):
            d /= np.linalg.norm(d)
            a,b = (SPEC.solve(P+t*d).require() @ W for t in (h,-h))
            errs.append(abs((a-b)/(2*h)-g.numpy()@d))
        print("torch",h,max(errs))
        assert max(errs) < 1e-5
    with pytest.raises(RuntimeError,match="first-order"):
        torch.autograd.grad(solve(SPEC,p).sum(),p,create_graph=True)


def test_mask_and_mutation():
    p = torch.tensor(np.tile(P,(3,1)).T.copy()).T
    p[1,4] = torch.nan
    p.requires_grad_()
    with pytest.raises(RuntimeError):
        solve(SPEC,p)
    y, valid = solve_with_status(SPEC,p)
    assert valid.tolist() == [True,False,True] and torch.isnan(y[1]).all()
    y[valid].sum().backward()
    assert torch.equal(p.grad[0],p.grad[2]) and not p.grad[1].any()
    with pytest.raises(RuntimeError,match="failed lane"):
        solve_with_status(SPEC,p)[0].sum().backward()
    z = torch.tensor(P,requires_grad=True)
    y = solve(SPEC,z)
    with torch.no_grad():
        z[0] += .1
    with pytest.raises(RuntimeError,match="modified"):
        y.sum().backward()
    with pytest.raises(TypeError):
        solve(SPEC,z.float())
    with pytest.raises(TypeError):
        solve(SPEC,torch.empty(14,device="meta"))
    with pytest.raises(RuntimeError,match="InsufficientAccuracy"):
        solve(replace(SPEC,tolerance=.2),z).sum().backward()


@pytest.mark.parametrize("device",["cpu","mps"])
def test_metal(device):
    if not cp.has_metal() or (device == "mps" and not torch.backends.mps.is_available()):
        pytest.skip("Metal or MPS unavailable")
    s=cp.Problem((0.,.5,1.),("stop","free","stop"),((0,False),(1,False)),.02,"metal")
    p=torch.tensor([1.,0.,-1.,1.]*2,device=device,requires_grad=True)
    y=solve(s,p)
    y[-1].backward()
    ref=replace(s,backend="cpu").vjp(p.detach().cpu().double().numpy(),np.eye(6)[-1]).require()
    err=np.max(abs(ref-p.grad.cpu().numpy()))
    print("torch", device, err)
    assert err<1e-5 and y.device == p.device
