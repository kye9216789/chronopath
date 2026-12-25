"""Independent Decimal checks at the exported float64 node, for tests only."""
from decimal import Decimal, localcontext


def exported_bound(z, p, mu, copies=1):
    """Time gap, residual allowance and normalized stationarity at the same z."""
    with localcontext() as ctx:
        ctx.prec = 90
        z, p, mu = map(Decimal, (z, p, mu))
        upper = min(p, Decimal(1))
        terms = [-1/(z*z.sqrt()), -mu/z, copies*mu/(p-z), 2*mu/(1-z), -2*mu/(1+z)]
        residual = abs(sum(terms))
        gap = 2/z.sqrt()-2/upper.sqrt()
        bound = (5+copies)*mu+upper*residual
        return gap, bound, residual/sum(map(abs, terms))
