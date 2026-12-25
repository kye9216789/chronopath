//! Exact checks for polynomial path derivatives and projected dynamics.
//! Coefficients use ascending powers of the global path coordinate in m.
use crate::{Error, grid::q, physical::Bounds};
use num_rational::BigRational as Q;
use num_traits::Zero;

#[derive(Clone, Debug)]
pub struct Axis {
    /// dq/ds, degree at most three. Curvature is its derivative.
    pub tangent: [f64; 4],
    pub velocity: Bounds,
    pub acceleration: Bounds,
}
#[derive(Clone, Debug)]
pub struct Effort {
    /// torque = inertia(s) u + quadratic(s) x + bias(s)
    pub inertia: [f64; 3],
    pub quadratic: [f64; 3],
    pub bias: [f64; 3],
    pub limits: Bounds,
}
#[derive(Clone, Debug)]
pub struct Path {
    pub axes: Vec<Axis>,
    pub efforts: Vec<Effort>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    Velocity(usize),
    Acceleration(usize),
    Torque(usize),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    Sampled,
    Proven,
    /// Exact violation at this normalized stage coordinate.
    Violated(f64),
    Unresolved,
}
#[derive(Clone, Copy, Debug)]
pub struct Check {
    pub stage: usize,
    pub quantity: Quantity,
    pub verdict: Verdict,
}
#[derive(Clone, Copy, Debug)]
pub enum Method {
    /// Endpoints only, including both one-sided limits at knots.
    Nodes,
    /// At most 12 bisections along each branch.
    Enclose(u8),
}

pub(crate) fn eval(p: &[f64], s: &Q) -> Q {
    p.iter().rev().fold(Q::zero(), |v, &c| v * s + q(c))
}
impl Axis {
    pub(crate) fn curvature(&self, s: &Q) -> Q {
        let [_, a, b, c] = self.tangent;
        q(a) + s * (q(2.) * q(b) + s * q(3.) * q(c))
    }
}

// Compare y*sqrt(x) with a signed limit, preserving negative tangents.
fn less(y: &Q, x: &Q, b: &Q) -> bool {
    let z = Q::zero();
    if x.is_zero() || y.is_zero() {
        return &z < b;
    }
    if y < &z {
        b >= &z || y * y * x > b * b
    } else {
        b > &z && y * y * x < b * b
    }
}
fn inside(y: &Q, x: &Q, b: Bounds) -> bool {
    !less(y, x, &q(b.lower)) && !less(&-y, x, &-q(b.upper))
}

// Recover cubic Bernstein coefficients from values at 0,1/3,2/3,1.
// The convex hull contains every intermediate value.
fn hull(f: &impl Fn(&Q) -> Q, a: &Q, b: &Q) -> [Q; 4] {
    let l = f(a);
    let r = f(b);
    let p = q(27.) * f(&((a * q(2.) + b) / q(3.))) - q(8.) * &l - &r;
    let t = q(27.) * f(&((b * q(2.) + a) / q(3.))) - &l - q(8.) * &r;
    [l, (q(2.) * &p - &t) / q(18.), (q(2.) * t - p) / q(18.), r]
}
struct Curve<F, X> {
    f: F,
    x: X,
    bounds: Bounds,
}
impl<F: Fn(&Q) -> Q, X: Fn(&Q) -> Q> Curve<F, X> {
    fn visit(&self, a: f64, b: f64, method: Method) -> Verdict {
        let l = q(a);
        let r = q(b);
        let xs = [(self.x)(&l), (self.x)(&r)];
        for (t, s, x) in [(a, &l, &xs[0]), (b, &r, &xs[1])] {
            if !inside(&(self.f)(s), x, self.bounds) {
                return Verdict::Violated(t);
            }
        }
        let Method::Enclose(depth) = method else {
            return Verdict::Sampled;
        };
        if hull(&self.f, &l, &r)
            .iter()
            .all(|v| xs.iter().all(|x| inside(v, x, self.bounds)))
        {
            return Verdict::Proven;
        }
        let m = (a + b) * 0.5;
        if !inside(&(self.f)(&q(m)), &(self.x)(&q(m)), self.bounds) {
            return Verdict::Violated(m);
        }
        if depth == 0 {
            return Verdict::Unresolved;
        }
        let child = Method::Enclose(depth - 1);
        let left = self.visit(a, m, child);
        if matches!(left, Verdict::Violated(_)) {
            return left;
        }
        let right = self.visit(m, b, child);
        if left == Verdict::Unresolved && right == Verdict::Proven {
            left
        } else {
            right
        }
    }
}
impl Path {
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if self.axes.is_empty() {
            return Err(Error::InvalidInput);
        }
        for a in &self.axes {
            if a.tangent.iter().any(|v| !v.is_finite()) {
                return Err(Error::InvalidInput);
            }
            for b in [a.velocity, a.acceleration] {
                Bounds::new(b.lower, b.upper)?;
            }
        }
        for e in &self.efforts {
            if e.inertia
                .iter()
                .chain(&e.quadratic)
                .chain(&e.bias)
                .any(|v| !v.is_finite())
            {
                return Err(Error::InvalidInput);
            }
            Bounds::new(e.limits.lower, e.limits.upper)?;
        }
        Ok(())
    }
    /// x is linear in s on each stage. Both endpoints are included.
    pub fn check(&self, nodes: &[f64], x: &[f64], method: Method) -> Result<Vec<Check>, Error> {
        self.validate()?;
        if nodes.len() < 2
            || nodes.len() != x.len()
            || nodes.iter().any(|s| !s.is_finite())
            || x.iter().any(|v| !v.is_finite() || *v < 0.)
            || matches!(method, Method::Enclose(13..))
        {
            return Err(Error::InvalidInput);
        }
        let mut out = Vec::new();
        for (i, w) in nodes.windows(2).enumerate() {
            if w[1] <= w[0] {
                return Err(Error::InvalidInput);
            }
            if x[i] == 0. && x[i + 1] == 0. {
                return Err(Error::Infeasible);
            }
            let h = q(w[1]) - q(w[0]);
            let dx = q(x[i + 1]) - q(x[i]);
            let u = &dx / (q(2.) * &h);
            let state = |t: &Q| q(x[i]) + t * &dx;
            let s = |t: &Q| q(w[0]) + t * &h;
            let one = |_: &Q| q(1.);
            let mut push = |quantity, verdict| {
                out.push(Check {
                    stage: i,
                    quantity,
                    verdict,
                })
            };
            for (j, a) in self.axes.iter().enumerate() {
                let tangent = |t: &Q| eval(&a.tangent, &s(t));
                let acc = |t: &Q| tangent(t) * &u + a.curvature(&s(t)) * state(t);
                push(
                    Quantity::Velocity(j),
                    Curve {
                        f: tangent,
                        x: state,
                        bounds: a.velocity,
                    }
                    .visit(0., 1., method),
                );
                push(
                    Quantity::Acceleration(j),
                    Curve {
                        f: acc,
                        x: one,
                        bounds: a.acceleration,
                    }
                    .visit(0., 1., method),
                );
            }
            for (j, e) in self.efforts.iter().enumerate() {
                let torque = |t: &Q| {
                    let z = s(t);
                    eval(&e.inertia, &z) * &u
                        + eval(&e.quadratic, &z) * state(t)
                        + eval(&e.bias, &z)
                };
                push(
                    Quantity::Torque(j),
                    Curve {
                        f: torque,
                        x: one,
                        bounds: e.limits,
                    }
                    .visit(0., 1., method),
                );
            }
        }
        Ok(out)
    }
}
