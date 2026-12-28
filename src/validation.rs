//! Exact checks for polynomial path derivatives and projected dynamics.

use crate::{Error, grid::q, physical::Bounds};
use num_rational::BigRational as Q;
use num_traits::{ToPrimitive, Zero};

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
// Recover cubic Bernstein coefficients from values at 0,1/3,2/3,1.
// The convex hull contains every intermediate value.
fn hull(f: &impl Fn(&Q) -> Q, a: &Q, b: &Q) -> [Q; 4] {
    let l = f(a);
    let r = f(b);
    let p = q(27.) * f(&((a * q(2.) + b) / q(3.))) - q(8.) * &l - &r;
    let t = q(27.) * f(&((b * q(2.) + a) / q(3.))) - &l - q(8.) * &r;
    [l, (q(2.) * &p - &t) / q(18.), (q(2.) * t - p) / q(18.), r]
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
    pub(crate) fn on(&self, nodes: &[f64]) -> PiecewisePath {
        PiecewisePath {
            knots: vec![nodes[0], nodes[nodes.len() - 1]],
            segments: vec![Segment {
                axes: self
                    .axes
                    .iter()
                    .map(|a| SegmentAxis {
                        basis: Basis::Global(a.tangent),
                        velocity: Some(a.velocity),
                        acceleration: Some(a.acceleration),
                        remainder: [ZERO; 2],
                    })
                    .collect(),
                efforts: self
                    .efforts
                    .iter()
                    .map(|e| SegmentEffort {
                        model: e.clone(),
                        remainder: [ZERO; 3],
                    })
                    .collect(),
                global_effort: true,
            }],
        }
    }
    pub fn check(&self, nodes: &[f64], x: &[f64], method: Method) -> Result<Vec<Check>, Error> {
        self.validate()?;
        if nodes.len() < 2 {
            return Err(Error::InvalidInput);
        }
        Ok(self
            .on(nodes)
            .inspect(nodes, x, None, method, false)?
            .into_iter()
            .map(|r| r.check)
            .collect())
    }
}
pub const ZERO: Bounds = Bounds {
    lower: 0.,
    upper: 0.,
};
#[derive(Clone, Debug)]
pub enum Basis {
    Local([f64; 4]),
    Global([f64; 4]),
    Position([f64; 4]),
}
#[derive(Clone, Debug)]
pub struct SegmentAxis {
    pub basis: Basis,
    pub velocity: Option<Bounds>,
    pub acceleration: Option<Bounds>,
    pub remainder: [Bounds; 2],
}
#[derive(Clone, Debug)]
pub struct SegmentEffort {
    pub model: Effort,
    pub remainder: [Bounds; 3],
}
#[derive(Clone, Debug)]
pub struct Segment {
    pub axes: Vec<SegmentAxis>,
    pub efforts: Vec<SegmentEffort>,
    pub global_effort: bool,
}
#[derive(Clone, Debug)]
pub struct PiecewisePath {
    pub knots: Vec<f64>,
    pub segments: Vec<Segment>,
}
#[derive(Debug)]
pub struct Observation {
    pub check: Check,
    pub witness: Option<Q>,
}
pub(crate) struct Span<'a> {
    pub segment: &'a Segment,
    origin: Q,
    width: Q,
}
impl Span<'_> {
    pub(crate) fn jets(&self, axis: &SegmentAxis, s: &Q) -> [Q; 2] {
        let (p, z, scale) = match &axis.basis {
            Basis::Local(p) => (p, (s - &self.origin) / &self.width, self.width.clone()),
            Basis::Global(p) => (p, s.clone(), q(1.)),
            Basis::Position(p) => (p, s - &self.origin, q(1.)),
        };
        let [a, b, c, d] = std::array::from_fn(|i| {
            q(p[i])
                * q(if matches!(axis.basis, Basis::Position(_)) {
                    (i + 1) as f64
                } else {
                    1.
                })
        });
        [
            a + &z * (&b + &z * (&c + &z * &d)),
            (b + &z * (q(2.) * c + &z * q(3.) * d)) / scale,
        ]
    }
    pub(crate) fn effort(&self, e: &Effort, s: &Q) -> [Q; 3] {
        let z = if self.segment.global_effort {
            s.clone()
        } else {
            (s - &self.origin) / &self.width
        };
        [&e.inertia, &e.quadratic, &e.bias].map(|p| eval(p, &z))
    }
}
fn interval<const N: usize>(value: Q, terms: [(&Q, Bounds); N]) -> [Q; 2] {
    let mut lo = value.clone();
    let mut hi = value;
    for (k, r) in terms {
        let a = k * q(r.lower);
        let b = k * q(r.upper);
        if a < b {
            lo += a;
            hi += b
        } else {
            lo += b;
            hi += a
        }
    }
    [lo, hi]
}
mod contact;
struct Curve<F, X> {
    complete: bool,
    f: F,
    x: X,
    bounds: Bounds,
    exact: bool,
}
impl<F: Fn(&Q) -> [Q; 2], X: Fn(&Q) -> Q> Curve<F, X> {
    fn outside(&self, t: &Q) -> bool {
        let [lo, hi] = (self.f)(t);
        let x = (self.x)(t);
        less(&hi, &x, &q(self.bounds.lower)) || less(&-lo, &x, &-q(self.bounds.upper))
    }
    fn observe(&self, method: Method, open_end: bool, left: &Q, width: &Q) -> (Verdict, Option<Q>) {
        let verdict = self.visit(0., 1., method);
        let Verdict::Violated(t) = verdict else {
            return (verdict, None);
        };
        let mut point = q(t);
        if open_end && t == 1. {
            point = q(0.5);
            while !self.outside(&point) {
                point = (point + q(1.)) / q(2.);
            }
        }
        let z = left + &point * width;
        let rounded = q(z.to_f64().unwrap());
        if rounded != z
            && rounded > *left
            && rounded < left + width
            && self.outside(&((&rounded - left) / width))
        {
            return (verdict, Some(rounded));
        }
        (verdict, Some(z))
    }
    fn visit(&self, a: f64, b: f64, method: Method) -> Verdict {
        let l = q(a);
        let r = q(b);
        for (t, s) in [(a, &l), (b, &r)] {
            if self.outside(s) {
                return Verdict::Violated(t);
            }
        }
        let Method::Enclose(depth) = method else {
            return Verdict::Sampled;
        };
        let xs = [(self.x)(&l), (self.x)(&r)];
        let lower = hull(&|t| (self.f)(t)[0].clone(), &l, &r);
        let upper = if self.exact {
            lower.clone()
        } else {
            hull(&|t| (self.f)(t)[1].clone(), &l, &r)
        };
        let lo = lower
            .iter()
            .all(|v| xs.iter().all(|x| !less(v, x, &q(self.bounds.lower))));
        let hi = upper
            .iter()
            .all(|v| xs.iter().all(|x| !less(&-v, x, &-q(self.bounds.upper))));
        if lo && hi {
            return Verdict::Proven;
        }
        let m = a.midpoint(b);
        if self.outside(&q(m)) {
            return Verdict::Violated(m);
        }
        if !self.exact
            && [a, m, b].iter().any(|&t| {
                let t = q(t);
                let [l, h] = (self.f)(&t);
                let x = (self.x)(&t);
                less(&l, &x, &q(self.bounds.lower)) || less(&-h, &x, &-q(self.bounds.upper))
            })
        {
            return Verdict::Unresolved;
        }
        if depth == 0 {
            if !self.complete || !self.exact {
                return Verdict::Unresolved;
            }
            if (lo || contact::below(&lower.map(|v| -v), &xs, -q(self.bounds.lower)))
                && (hi || contact::below(&upper, &xs, q(self.bounds.upper)))
            {
                return Verdict::Proven;
            }
            if m == a || m == b {
                return Verdict::Unresolved;
            }
        }
        let child = Method::Enclose(depth.saturating_sub(1));
        let left = self.visit(a, m, child);
        if matches!(left, Verdict::Violated(_)) {
            return left;
        }
        match self.visit(m, b, child) {
            Verdict::Proven => left,
            right => right,
        }
    }
}
impl PiecewisePath {
    pub(crate) fn validate(&self, nodes: &[f64]) -> Result<(), Error> {
        if nodes.len() < 2
            || nodes.iter().any(|v| !v.is_finite())
            || nodes
                .windows(2)
                .any(|s| s[0] >= s[1] || !(2. * (s[1] - s[0])).is_finite())
            || self.segments.is_empty()
            || self.knots.len() != self.segments.len() + 1
            || self.knots.iter().any(|v| !v.is_finite())
            || self.knots.windows(2).any(|s| s[0] >= s[1])
            || nodes[0] < self.knots[0]
            || nodes.last() > self.knots.last()
        {
            return Err(Error::InvalidInput);
        }
        for seg in &self.segments {
            if seg.axes.is_empty() && seg.efforts.is_empty() {
                return Err(Error::InvalidInput);
            }
            for a in &seg.axes {
                let (Basis::Local(p) | Basis::Position(p) | Basis::Global(p)) = &a.basis;
                if p.iter().any(|v| !v.is_finite())
                    || a.velocity.is_none() && a.acceleration.is_none()
                {
                    return Err(Error::InvalidInput);
                }
                for b in a
                    .velocity
                    .into_iter()
                    .chain(a.acceleration)
                    .chain(a.remainder)
                {
                    Bounds::new(b.lower, b.upper)?;
                }
            }
            for e in &seg.efforts {
                let m = &e.model;
                if m.inertia
                    .iter()
                    .chain(&m.quadratic)
                    .chain(&m.bias)
                    .any(|v| !v.is_finite())
                {
                    return Err(Error::InvalidInput);
                }
                for b in e.remainder.into_iter().chain([m.limits]) {
                    Bounds::new(b.lower, b.upper)?;
                }
            }
        }
        Ok(())
    }
    pub(crate) fn span(&self, k: usize) -> Span<'_> {
        Span {
            segment: &self.segments[k],
            origin: q(self.knots[k]),
            width: q(self.knots[k + 1]) - q(self.knots[k]),
        }
    }
    pub fn check(&self, nodes: &[f64], x: &[f64], method: Method) -> Result<Vec<Check>, Error> {
        Ok(self
            .inspect(nodes, x, None, method, true)?
            .into_iter()
            .map(|v| v.check)
            .collect())
    }
    pub fn observe(
        &self,
        nodes: &[f64],
        x: &[f64],
        u: Option<&[f64]>,
        method: Method,
    ) -> Result<Vec<Observation>, Error> {
        self.inspect(nodes, x, u, method, true)
    }
    pub(crate) fn inspect(
        &self,
        nodes: &[f64],
        x: &[f64],
        u: Option<&[f64]>,
        method: Method,
        piecewise: bool,
    ) -> Result<Vec<Observation>, Error> {
        self.validate(nodes)?;
        if x.len() != nodes.len()
            || x.iter().any(|v| !v.is_finite() || *v < 0.)
            || matches!(method, Method::Enclose(13..))
            || u.is_some_and(|a| a.len() != nodes.len() - 1 || a.iter().any(|v| !v.is_finite()))
        {
            return Err(Error::InvalidInput);
        }
        let mut out = vec![];
        for (i, w) in nodes.windows(2).enumerate() {
            if x[i] == 0. && x[i + 1] == 0. {
                return Err(Error::Infeasible);
            }
            let h = q(w[1]) - q(w[0]);
            let dx = q(x[i + 1]) - q(x[i]);
            let acc = match u {
                Some(a) => q(a[i]),
                None if piecewise => &dx / q(2. * (w[1] - w[0])),
                None => &dx / (q(2.) * &h),
            };
            let start = self.knots.partition_point(|s| *s <= w[0]) - 1;
            for k in start..self.segments.len() {
                if self.knots[k] > w[1] || (self.knots[k] == w[1] && i + 2 < nodes.len()) {
                    break;
                }
                let span = self.span(k);
                let left = q(w[0].max(self.knots[k]));
                let width = q(w[1].min(self.knots[k + 1])) - &left;
                let s = |t: &Q| &left + t * &width;
                let state = |t: &Q| q(x[i]) + (s(t) - q(w[0])) * &dx / &h;
                let one = |_: &Q| q(1.);
                let open_end = w[1] > self.knots[k + 1]
                    || (w[1] == self.knots[k + 1] && k + 1 < self.segments.len())
                    || i + 2 < nodes.len();
                let mut push = |quantity, (mut verdict, witness): (Verdict, Option<Q>)| {
                    if let Some(z) = &witness {
                        verdict = Verdict::Violated(((z - q(w[0])) / &h).to_f64().unwrap());
                    } else if piecewise && verdict == Verdict::Unresolved {
                        verdict = Verdict::Sampled
                    }
                    out.push(Observation {
                        check: Check {
                            stage: i,
                            quantity,
                            verdict,
                        },
                        witness,
                    })
                };
                for (j, a) in span.segment.axes.iter().enumerate() {
                    let [rt, rc] = a.remainder;
                    if let Some(bounds) = a.velocity {
                        let f = |t: &Q| interval(span.jets(a, &s(t))[0].clone(), [(&q(1.), rt)]);
                        push(
                            Quantity::Velocity(j),
                            Curve {
                                complete: piecewise,
                                f,
                                x: state,
                                bounds,
                                exact: rt == ZERO,
                            }
                            .observe(method, open_end, &left, &width),
                        );
                    }
                    if let Some(bounds) = a.acceleration {
                        let f = |t: &Q| {
                            let [v, c] = span.jets(a, &s(t));
                            let x = state(t);
                            interval(v * &acc + c * &x, [(&acc, rt), (&x, rc)])
                        };
                        push(
                            Quantity::Acceleration(j),
                            Curve {
                                complete: piecewise,
                                f,
                                x: one,
                                bounds,
                                exact: a.remainder == [ZERO; 2],
                            }
                            .observe(method, open_end, &left, &width),
                        );
                    }
                }
                for (j, e) in span.segment.efforts.iter().enumerate() {
                    let f = |t: &Q| {
                        let [a, b, c] = span.effort(&e.model, &s(t));
                        let x = state(t);
                        let [ra, rb, rc] = e.remainder;
                        interval(a * &acc + b * &x + c, [(&acc, ra), (&x, rb), (&q(1.), rc)])
                    };
                    push(
                        Quantity::Torque(j),
                        Curve {
                            complete: piecewise,
                            f,
                            x: one,
                            bounds: e.model.limits,
                            exact: e.remainder == [ZERO; 3],
                        }
                        .observe(method, open_end, &left, &width),
                    );
                }
            }
        }
        Ok(out)
    }
}
