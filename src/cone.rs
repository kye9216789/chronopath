pub use crate::barrier::socp::PreparedCone;
pub use crate::reachability::{Interval, Status as ConeStatus};
use crate::{
    Error,
    grid::{Endpoint, ReachGrid, q},
    interior::PhaseFailure,
    physical::{Bounds, Row},
};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

#[derive(Clone, Debug)]
pub struct ConeRow {
    pub a: f64,
    pub b: f64,
    pub rhs: f64,
    pub p: Vec<[f64; 3]>,
}

impl ConeRow {
    pub(crate) fn normalize(&mut self) -> f64 {
        let peak = [self.a, self.b, self.rhs]
            .iter()
            .chain(self.p.iter().flatten())
            .fold(0f64, |a, b| a.max(b.abs()));
        if peak == 0. {
            return 1.;
        }
        let exponent = ((peak.to_bits() >> 52) as i32 - 1023).clamp(-1022, 1022);
        let scale = f64::from_bits(((1023 - exponent) as u64) << 52);
        if [self.a, self.b, self.rhs]
            .iter()
            .chain(self.p.iter().flatten())
            .any(|&a| a != 0. && !(a * scale).is_normal())
        {
            return 1.;
        }
        self.a *= scale;
        self.b *= scale;
        self.rhs *= scale;
        for a in self.p.iter_mut().flatten() {
            *a *= scale
        }
        scale
    }
}

#[derive(Clone, Debug)]
pub struct ConeGrid {
    pub(crate) spans: Vec<f64>,
    pub(crate) stages: Vec<Vec<(Endpoint, ConeRow)>>,
    pub(crate) linear: Vec<Vec<(Endpoint, Row)>>,
}

#[derive(Debug)]
pub struct ConeReachability {
    pub feasible: Vec<Option<Interval>>,
    pub controllable: Vec<Option<Interval>>,
    pub reachable: Vec<Option<Interval>>,
    pub x: Vec<f64>,
    pub u: Vec<f64>,
    pub seconds: Option<f64>,
    pub status: ConeStatus,
    pub escalated: bool,
}

const POS: Interval = Interval {
    lo: 0.,
    hi: f64::INFINITY,
};
const ALL: Interval = Interval {
    lo: f64::NEG_INFINITY,
    hi: f64::INFINITY,
};
fn intersect(a: Interval, b: Interval) -> Option<Interval> {
    let lo = a.lo.max(b.lo);
    let hi = a.hi.min(b.hi);
    (lo <= hi).then_some(Interval { lo, hi })
}
fn middle(r: Interval) -> f64 {
    if r.hi.is_infinite() {
        r.lo + r.lo.abs().max(1.)
    } else {
        r.lo.midpoint(r.hi)
    }
}

fn inward(mut edge: f64, limit: f64, valid: impl Fn(f64) -> bool) -> Option<f64> {
    for _ in 0..16 {
        if valid(edge) {
            return Some(edge);
        }
        if edge == limit {
            return None;
        }
        edge = if edge > limit {
            edge.next_down()
        } else {
            edge.next_up()
        };
    }
    let interior = if limit.is_infinite() {
        edge + edge.abs().max(1.)
    } else {
        edge.midpoint(limit)
    };
    let mut witness = if valid(interior) {
        interior.abs()
    } else if limit.is_finite() && valid(limit) {
        limit.abs()
    } else {
        return None;
    };
    edge = edge.abs();
    while witness.to_bits().abs_diff(edge.to_bits()) > 1 {
        let mid = f64::from_bits(witness.to_bits().midpoint(edge.to_bits()));
        if valid(mid) {
            witness = mid;
        } else {
            edge = mid;
        }
    }
    Some(witness)
}

impl ConeGrid {
    pub fn new(nodes: &[f64]) -> Result<Self, Error> {
        let g = ReachGrid::new(nodes)?;
        Ok(Self {
            spans: g.spans,
            stages: vec![vec![]; nodes.len()],
            linear: vec![vec![]; nodes.len()],
        })
    }
    pub fn nodes(&self) -> usize {
        self.stages.len()
    }
    pub fn add(&mut self, i: usize, at: Endpoint, r: ConeRow) -> Result<(), Error> {
        if i >= self.nodes()
            || r.p.is_empty()
            || ![r.a, r.b, r.rhs]
                .iter()
                .chain(r.p.iter().flatten())
                .all(|v| v.is_finite())
            || (i == self.spans.len() && (r.a != 0. || r.p.iter().any(|v| v[0] != 0.)))
        {
            return Err(Error::InvalidInput);
        }
        self.stages[i].push((at, r));
        Ok(())
    }
    pub fn add_linear(&mut self, i: usize, at: Endpoint, r: Row) -> Result<(), Error> {
        Bounds::new(r.bounds.lower, r.bounds.upper)?;
        if i >= self.nodes()
            || !r.a.is_finite()
            || !r.b.is_finite()
            || (i == self.spans.len() && r.a != 0.)
        {
            return Err(Error::InvalidInput);
        }
        self.linear[i].push((at, r));
        Ok(())
    }
    pub(crate) fn faces(&self, i: usize) -> impl Iterator<Item = (Endpoint, ConeRow)> + '_ {
        self.linear[i]
            .iter()
            .flat_map(|&(at, r)| {
                [
                    (
                        at,
                        ConeRow {
                            a: -r.a,
                            b: -r.b,
                            rhs: -r.bounds.lower,
                            p: vec![],
                        },
                    ),
                    (
                        at,
                        ConeRow {
                            a: r.a,
                            b: r.b,
                            rhs: r.bounds.upper,
                            p: vec![],
                        },
                    ),
                ]
            })
            .chain(self.stages[i].iter().cloned())
    }
    pub(crate) fn certify(&self, i: usize, x: f64, y: f64, strict: bool) -> bool {
        let span = self.spans.get(i).copied().unwrap_or(1.);
        let u = (y - x) / span;
        if !x.is_finite() || !y.is_finite() || !u.is_finite() || x < 0. || y < 0. {
            return false;
        }
        self.faces(i).all(|(at, r)| {
            let v = q(if i == self.spans.len() || matches!(at, Endpoint::Left) {
                x
            } else {
                y
            });
            [q(u), (q(y) - q(x)) / q(span)].into_iter().all(|u| {
                let t = q(r.rhs) - q(r.a) * &u - q(r.b) * &v;
                let w = &t * &t
                    - r.p
                        .iter()
                        .map(|p| {
                            let z = q(p[0]) * &u + q(p[1]) * &v + q(p[2]);
                            &z * &z
                        })
                        .sum::<num_rational::BigRational>();
                if strict {
                    t > q(0.) && w > q(0.)
                } else {
                    t >= q(0.) && w >= q(0.)
                }
            })
        })
    }
}

#[derive(Clone)]
struct Face {
    t: [BigInt; 3],
    gram: [[BigInt; 3]; 3],
}

fn ratio(n: BigInt, d: &BigInt) -> f64 {
    BigRational::new_raw(n, d.clone()).to_f64().unwrap()
}

fn restrict_linear(h: &BigInt, t: &BigInt, r: &mut Interval) {
    if h.is_positive() {
        r.lo = r.lo.max(ratio(-t, h));
    } else if h.is_negative() {
        r.hi = r.hi.min(ratio(-t, h));
    } else if t.is_negative() {
        r.lo = f64::INFINITY;
        r.hi = f64::NEG_INFINITY;
    }
}

fn restrict_quadratic(a: &BigInt, b: BigInt, c: BigInt, h: &BigInt, t: BigInt, r: &mut Interval) {
    if a.is_zero() {
        restrict_linear(h, &t, r);
        restrict_linear(&(b << 1), &c, r);
        return;
    }
    let discriminant = &b * &b - a * &c;
    if discriminant.is_negative() || (a.is_negative() && h * &b < a * t) {
        r.lo = f64::INFINITY;
        r.hi = f64::NEG_INFINITY;
        return;
    }
    let (lo, hi) = if discriminant.is_zero() {
        let vertex = ratio(-b, a);
        (vertex, vertex)
    } else {
        let shift = 64usize.saturating_sub(discriminant.bits() as usize / 2);
        let root = (discriminant << (2 * shift)).sqrt();
        let v = if b.is_negative() { root } else { -root } - (b << shift);
        let p = ratio(v.clone(), &(a << shift));
        let q = ratio(c << shift, &v);
        (p.min(q), p.max(q))
    };
    if a.is_negative() {
        r.lo = r.lo.max(lo);
        r.hi = r.hi.min(hi);
    } else if h.is_positive() {
        r.lo = r.lo.max(hi);
    } else {
        r.hi = r.hi.min(lo);
    }
}

impl Face {
    fn new(r: ConeRow, at: Endpoint, span: Option<f64>, rev: bool) -> Self {
        let right = usize::from(span.is_some() && matches!(at, Endpoint::Right));
        let span = q(span.unwrap_or(1.));
        let transform = |[a, b, c]: [f64; 3]| {
            let mut v = [q(-a), q(a), q(c) * &span];
            v[right] += q(b) * &span;
            if rev {
                v.swap(0, 1);
            }
            v
        };
        Self::from_affine(
            transform([-r.a, -r.b, r.rhs]),
            r.p.into_iter().map(transform).collect(),
        )
    }

    fn from_affine(t: [BigRational; 3], z: Vec<[BigRational; 3]>) -> Self {
        let unit = t
            .iter()
            .chain(z.iter().flatten())
            .map(BigRational::denom)
            .max()
            .unwrap()
            .clone();
        let integer = |v: BigRational| v.numer() * (&unit / v.denom());
        let t = t.map(integer);
        let z: Vec<_> = z.into_iter().map(|row| row.map(integer)).collect();
        let gram = std::array::from_fn(|i| {
            std::array::from_fn(|j| &t[i] * &t[j] - z.iter().map(|v| &v[i] * &v[j]).sum::<BigInt>())
        });
        Self { t, gram }
    }

    fn restrict(&self, fixed: usize, x: &BigRational, r: &mut Interval) {
        let free = 1 - fixed;
        let g = &self.gram;
        let (n, d) = (x.numer(), x.denom());
        let b = &g[free][fixed] * n + &g[free][2] * d;
        let c = (&g[fixed][fixed] * n + ((&g[fixed][2] * d) << 1usize)) * n + &g[2][2] * d * d;
        let t = &self.t[fixed] * n + &self.t[2] * d;
        restrict_quadratic(
            &(&g[free][free] * d * d),
            b * d,
            c,
            &(&self.t[free] * d),
            t,
            r,
        );
    }

    fn restrict_domain(&self, r: &mut Interval) {
        let g = &self.gram;
        let a = &g[1][1];
        if a.is_positive() {
            return;
        }
        let axial = |i: usize| &self.t[1] * &g[1][i] - a * &self.t[i];
        let (h, t) = (axial(0), axial(2));
        if a.is_zero() {
            if self.t[1].is_zero() {
                restrict_quadratic(
                    &g[0][0],
                    g[0][2].clone(),
                    g[2][2].clone(),
                    &self.t[0],
                    self.t[2].clone(),
                    r,
                );
            } else if h.is_zero() && t.is_zero() {
                restrict_quadratic(&g[0][0], g[0][2].clone(), g[2][2].clone(), &h, t, r);
            } else {
                restrict_linear(&h, &t, r);
            }
            return;
        }
        let projected = |i: usize, j: usize| &g[1][i] * &g[1][j] - a * &g[i][j];
        restrict_quadratic(&projected(0, 0), projected(0, 2), projected(2, 2), &h, t, r);
    }
}

#[derive(Clone)]
struct HalfSpace([BigRational; 3]);

impl HalfSpace {
    fn restrict(&self, fixed: usize, x: f64, r: &mut Interval) {
        let slope = &self.0[1 - fixed];
        let rhs = &self.0[2] - &self.0[fixed] * q(x);
        if slope.is_zero() {
            if rhs.is_negative() {
                r.hi = f64::NEG_INFINITY;
                r.lo = f64::INFINITY;
            }
        } else {
            let bound = (rhs / slope).to_f64().unwrap();
            if slope.is_positive() {
                r.hi = r.hi.min(bound);
            } else {
                r.lo = r.lo.max(bound);
            }
        }
    }
}

#[derive(Clone, Default)]
struct Stage {
    faces: Vec<Face>,
    planes: Vec<HalfSpace>,
}
impl Stage {
    fn slice(&self, x: f64, mut r: Interval) -> Interval {
        for plane in &self.planes {
            plane.restrict(0, x, &mut r);
        }
        let x = q(x);
        for f in &self.faces {
            f.restrict(0, &x, &mut r)
        }
        r
    }
    fn project(&self, mut domain: Interval, other: Interval) -> Option<Interval> {
        if other.lo == other.hi {
            for plane in &self.planes {
                plane.restrict(1, other.lo, &mut domain);
            }
            let x = q(other.lo);
            for f in &self.faces {
                f.restrict(1, &x, &mut domain);
            }
            return intersect(domain, POS);
        }
        for plane in &self.planes {
            if plane.0[1].is_zero() {
                plane.restrict(1, 0., &mut domain);
            }
        }
        for f in &self.faces {
            f.restrict_domain(&mut domain);
        }
        if domain.lo > domain.hi || !domain.lo.is_finite() {
            return None;
        }
        let gap = |x| {
            let s = self.slice(x, other);
            s.hi - s.lo
        };
        let mut l = domain.lo;
        let mut h = domain.hi;
        if h.is_infinite() {
            h = l + l.abs().max(1.);
            let mut prev = l;
            while h.is_finite() && gap(h) > gap(prev) && gap(h) < 0. {
                prev = h;
                h *= 2.
            }
            if !h.is_finite() {
                return None;
            }
        }
        let mut w = l;
        if gap(w) < 0. {
            if gap(h) >= 0. {
                w = h
            } else {
                for _ in 0..2048 {
                    let m = l.midpoint(h);
                    let a = l.midpoint(m);
                    let b = m.midpoint(h);
                    if gap(m) >= 0. {
                        w = m;
                        break;
                    }
                    if a == l && b == h {
                        break;
                    }
                    if gap(a) > gap(b) {
                        h = b
                    } else if gap(a) < gap(b) {
                        l = a
                    } else {
                        l = a;
                        h = b
                    }
                }
            }
        }
        if gap(w).is_nan() || gap(w) < 0. {
            return None;
        }
        let edge = |mut a: f64, mut b: f64| {
            if gap(b) >= 0. {
                return b;
            }
            loop {
                let m = a.midpoint(b);
                if m == a || m == b {
                    return a;
                }
                if gap(m) >= 0. { a = m } else { b = m }
            }
        };
        let mut upper = domain.hi;
        if upper.is_infinite() {
            let mut recession = self.clone();
            for f in &mut recession.faces {
                f.t[2].set_zero();
                for j in 0..3 {
                    f.gram[j][2].set_zero();
                    f.gram[2][j].set_zero();
                }
            }
            for plane in &mut recession.planes {
                plane.0[2] = q(0.);
            }
            let dr = recession.slice(
                1.,
                Interval {
                    lo: if other.lo.is_finite() { 0. } else { other.lo },
                    hi: if other.hi.is_finite() { 0. } else { other.hi },
                },
            );
            if dr.lo > dr.hi {
                upper = w + w.abs().max(1.);
                while upper.is_finite() && gap(upper) >= 0. {
                    upper *= 2.
                }
            }
        }
        Some(Interval {
            lo: edge(w, domain.lo),
            hi: if upper.is_infinite() {
                upper
            } else {
                edge(w, upper)
            },
        })
    }
}

impl ConeGrid {
    fn stage(&self, i: usize, rev: bool) -> Stage {
        let span = self.spans.get(i).copied();
        let mut stage = Stage::default();
        for (at, row) in self.faces(i) {
            let mut nonzero = row.p.iter().filter(|v| **v != [0.; 3]);
            let first = nonzero.next();
            if nonzero.next().is_none() {
                let [u, x, c] = first.copied().unwrap_or([0.; 3]);
                for sign in [-1., 1.]
                    .into_iter()
                    .take(if first.is_some() { 2 } else { 1 })
                {
                    let d = (q(row.a) + q(sign * u)) / q(span.unwrap_or(1.));
                    let mut coefficients = [-&d, d, q(row.rhs) - q(sign * c)];
                    let right = span.is_some() && matches!(at, Endpoint::Right);
                    coefficients[usize::from(right)] += q(row.b) + q(sign * x);
                    if rev {
                        coefficients.swap(0, 1);
                    }
                    stage.planes.push(HalfSpace(coefficients));
                }
            } else {
                stage.faces.push(Face::new(row, at, span, rev));
            }
        }
        stage
    }
    fn has_successor(&self, i: usize, stage: &Stage, x: f64, next: Interval) -> bool {
        let valid = |y| self.certify(i, x, y, false);
        if next.lo == next.hi {
            return valid(next.lo);
        }
        let r = stage.slice(x, next);
        let lo = r.lo.min(next.hi);
        let hi = r.hi.max(next.lo);
        valid(middle(Interval { lo, hi })) || valid(hi) || valid(lo)
    }
    fn controllable_range(
        &self,
        i: usize,
        stage: &Stage,
        next: Interval,
        mut r: Interval,
    ) -> Option<Interval> {
        let valid = |x| self.has_successor(i, stage, x, next);
        r.lo = inward(r.lo, r.hi, valid)?;
        if r.hi.is_finite() {
            r.hi = inward(r.hi, r.lo, valid)?;
        }
        Some(r)
    }
    pub fn reachability(&self, start: Interval, end: Interval) -> Result<ConeReachability, Error> {
        Interval::new(start.lo, start.hi)?;
        Interval::new(end.lo, end.hi)?;
        let n = self.spans.len();
        let feasible: Vec<_> = (0..=n)
            .map(|i| self.stage(i, false).project(POS, ALL))
            .collect();
        let mut k = vec![None; n + 1];
        let mut l = k.clone();
        k[n] = feasible[n].and_then(|r| intersect(r, end));
        l[0] = feasible[0].and_then(|r| intersect(r, start));
        let mut certified = k.clone();
        let mut unresolved = false;
        for i in (0..n).rev() {
            let Some(next) = k[i + 1] else { break };
            let stage = self.stage(i, false);
            k[i] = stage.project(POS, next);
            if let (Some(range), Some(inner)) = (k[i], certified[i + 1]) {
                let candidate = if inner.lo == next.lo && inner.hi == next.hi {
                    Some(range)
                } else {
                    stage.project(POS, inner)
                };
                certified[i] = candidate.and_then(|r| self.controllable_range(i, &stage, inner, r));
                unresolved |= certified[i].is_none();
            }
        }
        for i in 0..n {
            l[i + 1] = l[i].and_then(|r| self.stage(i, true).project(feasible[i + 1]?, r))
        }
        let mut out = ConeReachability {
            feasible,
            controllable: k,
            reachable: l,
            x: vec![],
            u: vec![],
            seconds: None,
            status: ConeStatus::Infeasible,
            escalated: false,
        };
        if unresolved {
            out.status = ConeStatus::UnresolvedPredicate;
            return Ok(out);
        }
        let Some(initial) = certified[0].and_then(|r| intersect(r, start)) else {
            return Ok(out);
        };
        let mut x = initial.hi;
        let mut xs = vec![x];
        let mut us = vec![];
        let mut time = 0.;
        out.status = ConeStatus::UnresolvedPredicate;
        for (i, &span) in self.spans.iter().enumerate() {
            if !x.is_finite() {
                out.status = ConeStatus::Unbounded;
                return Ok(out);
            }
            let next = certified[i + 1].ok_or(Error::Numerical)?;
            let r = self.stage(i, false).slice(x, next);
            let y = r.hi.max(next.lo);
            if y == f64::INFINITY {
                out.status = ConeStatus::Unbounded;
                return Ok(out);
            }
            let future_stage = (i + 1 < n).then(|| self.stage(i + 1, false));
            let valid = |y| {
                self.certify(i, x, y, false)
                    && if let Some(stage) = &future_stage {
                        self.has_successor(i + 1, stage, y, certified[i + 2].unwrap())
                    } else {
                        self.certify(n, y, y, false)
                    }
            };
            let Some(y) = inward(y, r.lo.min(y), valid) else {
                return Ok(out);
            };
            if x + y == 0. {
                out.status = ConeStatus::GreedyStop;
                return Ok(out);
            }
            time += span / (x.sqrt() + y.sqrt());
            xs.push(y);
            us.push((y - x) / span);
            x = y;
        }
        out.status = ConeStatus::Ok;
        out.x = xs;
        out.u = us;
        out.seconds = Some(crate::finite(time)?);
        Ok(out)
    }
    pub fn phase_one(&self, start: f64, end: f64) -> Result<Vec<f64>, PhaseFailure> {
        let fixed = |x| Interval { lo: x, hi: x };
        let r = self
            .reachability(fixed(start), fixed(end))
            .map_err(|_| PhaseFailure::Unresolved)?;
        if r.status == ConeStatus::Infeasible {
            return Err(PhaseFailure::Infeasible);
        }
        let n = self.spans.len();
        let mut xs = vec![start];
        for i in 0..n {
            let next = r.controllable[i + 1].ok_or(PhaseFailure::Unresolved)?;
            let range = self.stage(i, false).slice(xs[i], next);
            if range.lo > range.hi {
                return Err(PhaseFailure::Unresolved);
            }
            let y = middle(range);
            if !self.certify(i, xs[i], y, true) || i + 1 < n && y <= 0. {
                return Err(if self.certify(i, xs[i], y, false) {
                    PhaseFailure::BoundaryOnly
                } else {
                    PhaseFailure::Unresolved
                });
            }
            xs.push(y)
        }
        if !self.certify(n, end, end, true) {
            return Err(PhaseFailure::BoundaryOnly);
        }
        Ok(xs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelling_intercepts() {
        for (delta, x) in [(2f64.powi(-52), 0.5), (2f64.powi(-12), 0.6)] {
            let face = Face::from_affine(
                [1., -1., 1.].map(q),
                vec![[1. - delta, delta - 1., 1.].map(q)],
            );
            let mut r = POS;
            face.restrict(0, &q(x), &mut r);
            assert_eq!((r.lo, r.hi), (0., x));
        }
    }

    #[test]
    fn distant_vertex_half_lines() {
        for (h, v) in [(1., 1e-16), (1., 1e-17), (1e200, 1e-150)] {
            for sign in [-1., 1.] {
                let face = Face::from_affine([0., h, 0.].map(q), vec![[0., sign * v, sign].map(q)]);
                let mut r = ALL;
                face.restrict(0, &q(0.), &mut r);
                let bound = (q(1.) / (q(h) - q(v))).to_f64().unwrap();
                assert_eq!((r.lo, r.hi), (bound, f64::INFINITY));
            }
        }
    }

    #[test]
    fn parallel_half_lines() {
        for h in [-1., 1.] {
            let face = |c| Face::from_affine([0., h, c].map(q), vec![[0., 1., -1.].map(q)]);
            let mut r = ALL;
            face(-h).restrict(0, &q(0.), &mut r);
            let expected = if h > 0. {
                (1., f64::INFINITY)
            } else {
                (f64::NEG_INFINITY, 1.)
            };
            assert_eq!((r.lo, r.hi), expected);
            let face = face((-h).next_down());
            face.restrict(0, &q(0.), &mut r);
            assert!(r.lo > r.hi);
        }
    }
}
