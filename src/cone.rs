pub use crate::barrier::socp::PreparedCone;
pub use crate::reachability::{Interval, Status as ConeStatus};
use crate::{
    Error,
    grid::{Endpoint, ReachGrid, q},
    interior::PhaseFailure,
    physical::{Bounds, Row},
};
use num_traits::ToPrimitive;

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
    t: [f64; 3],
    z: Vec<[f64; 3]>,
}
fn norm(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(0., f64::hypot)
}
fn binade(v: f64) -> f64 {
    f64::from_bits((v.to_bits() & (0x7ff << 52)).max(1 << 52))
}

fn minor(v: &[f64; 3], p: &[f64; 3], j: usize) -> f64 {
    if p[j] == 0. || v[1] == 0. {
        return v[j];
    }
    if v == p || (v[j] == -v[1] && p[j] == -p[1]) {
        return 0.;
    }
    let product = v[1] * p[j];
    if product.is_normal() && (v[j] * p[1]).is_finite() {
        (v[j].mul_add(p[1], -product) - v[1].mul_add(p[j], -product)) / p[1]
    } else {
        (q(v[j]) - q(v[1]) * q(p[j]) / q(p[1])).to_f64().unwrap()
    }
}

impl Face {
    fn new(mut r: ConeRow, at: Endpoint, span: Option<f64>, rev: bool) -> Self {
        r.normalize();
        let transform = |[a, b, p]: [f64; 3]| {
            let d = a / span.unwrap_or(1.);
            let mut c = if span.is_none() || matches!(at, Endpoint::Left) {
                [b - d, d, p]
            } else {
                [-d, b + d, p]
            };
            if rev {
                c.swap(0, 1)
            }
            c
        };
        Self {
            t: transform([-r.a, -r.b, r.rhs]),
            z: r.p.into_iter().map(transform).collect(),
        }
    }
    fn pivot(&self) -> &[f64; 3] {
        self.z
            .iter()
            .max_by(|a, b| a[1].abs().total_cmp(&b[1].abs()))
            .unwrap()
    }
    fn perpendicular(
        &self,
        residual: impl Fn(&[f64; 3]) -> f64,
        d: f64,
    ) -> impl Iterator<Item = f64> {
        let along = self.z.iter().map(|v| residual(v) * (v[1] / d)).sum::<f64>();
        self.z
            .iter()
            .map(move |v| (-along).mul_add(v[1] / d, residual(v)))
    }
    fn dot(&self, j: usize, d: f64) -> f64 {
        let scale = binade(d);
        let mut sum: f64 = 0.;
        let mut error = 0.;
        for v in &self.z {
            let b = v[1] / scale;
            let product = v[j] * b;
            let next = sum + product;
            let delta = next - sum;
            error += (sum - (next - delta)) + (product - delta) + v[j].mul_add(b, -product);
            sum = next;
        }
        (sum + error) / (d / scale)
    }
    fn domain(&self) -> Option<Self> {
        let [a, h, c] = self.t;
        let d = norm(self.z.iter().map(|v| v[1]));
        if !d.is_finite()
            || !self
                .t
                .iter()
                .chain(self.z.iter().flatten())
                .all(|v| v.is_finite())
        {
            return Some(self.clone());
        }
        if d == 0. {
            return (h == 0.).then(|| self.clone());
        }
        let near_parabolic = (h.abs() - d).abs() <= (self.z.len() as f64 + 2.) * f64::EPSILON * d;
        if !near_parabolic && h.abs() > d {
            return None;
        }
        let pivot = self.pivot();
        let k = h / d;
        let mut z: Vec<_> = self
            .perpendicular(|v| minor(v, pivot, 0), d)
            .zip(self.perpendicular(|v| minor(v, pivot, 2), d))
            .map(|(a, b)| [a, 0., b])
            .collect();
        let axial = |j: usize| {
            if z.iter().all(|v| v[j] == 0.) {
                minor(&self.t, pivot, j)
            } else {
                (-k).mul_add(self.dot(j, d), self.t[j])
            }
        };
        let mut t = [axial(0), 0., axial(2)];
        let mut s = (1. - k) * (1. + k);
        if near_parabolic {
            let dot = |j: usize| {
                self.z
                    .iter()
                    .map(|v| q(v[j]) * q(v[1]))
                    .sum::<num_rational::BigRational>()
            };
            let square = dot(1);
            let gap = &square - q(h) * q(h);
            if gap < q(0.) {
                return None;
            }
            let mut equality = gap == q(0.);
            for (j, value) in [(0, a), (2, c)] {
                let projected = q(value) - q(h) * dot(j) / &square;
                equality &= projected == q(0.);
                t[j] = projected.to_f64().unwrap();
            }
            if equality {
                for (row, v) in z.iter_mut().zip(&self.z) {
                    for j in [0, 2] {
                        row[j] = (q(v[j]) - q(v[1]) * q(self.t[j]) / q(h)).to_f64().unwrap();
                    }
                }
                return Some(Self { t, z });
            }
            s = (gap / square).to_f64().unwrap();
        }
        let scale = s.sqrt();
        for v in &mut z {
            v[0] *= scale;
            v[2] *= scale;
        }
        Some(Self { t, z })
    }
    fn restrict(&self, x: f64, r: &mut Interval) {
        let [a, h, c] = self.t;
        let t = a.mul_add(x, c);
        let z = |v: &[f64; 3]| v[0].mul_add(x, v[2]);
        let d = norm(self.z.iter().map(|v| v[1]));
        let n = norm(self.z.iter().map(z));
        let empty = Interval {
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
        };
        if ![d, n, t, h].into_iter().all(f64::is_finite) {
            *r = empty;
            return;
        }
        if d == 0. && h == 0. {
            if t < n {
                *r = empty;
            }
            return;
        }
        let s1 = binade(d.max(h.abs()));
        let s0 = if n == 0. && t == 0. {
            s1
        } else {
            binade(n.max(t.abs()))
        };
        let restore = |w: f64| {
            let ratio = s0 / s1;
            if ratio.is_normal() {
                w * ratio
            } else if s0 > s1 {
                w / s1 * s0
            } else {
                w * s0 / s1
            }
        };
        let (t, h, n) = (t / s0, h / s1, n / s0);
        let half_line = |r: &mut Interval, w: f64| {
            let y = restore(w);
            if y.is_nan() {
                *r = empty;
            } else if h > 0. {
                r.lo = r.lo.max(y)
            } else {
                r.hi = r.hi.min(y)
            }
        };
        if d == 0. {
            half_line(r, (n - t) / h);
            return;
        }
        let parallel = self.z.iter().map(|v| (z(v) / s0) * (v[1] / d)).sum::<f64>();
        let pivot = self.pivot();
        let residual = |v: &[f64; 3]| {
            let slope = minor(v, pivot, 0);
            let offset = minor(v, pivot, 2);
            let w = slope.mul_add(x, offset);
            if offset != 0. && w.abs() <= 8. * f64::EPSILON * offset.abs() {
                let affine = |p: &[f64; 3]| q(p[0]) * q(x) + q(p[2]);
                return ((affine(v) - q(v[1]) * affine(pivot) / q(pivot[1])) / q(s0))
                    .to_f64()
                    .unwrap();
            }
            w / s0
        };
        let perp = norm(self.perpendicular(residual, d));
        if perp == 0. {
            let d = d / s1;
            let signed = n.copysign(z(pivot)) * pivot[1].signum();
            let anchored = pivot[0] == -pivot[1] && pivot[2] == 0.;
            let tight =
                d > 0. && d.mul_add(t, -h * signed).abs() <= 8. * f64::EPSILON * d.max(h.abs()) * n;
            let centered = tight || (anchored && h.abs() <= d);
            let (center, slack) = if !centered {
                (0., t)
            } else if anchored {
                (x, residual(&self.t))
            } else {
                let y = -(q(pivot[0]) * q(x) + q(pivot[2])) / q(pivot[1]);
                let margin = (q(a) * q(x) + q(self.t[1]) * &y + q(c)) / q(s0);
                (y.to_f64().unwrap(), margin.to_f64().unwrap())
            };
            if centered && h.abs() <= d && slack < 0. {
                *r = empty;
                return;
            }
            let shifted = centered && center.is_finite() && slack.is_finite();
            for (slope, rhs) in [(d - h, t - signed), (-d - h, t + signed)] {
                if slope == 0. {
                    let margin = if shifted { slack } else { rhs };
                    if margin < 0. {
                        *r = empty;
                    }
                    continue;
                }
                let bound = if shifted {
                    let y = center + restore(slack / slope);
                    if y.abs() >= 0.5 * center.abs() {
                        y
                    } else {
                        restore(rhs / slope)
                    }
                } else {
                    restore(rhs / slope)
                };
                if bound.is_nan() {
                    *r = empty;
                    return;
                }
                if slope > 0. {
                    r.hi = r.hi.min(bound);
                } else {
                    r.lo = r.lo.max(bound);
                }
            }
            return;
        }
        let d = d / s1;
        let aa = (d - h.abs()) * (d + h.abs());
        let bb = self
            .z
            .iter()
            .map(|v| (z(v) / s0) * (v[1] / s1))
            .sum::<f64>()
            - t * h;
        let cc = (n - t.abs()) * (n + t.abs());
        let axial = d.mul_add(t, -h * parallel);
        let radial = aa.abs().sqrt() * perp;
        let det_root = if aa > 0. {
            if axial < radial {
                r.lo = f64::INFINITY;
                r.hi = f64::NEG_INFINITY;
                return;
            }
            ((axial - radial) * (axial + radial)).sqrt()
        } else {
            axial.hypot(radial)
        };
        if aa == 0. {
            if bb * h >= 0. && (bb != 0. || perp > 0.) {
                r.lo = f64::INFINITY;
                r.hi = f64::NEG_INFINITY;
                return;
            }
            let bound = if bb == 0. { -t / h } else { -0.5 * cc / bb };
            half_line(r, bound);
            return;
        }
        let v = -bb - det_root.copysign(bb);
        let (p, q) = if det_root == 0. {
            (-bb / aa, -bb / aa)
        } else if v == 0. {
            (0., 0.)
        } else {
            (v / aa, cc / v)
        };
        let (p, q) = (restore(p), restore(q));
        if p.is_nan() || q.is_nan() {
            *r = empty;
            return;
        }
        let (l, u) = (p.min(q), p.max(q));
        if aa > 0. || h > 0. {
            r.lo = r.lo.max(if aa > 0. { l } else { u })
        }
        if aa > 0. || h < 0. {
            r.hi = r.hi.min(if aa > 0. { u } else { l })
        }
    }
}

struct Stage(Vec<Face>);
impl Stage {
    fn slice(&self, x: f64, mut r: Interval) -> Interval {
        for f in &self.0 {
            f.restrict(x, &mut r)
        }
        r
    }
    fn project(&self, mut domain: Interval, other: Interval) -> Option<Interval> {
        if other.lo == other.hi {
            for mut f in self.0.iter().cloned() {
                f.t.swap(0, 1);
                for v in &mut f.z {
                    v.swap(0, 1)
                }
                f.restrict(other.lo, &mut domain);
            }
            return intersect(domain, POS);
        }
        for mut f in self.0.iter().filter_map(Face::domain) {
            f.t.swap(0, 1);
            for v in &mut f.z {
                v.swap(0, 1)
            }
            f.restrict(0., &mut domain)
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
            let recession = Stage(
                self.0
                    .iter()
                    .cloned()
                    .map(|mut f| {
                        f.t[2] = 0.;
                        for v in &mut f.z {
                            v[2] = 0.
                        }
                        f
                    })
                    .collect(),
            );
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
        Stage(
            self.faces(i)
                .map(|(at, r)| Face::new(r, at, self.spans.get(i).copied(), rev))
                .collect(),
        )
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
        for i in (0..n).rev() {
            k[i] = k[i + 1].and_then(|r| self.stage(i, false).project(POS, r))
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
        let Some(initial) = out.controllable[0].and_then(|r| intersect(r, start)) else {
            return Ok(out);
        };
        let mut x = initial.hi;
        if start.lo != start.hi && x.is_finite() && n == 1 && end.lo == end.hi {
            for _ in 0..64 {
                if self.certify(0, x, end.lo, false) || x <= initial.lo {
                    break;
                }
                x = x.next_down().max(initial.lo)
            }
        }
        let mut xs = vec![x];
        let mut us = vec![];
        let mut time = 0.;
        out.status = ConeStatus::UnresolvedPredicate;
        for (i, &span) in self.spans.iter().enumerate() {
            if !x.is_finite() {
                out.status = ConeStatus::Unbounded;
                return Ok(out);
            }
            let next = out.controllable[i + 1].ok_or(Error::Numerical)?;
            let r = self.stage(i, false).slice(x, next);
            let mut y = r.hi.min(next.hi);
            if y == f64::INFINITY {
                out.status = ConeStatus::Unbounded;
                return Ok(out);
            }
            let valid = |y| {
                self.certify(i, x, y, false)
                    && if i + 1 == n {
                        self.certify(n, y, y, false)
                    } else {
                        let future = out.controllable[i + 2].unwrap();
                        future.lo != future.hi || self.certify(i + 1, y, future.lo, false)
                    }
            };
            for _ in 0..64 {
                if y < next.lo || valid(y) {
                    break;
                }
                y = y.next_down()
            }
            if y < next.lo || !valid(y) {
                return Ok(out);
            }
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
    fn distant_vertex_half_lines() {
        for (h, v) in [(1., 1e-16), (1., 1e-17), (1e200, 1e-150)] {
            for sign in [-1., 1.] {
                let face = Face {
                    t: [0., h, 0.],
                    z: vec![[0., sign * v, sign]],
                };
                let mut r = ALL;
                face.restrict(0., &mut r);
                assert_eq!((r.lo, r.hi), (1. / (h - v), f64::INFINITY));
            }
        }
    }

    #[test]
    fn parallel_half_lines() {
        for h in [-1., 1.] {
            let mut face = Face {
                t: [0., h, -h],
                z: vec![[0., 1., -1.]],
            };
            let mut r = ALL;
            face.restrict(0., &mut r);
            let expected = if h > 0. {
                (1., f64::INFINITY)
            } else {
                (f64::NEG_INFINITY, 1.)
            };
            assert_eq!((r.lo, r.hi), expected);
            face.t[2] = face.t[2].next_down();
            face.restrict(0., &mut r);
            assert!(r.lo > r.hi);
        }
    }
}
