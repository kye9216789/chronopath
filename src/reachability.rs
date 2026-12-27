//! Backward projection in (x,u), then greedy forward selection.
//! Use exact rationals for the represented data until profile export.
use crate::{
    Error, finite,
    grid::{Adjacent, Endpoint, Grid, q},
};
use num_rational::BigRational as Q;
use num_traits::{ToPrimitive, Zero};

#[derive(Debug, Clone, Copy)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}

fn export(v: &Q) -> Result<f64, Error> {
    let x = finite(v.to_f64().ok_or(Error::Numerical)?)?;
    if x == 0. && !v.is_zero() {
        return Err(Error::Numerical);
    }
    Ok(x)
}

#[derive(Clone)]
struct Region {
    lo: Q,
    hi: Option<Q>,
}
impl Region {
    fn node(fixed: Option<f64>) -> Self {
        Self {
            lo: fixed.map_or_else(Q::zero, q),
            hi: fixed.map(q),
        }
    }
    fn export(&self) -> Result<Interval, Error> {
        Ok(Interval {
            lo: export(&self.lo)?,
            hi: self
                .hi
                .as_ref()
                .map(export)
                .transpose()?
                .unwrap_or(f64::INFINITY),
        })
    }
    // Intersect with c*x <= d without discarding any nonzero determinant.
    fn restrict(&mut self, c: Q, d: Q) -> Result<(), Error> {
        if c > Q::zero() {
            let bound = d / c;
            if self.hi.as_ref().is_none_or(|hi| &bound < hi) {
                self.hi = Some(bound);
            }
        } else if c < Q::zero() {
            let bound = d / c;
            if bound > self.lo {
                self.lo = bound;
            }
        } else if d < Q::zero() {
            return Err(Error::Infeasible);
        }
        if self.hi.as_ref().is_some_and(|hi| hi < &self.lo) {
            return Err(Error::Infeasible);
        }
        Ok(())
    }
}

/// For a right-end row substitute y=x+span*u before eliminating u.
fn terms(row: &Adjacent, span: &Q) -> (Q, Q) {
    let b = q(row.row.b);
    let a = q(row.row.a);
    match row.at {
        Endpoint::Left => (a, b),
        Endpoint::Right => (a + span * &b, b),
    }
}

fn project(
    rows: &[Adjacent],
    fixed: Option<f64>,
    next: &Region,
    span: &Q,
) -> Result<Region, Error> {
    let mut x = Region::node(fixed);
    let endpoint = |v: &Q| (q(-1.) / span, v / span);
    let mut lower = vec![endpoint(&next.lo)];
    let mut upper = Vec::new();
    if let Some(hi) = &next.hi {
        upper.push(endpoint(hi));
    }
    for row in rows {
        let (a, b) = terms(row, span);
        let bounds = row.bounds();
        if a.is_zero() {
            x.restrict(b.clone(), q(bounds.upper))?;
            x.restrict(-b, -q(bounds.lower))?;
        } else {
            let slope = -b / &a;
            let (lo, hi) = if a > Q::zero() {
                (bounds.lower, bounds.upper)
            } else {
                (bounds.upper, bounds.lower)
            };
            lower.push((slope.clone(), q(lo) / &a));
            upper.push((slope, q(hi) / a));
        }
    }
    crate::interior::eliminate(&lower, &upper, |a, b| x.restrict(a, b))?;
    Ok(x)
}

fn successor(rows: &[Adjacent], span: &Q, x: &Q, next: &Region) -> Result<Q, Error> {
    // Backward projection established viability, so only upper endpoints
    // can determine the maximum. Do not reconstruct an expanded x,y row.
    let mut best = next.hi.clone();
    for row in rows {
        let (a, b) = terms(row, span);
        if !a.is_zero() {
            let bound = if a > Q::zero() {
                row.bounds().upper
            } else {
                row.bounds().lower
            };
            let y = x + span * ((q(bound) - b * x) / a);
            if best.as_ref().is_none_or(|hi| &y < hi) {
                best = Some(y);
            }
        }
    }
    best.filter(|y| y >= &next.lo).ok_or(Error::Numerical)
}

// Check the actual output, using uncancelled physical terms. The contribution
// from quantizing the two nodes is capped independently of the grid spacing.
fn verify(row: &Adjacent, left: f64, right: f64, u: f64, span: f64) -> Result<(), Error> {
    let state = match row.at {
        Endpoint::Left => left,
        Endpoint::Right => right,
    };
    let (a, b) = (row.row.a, row.row.b);
    let bx = finite(b * state)?;
    let value = finite(a.mul_add(u, bx))?;
    let limit = value.clamp(row.bounds().lower, row.bounds().upper);
    let violation = (value - limit).abs();
    if violation == 0. {
        return Ok(());
    }
    let scale = finite(a * u)?.abs().max(bx.abs()).max(limit.abs());
    let eps = f64::EPSILON;
    let quantization = a.abs() * (eps * left + eps * right) / span;
    let allowance = 16. * eps * scale + quantization.min(eps.sqrt() * scale);
    if violation > allowance {
        return Err(Error::Numerical);
    }
    Ok(())
}

#[derive(Debug)]
pub struct Profile {
    pub controllable: Vec<Interval>,
    pub x: Vec<f64>,
    pub u: Vec<f64>,
    pub seconds: f64,
}

impl Grid {
    fn regions(&self) -> Result<Vec<Region>, Error> {
        if self.fixed.last() == Some(&None) {
            return Err(Error::InvalidInput);
        }
        let mut k: Vec<_> = self.fixed.iter().copied().map(Region::node).collect();
        for i in (0..self.stages.len()).rev() {
            k[i] = project(&self.stages[i], self.fixed[i], &k[i + 1], &q(self.spans[i]))?;
        }
        Ok(k)
    }
    /// Prescribe final squared speed. Intervals are rounded to nearest f64.
    pub fn controllable(&self) -> Result<Vec<Interval>, Error> {
        self.regions()?.iter().map(Region::export).collect()
    }
    /// Start is a squared speed. Unbounded or unresolved outputs are numerical errors.
    pub fn solve(&self, start: f64) -> Result<Profile, Error> {
        if !start.is_finite() || start < 0. {
            return Err(Error::InvalidInput);
        }
        let k = self.regions()?;
        let controllable: Vec<_> = k.iter().map(Region::export).collect::<Result<_, _>>()?;
        if start < controllable[0].lo || start > controllable[0].hi {
            return Err(Error::Infeasible);
        }
        let mut current = q(start);
        // A rounded interval endpoint can fall just outside the real set.
        // Keep the supplied start in the output and audit it like every node.
        if current < k[0].lo {
            current = k[0].lo.clone();
        }
        if let Some(hi) = &k[0].hi
            && current > *hi
        {
            current = hi.clone();
        }
        let mut x = vec![start];
        let mut u = Vec::new();
        let mut seconds = 0.;
        for (i, rows) in self.stages.iter().enumerate() {
            let span = self.spans[i];
            current = successor(rows, &q(span), &current, &k[i + 1])?;
            let next = export(&current)?;
            if x[i] == 0. && next == 0. {
                return Err(Error::GreedyStop);
            }
            let acceleration = finite((next - x[i]) / span)?;
            for row in rows {
                verify(row, x[i], next, acceleration, span)?;
            }
            let time = span / (x[i].sqrt() + next.sqrt());
            if !time.is_normal() {
                return Err(Error::Numerical);
            }
            seconds = finite(seconds + time)?;
            x.push(next);
            u.push(acceleration);
        }
        Ok(Profile {
            controllable,
            x,
            u,
            seconds,
        })
    }
}

use crate::{grid::ReachGrid, physical::Row};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok,
    Infeasible,
    GreedyStop,
    Unbounded,
    UnresolvedPredicate,
}

#[derive(Debug)]
pub struct Reachability {
    pub feasible: Vec<Option<Interval>>,
    pub controllable: Vec<Option<Interval>>,
    pub reachable: Vec<Option<Interval>>,
    pub x: Vec<f64>,
    pub u: Vec<f64>,
    pub seconds: Option<f64>,
    pub status: Status,
    pub greedy_stop_stage: Option<usize>,
    pub unresolved_predicates: usize,
    pub active_ties: bool,
    pub monotone_successor: bool,
}

impl Interval {
    pub fn new(lo: f64, hi: f64) -> Result<Self, Error> {
        if lo >= 0. && lo.is_finite() && hi >= lo {
            Ok(Self { lo, hi })
        } else {
            Err(Error::InvalidInput)
        }
    }
}

impl Region {
    fn intersect(&self, interval: Interval) -> Option<Self> {
        let mut r = self.clone();
        r.lo = r.lo.max(q(interval.lo));
        if interval.hi.is_finite() {
            r.restrict(q(1.), q(interval.hi)).ok()?;
        }
        r.hi.as_ref().is_none_or(|hi| hi >= &r.lo).then_some(r)
    }
}

#[derive(Clone, Copy)]
enum Projection<'a> {
    Local,
    Backward(&'a Q, &'a Region),
    Forward(&'a Q, &'a Region),
}

fn extrema(rows: &[Row], mut range: Region, pass: Projection<'_>) -> Option<Region> {
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    let mut plane = |a: Q, b: Q, d: Q| {
        if a.is_zero() {
            range.restrict(b, d).ok()
        } else {
            let lines = if a > Q::zero() {
                &mut upper
            } else {
                &mut lower
            };
            lines.push((-b / &a, d / a));
            Some(())
        }
    };
    for row in rows {
        let b = q(row.b);
        let mut a = q(row.a);
        if let Projection::Forward(span, _) = pass {
            a -= span * &b;
        }
        if row.bounds.upper.is_finite() {
            plane(a.clone(), b.clone(), q(row.bounds.upper))?;
        }
        if row.bounds.lower.is_finite() {
            plane(-a, -b, -q(row.bounds.lower))?;
        }
    }
    if let Projection::Backward(span, other) | Projection::Forward(span, other) = pass {
        let a = if matches!(pass, Projection::Forward(..)) {
            -span
        } else {
            span.clone()
        };
        plane(-&a, q(-1.), -&other.lo)?;
        if let Some(hi) = &other.hi {
            plane(a, q(1.), hi.clone())?;
        }
    }
    for (m, c) in lower {
        for (n, d) in &upper {
            range.restrict(&m - n, d - &c).ok()?;
        }
    }
    Some(range)
}

fn export_witness(value: &Q) -> Result<f64, Error> {
    let rounded = export(value)?;
    if rounded.is_subnormal() && q(rounded) != *value {
        return Err(Error::Numerical);
    }
    Ok(rounded)
}

fn segment_seconds(span: f64, x: f64, y: f64) -> Result<f64, Error> {
    let denominator = x.sqrt() + y.sqrt();
    let seconds = finite(span / denominator)?;
    if seconds == 0. {
        return Err(Error::Numerical);
    }
    if seconds.is_subnormal() {
        let residual = q(seconds) * q(denominator) - q(span);
        let tolerance = q(4. * f64::EPSILON) * q(span);
        if residual > tolerance || residual < -tolerance {
            return Err(Error::Numerical);
        }
    }
    Ok(seconds)
}

fn export_sets(sets: &[Option<Region>]) -> Result<Vec<Option<Interval>>, Error> {
    sets.iter()
        .map(|s| s.as_ref().map(Region::export).transpose())
        .collect()
}

impl ReachGrid {
    pub fn reachability(&self, start: Interval, end: Interval) -> Result<Reachability, Error> {
        self.reachability_with_extrema(start, end, None)
    }

    pub(crate) fn reachability_with_extrema(
        &self,
        start: Interval,
        end: Interval,
        extrema: Option<&mut Vec<(Q, Q)>>,
    ) -> Result<Reachability, Error> {
        Interval::new(start.lo, start.hi)?;
        Interval::new(end.lo, end.hi)?;
        match self.exact_reachability(start, end, extrema) {
            Err(Error::Numerical) => Ok(Reachability {
                status: Status::UnresolvedPredicate,
                unresolved_predicates: 1,
                feasible: vec![None; self.nodes()],
                controllable: vec![None; self.nodes()],
                reachable: vec![None; self.nodes()],
                x: vec![],
                u: vec![],
                seconds: None,
                greedy_stop_stage: None,
                active_ties: false,
                monotone_successor: false,
            }),
            result => result,
        }
    }

    fn exact_reachability(
        &self,
        start: Interval,
        end: Interval,
        profiles: Option<&mut Vec<(Q, Q)>>,
    ) -> Result<Reachability, Error> {
        let n = self.spans.len();
        let spans: Vec<_> = self.spans.iter().copied().map(q).collect();
        let feasible: Vec<_> = self
            .stages
            .iter()
            .map(|rows| extrema(rows, Region::node(None), Projection::Local))
            .collect();
        let mut k = vec![None; n + 1];
        let mut l = vec![None; n + 1];
        k[n] = feasible[n].as_ref().and_then(|r| r.intersect(end));
        l[0] = feasible[0].as_ref().and_then(|r| r.intersect(start));
        for i in (0..n).rev() {
            k[i] = k[i + 1].as_ref().and_then(|next| {
                extrema(
                    &self.stages[i],
                    Region::node(None),
                    Projection::Backward(&spans[i], next),
                )
            });
        }
        for i in 0..n {
            l[i + 1] = l[i].as_ref().and_then(|prev| {
                extrema(
                    &self.stages[i],
                    feasible[i + 1].clone()?,
                    Projection::Forward(&spans[i], prev),
                )
            });
        }
        let mut result = Reachability {
            feasible: export_sets(&feasible)?,
            controllable: export_sets(&k)?,
            reachable: export_sets(&l)?,
            x: vec![],
            u: vec![],
            seconds: None,
            status: Status::Infeasible,
            greedy_stop_stage: None,
            unresolved_predicates: 0,
            active_ties: false,
            monotone_successor: false,
        };
        let Some(initial) = k[0].as_ref().and_then(|r| r.intersect(start)) else {
            return Ok(result);
        };
        let Some(mut x) = initial.hi else {
            result.status = Status::Unbounded;
            result.greedy_stop_stage = Some(0);
            return Ok(result);
        };
        result.x.push(export_witness(&x)?);
        let mut seconds = 0.;
        let mut monotone = true;
        for (i, span) in spans.iter().enumerate() {
            let mut best = k[i + 1].as_ref().ok_or(Error::Numerical)?.hi.clone();
            let mut tied = false;
            for row in &self.stages[i] {
                let d = if row.a > 0. {
                    row.bounds.upper
                } else {
                    row.bounds.lower
                };
                if row.a == 0. || !d.is_finite() {
                    continue;
                }
                let a = q(row.a);
                let b = q(row.b);
                monotone &= span * &b / &a <= q(1.);
                let y = &x + span * ((q(d) - b * &x) / a);
                if best.as_ref().is_none_or(|v| y < *v) {
                    best = Some(y);
                    tied = false;
                } else if best.as_ref() == Some(&y) {
                    tied = true;
                }
            }
            result.active_ties |= tied;
            let Some(y) = best else {
                result.status = Status::Unbounded;
                result.greedy_stop_stage = Some(i);
                return Ok(result);
            };
            if x.is_zero() && y.is_zero() {
                result.status = Status::GreedyStop;
                result.greedy_stop_stage = Some(i);
                return Ok(result);
            }
            let next = export_witness(&y)?;
            let time = segment_seconds(self.spans[i], result.x[i], next)?;
            seconds = finite(seconds + time)?;
            result.x.push(next);
            result.u.push(export_witness(&((&y - &x) / span))?);
            x = y;
        }
        result.status = Status::Ok;
        if let Some(profiles) = profiles {
            for (back, forward) in k.into_iter().zip(l) {
                let (Some(b), Some(f)) = (back, forward) else {
                    return Err(Error::Numerical);
                };
                let fast = match (b.hi, f.hi) {
                    (Some(x), Some(y)) => x.min(y),
                    (x, y) => x.or(y).ok_or(Error::Numerical)?,
                };
                profiles.push((fast, b.lo.max(f.lo)));
            }
        }
        result.monotone_successor = monotone;
        result.seconds = Some(seconds);
        Ok(result)
    }
}

#[cfg(test)]
mod reach_tests {
    use super::*;
    const ZERO: Interval = Interval { lo: 0., hi: 0. };

    #[test]
    fn one_sided_terminal_and_intervals() {
        let mut g = ReachGrid::new(&[0., 0.5, 1.]).unwrap();
        for i in 0..2 {
            g.add(i, -1., 0., -1., f64::INFINITY).unwrap();
            g.add(i, -1., 0., f64::NEG_INFINITY, 1.).unwrap();
        }
        g.add(2, 0., -2., -1., 0.).unwrap();
        let r = g
            .reachability(
                Interval::new(0., 0.5).unwrap(),
                Interval::new(0.25, 2.).unwrap(),
            )
            .unwrap();
        assert_eq!(r.status, Status::Ok);
        assert_eq!(r.feasible[2].unwrap().hi, 0.5);
        assert_eq!(r.controllable[0].unwrap().hi, 2.5);
        assert_eq!(r.reachable[1].unwrap().hi, 1.5);
        assert_eq!(r.x, [0.5, 1.5, 0.5]);
        assert!(r.active_ties && r.monotone_successor);
    }

    #[test]
    fn thin_gap_and_invalid_terminal() {
        let mut g = ReachGrid::new(&[0., 0.5]).unwrap();
        assert!(g.add(1, 1., 0., 0., 1.).is_err());
        assert!(g.add(0, 0., 1., f64::NAN, 1.).is_err());
        assert!(Interval::new(1., 0.).is_err());
        g.add(0, 3., 0., 1., 1.).unwrap();
        let y = Interval::new(1. / 3., 1. / 3.).unwrap();
        let r = g.reachability(ZERO, y).unwrap();
        assert_eq!(r.status, Status::Infeasible);
        assert!(r.controllable[0].is_none());
        assert_eq!(r.reachable[1].unwrap().hi, y.hi);
    }

    #[test]
    fn greedy_stop_and_unbounded() {
        let mut g = ReachGrid::new(&[0., 1.]).unwrap();
        let r = g.reachability(ZERO, ZERO).unwrap();
        assert_eq!(
            (r.status, r.greedy_stop_stage),
            (Status::GreedyStop, Some(0))
        );
        let all = Interval::new(0., f64::INFINITY).unwrap();
        assert_eq!(g.reachability(ZERO, all).unwrap().status, Status::Unbounded);
        g.add(0, 0., 0., 1., 1.).unwrap();
        assert!(g.reachability(ZERO, all).unwrap().feasible[0].is_none());
    }

    #[test]
    fn subnormal_witness_requires_faithful_export() {
        let m = f64::from_bits(1);
        let start = Interval::new(0., 1.).unwrap();
        for k in 1..=4 {
            let mut g = ReachGrid::new(&[0., 0.5]).unwrap();
            g.add(0, 0., 2., 0., k as f64 * m).unwrap();
            let r = g.reachability(start, ZERO).unwrap();
            if k % 2 == 0 {
                let x = (k / 2) as f64 * m;
                assert_eq!(r.status, Status::Ok);
                assert_eq!(r.x, [x, 0.]);
                assert_eq!(r.u, [-x]);
                assert_eq!(r.seconds, Some(1. / x.sqrt()));
            } else {
                assert_eq!(r.status, Status::UnresolvedPredicate);
                assert_eq!(r.unresolved_predicates, 1);
                assert!(r.x.is_empty() && r.seconds.is_none());
            }
        }
        let mut g = ReachGrid::new(&[0., 1.]).unwrap();
        g.add(0, 0., 1., 0., 3. * m).unwrap();
        assert_eq!(
            g.reachability(start, ZERO).unwrap().status,
            Status::UnresolvedPredicate
        );
        assert_eq!(segment_seconds(2. * m, 1., 1.), Ok(m));
        assert_eq!(segment_seconds(2. * m, 1., 0.25), Err(Error::Numerical));
    }
}
