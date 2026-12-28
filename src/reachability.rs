use crate::{
    Error, finite,
    grid::{Endpoint, Grid, ReachGrid},
    interior::{Envelope, Line, Range, compare, difference, eliminate, quotient},
    physical::{Bounds, Row},
};
use num_rational::BigRational as Q;
use num_traits::{Float, One, ToPrimitive, Zero};

fn q(v: f64) -> Q {
    let (m, e, sign) = v.integer_decode();
    if m == 0 {
        return Q::zero();
    }
    let shift = m.trailing_zeros();
    let m = (m >> shift) as i64 * sign as i64;
    let e = e + shift as i16;
    let (n, d) = Q::from_integer(m.into()).into_raw();
    Q::new_raw(n << e.max(0) as usize, d << (-e).max(0) as usize)
}

fn product(a: &Q, b: &Q) -> Q {
    Q::new_raw(a.numer() * b.numer(), a.denom() * b.denom())
}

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

impl Range {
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
}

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

impl Range {
    fn intersect(&self, interval: Interval) -> Option<Self> {
        let mut r = self.clone();
        r.lo = r.lo.max(q(interval.lo));
        if interval.hi.is_finite() {
            r.restrict(q(1.), q(interval.hi)).ok()?;
        }
        r.hi.as_ref().is_none_or(|hi| hi >= &r.lo).then_some(r)
    }
}

struct StageRow {
    original: Row,
    a: Q,
    right: bool,
}

impl StageRow {
    fn left(row: Row) -> Self {
        Self {
            original: row,
            a: q(row.a),
            right: false,
        }
    }
}

struct Chain<'a> {
    spans: &'a [f64],
    stages: Vec<Vec<StageRow>>,
}

enum Pass<'a> {
    Local,
    Backward(&'a Q, &'a Range, Option<Q>),
    Forward(&'a Q, &'a Range),
}

fn extrema(rows: &[StageRow], mut range: Range, pass: Pass<'_>) -> Option<Range> {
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
            lines.push(Line(quotient(&-b, &a), quotient(&d, &a)));
            Some(())
        }
    };
    for row in rows {
        let b = q(row.original.b);
        let mut a = row.a.clone();
        if let Pass::Forward(span, _) = pass {
            a = difference(&a, &product(span, &b));
        }
        let bounds = row.original.bounds;
        let bound = |d, lower| {
            let value = q(d);
            if let Pass::Backward(_, _, Some(gap)) = &pass
                && lower == (a > Q::zero())
            {
                return value + &a * gap;
            }
            value
        };
        if bounds.upper.is_finite() {
            plane(a.clone(), b.clone(), bound(bounds.upper, false))?;
        }
        if bounds.lower.is_finite() {
            let lower = bound(bounds.lower, true);
            plane(-a, -b, -lower)?;
        }
    }
    if let Pass::Backward(span, other, _) | Pass::Forward(span, other) = pass {
        let a = if matches!(pass, Pass::Forward(..)) {
            -span
        } else {
            span.clone()
        };
        plane(-&a, q(-1.), -&other.lo)?;
        if let Some(hi) = &other.hi {
            plane(a, q(1.), hi.clone())?;
        }
    }
    eliminate(Envelope { lower, upper }, &mut range).ok()?;
    Some(range)
}

pub(crate) fn round_outward(value: &mut Q, upper: bool) -> Result<(), Error> {
    if value.is_zero() {
        *value = Q::zero();
        return Ok(());
    }
    const EXACT_BITS: u64 = 256;
    const FRACTION_BITS: i64 = 192;
    if value.numer().bits().max(value.denom().bits()) <= EXACT_BITS {
        return Ok(());
    }
    let exponent = value.numer().bits() as i64 - value.denom().bits() as i64;
    if !(-1100..=1024).contains(&exponent) {
        return Err(Error::Numerical);
    }
    let shift = FRACTION_BITS - exponent;
    let negative = value.numer() < Q::zero().numer();
    let mut n = value.numer().magnitude() << shift.max(0) as usize;
    let d = value.denom().magnitude() << (-shift).max(0) as usize;
    if upper != negative {
        n += &d - 1u32;
    }
    *value = Q::new(
        ((n / d) << (-shift).max(0) as usize).into(),
        Q::one().to_integer() << shift.max(0) as usize,
    );
    if negative {
        *value = -value.clone();
    }
    Ok(())
}

impl Range {
    fn bounded(mut self) -> Result<Self, Error> {
        round_outward(&mut self.lo, false)?;
        if let Some(h) = &mut self.hi {
            round_outward(h, true)?;
        }
        Ok(self)
    }
    fn inward(&self) -> Result<Self, Error> {
        let lo = export_witness(&self.lo)?;
        let lo = if q(lo) < self.lo {
            q(finite(lo.next_up())?)
        } else {
            q(lo)
        };
        let hi = self
            .hi
            .as_ref()
            .map(|h| {
                let x = export_witness(h)?;
                Ok(if q(x) > *h { q(x.next_down()) } else { q(x) })
            })
            .transpose()?;
        if hi.as_ref().is_some_and(|v| v < &lo) {
            return Err(Error::Numerical);
        }
        Ok(Self { lo, hi })
    }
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

fn export_sets(sets: &[Option<Range>]) -> Result<Vec<Option<Interval>>, Error> {
    sets.iter()
        .map(|s| s.as_ref().map(Range::export).transpose())
        .collect()
}

pub(crate) fn valid(rows: &[Row], x: &Q, acc: &Q, exported: &Q) -> bool {
    rows.iter().all(|r| valid_row(r, x, acc, exported))
}

fn valid_row(r: &Row, x: &Q, acc: &Q, exported: &Q) -> bool {
    let b = product(&q(r.b), x);
    let a = q(r.a);
    [acc, exported].iter().all(|&v| {
        let z = difference(&b, &-product(&a, v));
        (!r.bounds.lower.is_finite() || !compare(&z, &q(r.bounds.lower)).is_lt())
            && (!r.bounds.upper.is_finite() || !compare(&z, &q(r.bounds.upper)).is_gt())
    })
}

impl Grid {
    pub fn reachability(&self, start: Interval, end: Interval) -> Result<Reachability, Error> {
        let mut stages = Vec::with_capacity(self.fixed.len());
        for (i, fixed) in self.fixed.iter().enumerate() {
            let mut rows = Vec::new();
            if let Some(x) = fixed {
                rows.push(StageRow::left(Row::new(0., 1., Bounds::new(*x, *x)?)?));
            }
            if let Some(stage) = self.stages.get(i) {
                for adjacent in stage {
                    let mut row = StageRow::left(adjacent.row);
                    if matches!(adjacent.at, Endpoint::Right) {
                        row.right = true;
                        row.a += q(self.spans[i]) * q(adjacent.row.b);
                    }
                    rows.push(row);
                }
            }
            stages.push(rows);
        }
        Chain {
            spans: &self.spans,
            stages,
        }
        .solve(start, end, None)
    }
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
        let stages = self
            .stages
            .iter()
            .map(|rows| rows.iter().copied().map(StageRow::left).collect())
            .collect();
        Chain {
            spans: &self.spans,
            stages,
        }
        .solve(start, end, extrema)
    }
}

fn near_greedy(state: &Q, upper: &Q, relative_budget: f64) -> Result<(), Error> {
    if state < upper && upper - state > upper * q(relative_budget) {
        return Err(Error::Numerical);
    }
    Ok(())
}

impl Chain<'_> {
    fn solve(
        &self,
        start: Interval,
        end: Interval,
        extrema: Option<&mut Vec<(Q, Q)>>,
    ) -> Result<Reachability, Error> {
        Interval::new(start.lo, start.hi)?;
        Interval::new(end.lo, end.hi)?;
        match self.project_chain(start, end, extrema) {
            Err(Error::Numerical) => Ok(Reachability {
                status: Status::UnresolvedPredicate,
                unresolved_predicates: 1,
                feasible: vec![None; self.stages.len()],
                controllable: vec![None; self.stages.len()],
                reachable: vec![None; self.stages.len()],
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

    fn project_chain(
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
            .map(|rows| extrema(rows, Range::node(None), Pass::Local))
            .collect();
        let mut k = vec![None; n + 1];
        let mut l = vec![None; n + 1];
        k[n] = feasible[n].as_ref().and_then(|r| r.intersect(end));
        l[0] = feasible[0].as_ref().and_then(|r| r.intersect(start));
        for i in (0..n).rev() {
            k[i] = k[i + 1]
                .as_ref()
                .and_then(|next| {
                    extrema(
                        &self.stages[i],
                        Range::node(None),
                        Pass::Backward(&spans[i], next, None),
                    )
                })
                .map(Range::bounded)
                .transpose()?;
        }
        for i in 0..n {
            l[i + 1] = l[i]
                .as_ref()
                .and_then(|prev| {
                    extrema(
                        &self.stages[i],
                        feasible[i + 1].clone()?,
                        Pass::Forward(&spans[i], prev),
                    )
                })
                .map(Range::bounded)
                .transpose()?;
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
        let Some(_) = k[0].as_ref().and_then(|r| r.intersect(start)) else {
            return Ok(result);
        };
        let mut gap = None;
        for attempt in 0..2 {
            if self
                .rollout(start, &spans, &k, &mut result, &l, &mut gap)
                .is_ok()
                && (attempt == 0 || result.status == Status::Ok)
            {
                break;
            }

            result.status = Status::UnresolvedPredicate;
            result.greedy_stop_stage = None;
            result.active_ties = false;
            result.x.clear();
            result.u.clear();
            if gap.is_none() {
                break;
            }
        }
        if result.status == Status::UnresolvedPredicate {
            result.unresolved_predicates = 1;
        }
        if result.status != Status::Ok {
            return Ok(result);
        }
        if let Some(profiles) = profiles {
            for (back, forward) in k.into_iter().zip(l) {
                let (Some(b), Some(f)) = (back, forward) else {
                    return Err(Error::Numerical);
                };
                let fast = match (b.hi, f.hi) {
                    (Some(x), Some(y)) => x.min(y),
                    (x, y) => x.or(y).ok_or(Error::Numerical)?,
                };
                profiles.push((fast.reduced(), b.lo.max(f.lo).reduced()));
            }
        }
        Ok(result)
    }

    fn rollout(
        &self,
        start: Interval,
        spans: &[Q],
        k: &[Option<Range>],
        result: &mut Reachability,
        l: &[Option<Range>],
        gap: &mut Option<(usize, Q)>,
    ) -> Result<(), Error> {
        let n = self.spans.len();
        let retry = gap.is_some();
        let mut inner = vec![Range::node(None); n + 1];
        for i in (0..=n).rev() {
            let back = if i == n {
                k[n].clone().ok_or(Error::Numerical)?
            } else {
                extrema(
                    &self.stages[i],
                    Range::node(None),
                    Pass::Backward(
                        &spans[i],
                        &inner[i + 1],
                        gap.as_ref()
                            .filter(|(index, _)| *index == i)
                            .map(|(_, v)| v.clone()),
                    ),
                )
                .ok_or(Error::Numerical)?
            };
            inner[i] = back.inward()?;
        }
        let initial = inner[0].intersect(start).ok_or(Error::Numerical)?;
        let Some(mut x) = initial.hi else {
            result.status = Status::Unbounded;
            result.greedy_stop_stage = Some(0);
            return Ok(());
        };
        let mut ceiling = k[0]
            .as_ref()
            .and_then(|r| r.intersect(start))
            .and_then(|r| r.hi)
            .ok_or(Error::Numerical)?;
        const RETRY_RELATIVE_BUDGET: f64 = 1. / (1_u64 << 40) as f64;
        if retry {
            near_greedy(&x, &ceiling, f64::EPSILON)?;
        }
        result.x.push(export_witness(&x)?);
        let mut seconds = 0.;
        let mut monotone = true;
        for (i, span) in spans.iter().enumerate() {
            let mut best = inner[i + 1].hi.clone();
            let mut unrestricted = if retry {
                k[i + 1].as_ref().and_then(|r| r.hi.clone())
            } else {
                None
            };
            let mut tied = false;
            let mut next_ceiling = unrestricted.clone();
            for row in &self.stages[i] {
                let d = if row.a > Q::zero() {
                    row.original.bounds.upper
                } else {
                    row.original.bounds.lower
                };
                if row.a.is_zero() || !d.is_finite() {
                    continue;
                }
                let a = row.a.clone();
                let b = q(row.original.b);
                let successor = |v: &Q| {
                    difference(
                        v,
                        &product(span, &quotient(&difference(&product(&b, v), &q(d)), &a)),
                    )
                };
                let y = successor(&x);
                let decreasing = compare(&quotient(&product(span, &b), &a), &q(1.)).is_gt();
                monotone &= !decreasing;
                if retry || decreasing {
                    let limit = successor(&ceiling);
                    if next_ceiling
                        .as_ref()
                        .is_none_or(|v| compare(&limit, v).is_lt())
                    {
                        next_ceiling = Some(limit);
                    }
                }
                if retry && unrestricted.as_ref().is_none_or(|v| compare(&y, v).is_lt()) {
                    unrestricted = Some(y.clone());
                }
                if best.as_ref().is_none_or(|v| compare(&y, v).is_lt()) {
                    best = Some(y);
                    tied = false;
                } else if best.as_ref().is_some_and(|v| compare(&y, v).is_eq()) {
                    tied = true;
                }
            }
            result.active_ties |= tied;
            let Some(y) = best else {
                result.status = Status::Unbounded;
                result.greedy_stop_stage = Some(i);
                return Ok(());
            };
            let mut target = &y;
            if !retry
                && let Some(limit) = &next_ceiling
                && limit >= &inner[i + 1].lo
                && limit < &y
            {
                target = limit;
            }
            let nearest = export_witness(target)?;
            let next = if q(nearest) > *target {
                nearest.next_down()
            } else {
                nearest
            };
            let state = q(next);
            if retry {
                near_greedy(
                    &state,
                    &unrestricted.ok_or(Error::Numerical)?,
                    RETRY_RELATIVE_BUDGET,
                )?;
            }
            if state < inner[i + 1].lo {
                return Err(Error::Numerical);
            }
            if x.is_zero() && state.is_zero() {
                result.status = Status::GreedyStop;
                result.greedy_stop_stage = Some(i);
                return Ok(());
            }
            let acc = quotient(&difference(&state, &x), span);
            let u = export_witness(&acc)?;
            let greedy = if state == x && next == nearest && *target != state {
                export_witness(&quotient(&difference(target, &x), span)).unwrap_or(u)
            } else {
                u
            };
            ceiling = if retry {
                next_ceiling.ok_or(Error::Numerical)?
            } else {
                target.clone()
            };
            round_outward(&mut ceiling, true)?;
            if retry {
                near_greedy(&state, &ceiling, RETRY_RELATIVE_BUDGET)?;
            }
            let u = [greedy, u, u.next_down(), u.next_up()]
                .into_iter()
                .find(|v| {
                    v.is_finite()
                        && self.stages[i].iter().all(|r| {
                            valid_row(&r.original, if r.right { &state } else { &x }, &acc, &q(*v))
                        })
                })
                .ok_or_else(|| {
                    *gap = Some((i, q(next - next.next_down()) / span));
                    Error::Numerical
                })?;
            let time = segment_seconds(self.spans[i], result.x[i], next)?;
            seconds = finite(seconds + time)?;
            result.x.push(next);
            result.u.push(u);
            x = state;
        }
        if !self.stages[n]
            .iter()
            .all(|r| valid_row(&r.original, &x, &Q::zero(), &Q::zero()))
        {
            return Err(Error::Numerical);
        }
        if retry && monotone {
            for (i, &value) in result.x.iter().enumerate() {
                let upper = k[i]
                    .as_ref()
                    .and_then(|r| r.hi.as_ref())
                    .into_iter()
                    .chain(l[i].as_ref().and_then(|r| r.hi.as_ref()))
                    .min()
                    .ok_or(Error::Numerical)?;
                near_greedy(&q(value), upper, (i + 1) as f64 * f64::EPSILON)?;
            }
        }
        result.status = Status::Ok;
        result.monotone_successor = monotone;
        result.seconds = Some(seconds);
        Ok(())
    }
}

#[cfg(test)]
mod reach_tests {
    use super::*;
    const ZERO: Interval = Interval { lo: 0., hi: 0. };

    #[test]
    fn long_rational_chain_is_enclosed() {
        for sign in [-1., 1.] {
            let mut exact = q(sign);
            let mut lo = exact.clone();
            let mut hi = exact.clone();
            for _ in 0..160 {
                exact = (exact + q(sign)) / q(7.);
                lo = (lo + q(sign)) / q(7.);
                hi = (hi + q(sign)) / q(7.);
                round_outward(&mut lo, false).unwrap();
                round_outward(&mut hi, true).unwrap();
                assert!(lo <= exact && exact <= hi);
                assert!(lo.denom().bits().max(hi.denom().bits()) <= 256);
            }
            assert!(lo < hi);
        }
    }

    #[test]
    fn representable_export_checks_both_accelerations() {
        let mut g = ReachGrid::new(&[0., 0.5, 1.]).unwrap();
        g.add(0, 10., 0., 0., 1.).unwrap();
        let r = g.reachability(ZERO, ZERO).unwrap();
        assert_eq!(r.status, Status::Ok);
        assert_eq!(r.x[1], 0.1_f64.next_down());
        assert_eq!(r.u[0], r.x[1]);
        g.add(0, 10., 0., 1., 1.).unwrap();
        let r = g.reachability(ZERO, ZERO).unwrap();
        assert_eq!(r.status, Status::UnresolvedPredicate);
        assert!(r.controllable[0].is_some() && r.x.is_empty());
    }

    #[test]
    fn vertex_between_floats_allows_an_interior_predecessor() {
        let mut g = ReachGrid::new(&[0., 0.5]).unwrap();
        g.add(0, 3., 3., f64::NEG_INFINITY, 1.).unwrap();
        g.add(0, 3., 0., -2., f64::INFINITY).unwrap();
        let unit = Interval::new(0., 1.).unwrap();
        let r = g.reachability(unit, unit).unwrap();
        assert_eq!(r.status, Status::Ok);
        assert_eq!(r.controllable[0].unwrap().hi, 1.);
        assert!(r.x[0] < 1. && r.x[0] >= 1f64.next_down().next_down());
        for u in [q(r.u[0]), q(r.x[1]) - q(r.x[0])] {
            assert!(q(3.) * (&u + q(r.x[0])) <= q(1.));
            assert!(q(3.) * u >= q(-2.));
        }
    }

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
        assert_eq!(g.add(0, 0., 0., 1., 1.), Err(Error::Infeasible));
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
