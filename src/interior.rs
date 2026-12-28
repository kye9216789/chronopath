use crate::grid::{Adjacent, Endpoint, Grid, q};
use num_rational::BigRational as Q;
use num_traits::{ToPrimitive, Zero};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseFailure {
    Infeasible,
    BoundaryOnly,
    Unresolved,
}

#[derive(Debug, Clone)]
pub struct Interior {
    pub x: Vec<f64>,
    pub inequalities: usize,
    pub min_slack: Option<f64>,
}

#[derive(Clone)]
pub(crate) struct Strip {
    pub row: Adjacent,
    pub c: [Q; 2],
    pub lo: Q,
    pub hi: Q,
}
impl Strip {
    pub fn value(&self, x: &[f64]) -> Q {
        &self.c[0] * q(x[0]) + &self.c[1] * q(x[1])
    }
}

pub(crate) struct Problem<'a> {
    pub grid: &'a Grid,
    pub stages: Vec<Vec<Strip>>,
    pub m: usize,
}

pub(crate) fn number(value: &Q) -> Result<f64, PhaseFailure> {
    let v = value.to_f64().ok_or(PhaseFailure::Unresolved)?;
    if !v.is_finite() || (!value.is_zero() && !v.is_normal()) {
        return Err(PhaseFailure::Unresolved);
    }
    Ok(v)
}

pub(crate) struct Empty;

impl From<Empty> for PhaseFailure {
    fn from(_: Empty) -> Self {
        Self::Infeasible
    }
}

#[derive(Clone)]
pub(crate) struct Range {
    pub lo: Q,
    pub hi: Option<Q>,
}
impl Range {
    pub(crate) fn node(fixed: Option<f64>) -> Self {
        Self {
            lo: fixed.map_or_else(Q::zero, q),
            hi: fixed.map(q),
        }
    }
    pub(crate) fn restrict(&mut self, a: Q, b: Q) -> Result<(), Empty> {
        if a > Q::zero() {
            let upper = quotient(&b, &a);
            if self.hi.as_ref().is_none_or(|u| before(&upper, u)) {
                self.hi = Some(upper)
            }
        } else if a < Q::zero() {
            let lower = quotient(&b, &a);
            if before(&self.lo, &lower) {
                self.lo = lower;
            }
        } else if b < Q::zero() {
            return Err(Empty);
        }
        if self.hi.as_ref().is_some_and(|u| before(u, &self.lo)) {
            return Err(Empty);
        }
        Ok(())
    }
    fn outward(&mut self, rounded: &mut bool) -> Result<(), PhaseFailure> {
        let mut l = number(&self.lo)?;
        if q(l) != self.lo {
            *rounded = true;
            if q(l) > self.lo {
                l = l.next_down();
            }
        }
        self.lo = q(l);
        if let Some(v) = &mut self.hi {
            let mut h = number(v)?;
            if q(h) != *v {
                *rounded = true;
                if q(h) < *v {
                    h = h.next_up();
                }
            }
            if !h.is_finite() {
                return Err(PhaseFailure::Unresolved);
            }
            *v = q(h);
        }
        Ok(())
    }
    fn midpoint(&self) -> Result<f64, PhaseFailure> {
        let v = match &self.hi {
            Some(hi) => (&self.lo + hi) / q(2.),
            None => &self.lo + self.lo.clone().max(q(1.)),
        };
        number(&v)
    }
}

pub(crate) struct Line(pub Q, pub Q);

#[derive(Default)]
pub(crate) struct Envelope {
    pub lower: Vec<Line>,
    pub upper: Vec<Line>,
}

impl Envelope {
    pub fn band(&mut self, slope: Q, lo: Q, hi: Q) {
        self.lower.push(Line(slope.clone(), lo));
        self.upper.push(Line(slope, hi));
    }
}

struct Segment<'a> {
    line: &'a Line,
    start: Option<Q>,
}

pub(crate) fn difference(a: &Q, b: &Q) -> Q {
    if a.denom() == b.denom() {
        return Q::new_raw(a.numer() - b.numer(), a.denom().clone());
    }
    Q::new_raw(
        a.numer() * b.denom() - b.numer() * a.denom(),
        a.denom() * b.denom(),
    )
}

pub(crate) fn quotient(a: &Q, b: &Q) -> Q {
    let (n, d) = (a.numer() * b.denom(), a.denom() * b.numer());
    if d < Zero::zero() {
        Q::new_raw(-n, -d)
    } else {
        Q::new_raw(n, d)
    }
}

fn crossing(left: &Line, right: &Line) -> Q {
    quotient(
        &difference(&left.1, &right.1),
        &difference(&right.0, &left.0),
    )
}

pub(crate) fn compare(a: &Q, b: &Q) -> std::cmp::Ordering {
    (a.numer() * b.denom()).cmp(&(b.numer() * a.denom()))
}

fn before(a: &Q, b: &Q) -> bool {
    compare(a, b).is_lt()
}

fn envelope<'a>(lines: impl Iterator<Item = &'a Line>) -> Vec<Segment<'a>> {
    let mut hull: Vec<Segment<'a>> = Vec::new();
    for line in lines {
        let start = loop {
            let Some(last) = hull.last() else { break None };
            let t = crossing(last.line, line);
            if last.start.as_ref().is_none_or(|s| before(s, &t)) {
                break Some(t);
            }
            hull.pop();
        };
        hull.push(Segment { line, start });
    }
    hull
}

pub(crate) fn eliminate(mut lines: Envelope, here: &mut Range) -> Result<bool, Empty> {
    if lines.lower.is_empty() || lines.upper.is_empty() {
        return Ok(false);
    }
    lines
        .lower
        .sort_unstable_by(|a, b| compare(&a.0, &b.0).then_with(|| compare(&b.1, &a.1)));
    lines
        .upper
        .sort_unstable_by(|a, b| compare(&a.0, &b.0).then_with(|| compare(&a.1, &b.1)));
    let unique = |a: &mut Line, b: &mut Line| compare(&a.0, &b.0).is_eq();
    lines.lower.dedup_by(unique);
    lines.upper.dedup_by(unique);
    let lows = lines.lower.iter();
    let highs = lines.upper.iter();
    let mut tight = false;
    let mut j = 0;
    for low in &lines.lower {
        while j < lines.upper.len() && before(&lines.upper[j].0, &low.0) {
            j += 1;
        }
        if let Some(high) = lines.upper.get(j).filter(|h| compare(&h.0, &low.0).is_eq()) {
            if before(&high.1, &low.1) {
                return Err(Empty);
            }
            tight |= compare(&low.1, &high.1).is_eq();
        }
    }
    let bottom = envelope(lows);
    let top = envelope(highs.rev());
    let (mut i, mut j) = (0, 0);
    loop {
        let Line(m, c) = bottom[i].line;
        let Line(n, d) = top[j].line;
        here.restrict(difference(m, n), difference(d, c))?;
        match (bottom.get(i + 1), top.get(j + 1)) {
            (None, None) => break,
            (Some(_), None) => i += 1,
            (None, Some(_)) => j += 1,
            (Some(l), Some(u)) => {
                if before(l.start.as_ref().unwrap(), u.start.as_ref().unwrap()) {
                    i += 1;
                } else {
                    j += 1;
                }
            }
        }
    }
    Ok(tight)
}

fn project(
    here: &mut Range,
    neighbor: &Range,
    rows: &[Strip],
    side: usize,
) -> Result<bool, PhaseFailure> {
    let mut lines = Envelope::default();
    let fixed = neighbor.hi.as_ref() == Some(&neighbor.lo);
    let mut touches_fixed = false;
    for r in rows {
        let (a, b) = (&r.c[side], &r.c[1 - side]);
        if b.is_zero() {
            here.restrict(a.clone(), r.hi.clone())?;
            here.restrict(-a, -&r.lo)?;
        } else {
            if fixed && a.is_zero() {
                let value = b * &neighbor.lo;
                touches_fixed |= value == r.lo || value == r.hi;
            }
            let slope = -a / b;
            let (l, h) = if b > &Q::zero() {
                (&r.lo, &r.hi)
            } else {
                (&r.hi, &r.lo)
            };
            lines.band(slope, l / b, h / b);
        }
    }
    if fixed {
        for Line(m, c) in &lines.lower {
            here.restrict(m.clone(), &neighbor.lo - c)?;
        }
        for Line(m, c) in &lines.upper {
            here.restrict(-m, c - &neighbor.lo)?;
        }
    } else {
        lines.lower.push(Line(Q::zero(), neighbor.lo.clone()));
        if let Some(hi) = &neighbor.hi {
            lines.upper.push(Line(Q::zero(), hi.clone()));
        }
    }
    let tight = eliminate(lines, here)?;
    here.lo = here.lo.reduced();
    if let Some(h) = &mut here.hi {
        *h = h.reduced();
    }
    Ok(tight || touches_fixed)
}

impl<'a> Problem<'a> {
    pub fn new(grid: &'a Grid) -> Result<Self, PhaseFailure> {
        #[cfg(test)]
        BUILDS.set(BUILDS.get() + 1);
        let mut stages = Vec::new();
        let mut m = grid.fixed.iter().filter(|x| x.is_none()).count();
        for (i, rows) in grid.stages.iter().enumerate() {
            let mut active = Vec::new();
            for &row in rows {
                if let Some(strip) = grid.exact_strip(i, row)? {
                    active.push(strip);
                    m += 2;
                }
            }
            stages.push(active);
        }
        Ok(Self { grid, stages, m })
    }

    pub fn ranges(&self, side: usize) -> Result<(Vec<Range>, bool, bool), PhaseFailure> {
        #[cfg(test)]
        if side == 0 {
            LEFT_PASSES.set(LEFT_PASSES.get() + 1)
        }
        let mut k: Vec<_> = self.grid.fixed.iter().copied().map(Range::node).collect();
        let mut rounded = false;
        let mut tight = false;
        let n = self.stages.len();
        for t in 0..n {
            let i = if side == 0 { n - 1 - t } else { t };
            let neighbor = k[i + 1 - side].clone();
            let x = &mut k[i + side];
            tight |= project(x, &neighbor, &self.stages[i], side)?;
            tight |= self.grid.fixed[i + side].is_none() && x.hi.as_ref() == Some(&x.lo);
            x.outward(&mut rounded)?;
        }
        Ok((k, tight, rounded))
    }

    pub fn seed(&self) -> Result<Interior, PhaseFailure> {
        self.seed_and_ranges().map(|(seed, _)| seed)
    }

    fn seed_and_ranges(&self) -> Result<(Interior, Vec<Range>), PhaseFailure> {
        let (k, tight, rounded) = self.ranges(0)?;
        if tight && !rounded {
            return Err(PhaseFailure::BoundaryOnly);
        }
        let mut x = vec![k[0].midpoint()?];
        for (i, rows) in self.stages.iter().enumerate() {
            let mut y = k[i + 1].clone();
            for r in rows {
                let base = &r.c[0] * q(x[i]);
                y.restrict(r.c[1].clone(), &r.hi - &base)
                    .map_err(|_| PhaseFailure::Unresolved)?;
                y.restrict(-&r.c[1], base - &r.lo)
                    .map_err(|_| PhaseFailure::Unresolved)?;
            }
            x.push(y.midpoint()?);
        }
        let mut min = f64::INFINITY;
        let mut boundary = false;
        for (i, &v) in x.iter().enumerate() {
            if self.grid.fixed[i].is_none() {
                min = min.min(v);
                boundary |= v == 0.;
            }
        }
        for (i, rows) in self.stages.iter().enumerate() {
            for r in rows {
                let value = r.value(&x[i..]);
                let slack = (&value - &r.lo).min(&r.hi - value);
                if slack < Q::zero() {
                    return Err(PhaseFailure::Unresolved);
                }
                boundary |= slack.is_zero();
                min = min.min(number(&slack)?);
                let physical = r
                    .row
                    .value(x[i], x[i + 1])
                    .map_err(|_| PhaseFailure::Unresolved)?;
                if !r.row.bounds().contains(physical) {
                    return Err(PhaseFailure::Unresolved);
                }
                if !boundary
                    && (physical == r.row.bounds().lower || physical == r.row.bounds().upper)
                {
                    return Err(PhaseFailure::Unresolved);
                }
            }
        }
        if tight || boundary {
            return Err(if tight {
                PhaseFailure::BoundaryOnly
            } else {
                PhaseFailure::Unresolved
            });
        }

        if !self.grid.physical_feasible(&x) {
            return Err(PhaseFailure::Unresolved);
        }
        Ok((
            Interior {
                x,
                inequalities: self.m,
                min_slack: min.is_finite().then_some(min),
            },
            k,
        ))
    }

    pub(crate) fn bounded_seed(&self) -> Result<Option<Interior>, PhaseFailure> {
        let (seed, left) = self.seed_and_ranges()?;
        let right = self.ranges(1)?.0;
        Ok(left
            .iter()
            .zip(right)
            .all(|(l, r)| l.hi.is_some() || r.hi.is_some())
            .then_some(seed))
    }
}

impl Grid {
    pub(crate) fn exact_strip(
        &self,
        i: usize,
        row: Adjacent,
    ) -> Result<Option<Strip>, PhaseFailure> {
        let slope = q(row.row.a) / q(self.spans[i]);
        let mut c = [-&slope, slope];
        c[match row.at {
            Endpoint::Left => 0,
            Endpoint::Right => 1,
        }] += q(row.row.b);
        let mut offset = Q::zero();
        for (k, a) in c.iter_mut().enumerate() {
            if let Some(x) = self.fixed[i + k] {
                offset += &*a * q(x);
                *a = Q::zero();
            }
        }
        let lo = q(row.bounds().lower) - &offset;
        let hi = q(row.bounds().upper) - offset;
        if c.iter().all(Q::is_zero) {
            if lo > Q::zero() || hi < Q::zero() {
                return Err(PhaseFailure::Infeasible);
            }
            return Ok(None);
        }
        Ok(Some(Strip { row, c, lo, hi }))
    }

    pub(crate) fn physical_feasible(&self, x: &[f64]) -> bool {
        self.stages.iter().enumerate().all(|(i, rows)| {
            let d = x[i + 1] - x[i];
            (d == 0. || (d / self.spans[i]).is_normal())
                && rows.iter().all(|r| {
                    r.value(x[i], x[i + 1])
                        .is_ok_and(|v| r.bounds().contains(v))
                })
        })
    }

    pub fn phase_one(&self) -> Result<Interior, PhaseFailure> {
        Problem::new(self)?.seed()
    }
}

pub(crate) const CANCELLATION_BITS: i64 = 8;

impl Adjacent {
    pub(crate) fn row_enclosure(self, l: f64, r: f64, span: f64) -> Option<(f64, f64, f64)> {
        let row = self.row;
        let state = match self.at {
            Endpoint::Left => l,
            Endpoint::Right => r,
        };
        let value = self.value(l, r).ok()?;
        let (mut lo, mut hi) = (0., 0.);
        if row.a != 0. {
            let d = r - l;
            let u0 = (d.next_down() / span).next_down();
            let u1 = (d.next_up() / span).next_up();
            let (a, b) = (row.a * u0, row.a * u1);
            lo = a.min(b).next_down();
            hi = a.max(b).next_up();
        }
        if row.a == 0. && row.b.abs() == 1. {
            (lo, hi) = (value, value);
        } else if row.b != 0. {
            let bx = row.b * state;
            lo = (lo + bx.next_down()).next_down();
            hi = (hi + bx.next_up()).next_up();
        }
        Some((value, lo, hi))
    }

    pub(crate) fn fast_coefficients(self, span: f64) -> Option<[f64; 2]> {
        let (a, b) = (self.row.a, self.row.b);
        let slope = a / span;
        if a != 0. && !slope.is_normal() {
            return None;
        }
        let mut c = [-slope, slope];
        let at = usize::from(matches!(self.at, Endpoint::Right));
        if b != 0. {
            let numerator = b.mul_add(span, if at == 0 { -a } else { a });
            let v = if a == 0. { b } else { numerator / span };
            if !v.is_normal()
                || (a != 0.
                    && (!numerator.is_normal()
                        || v.abs() <= b.abs() * 2f64.powi(-(CANCELLATION_BITS as i32))))
            {
                return None;
            }
            c[at] = v;
        }
        Some(c)
    }
}

#[derive(Clone, Copy)]
struct Projection {
    lo: f64,
    hi: f64,
    certified_upper: f64,
}
impl Projection {
    fn node(fixed: Option<f64>) -> Self {
        let hi = fixed.unwrap_or(f64::INFINITY);
        Self {
            lo: fixed.unwrap_or(0.),
            hi,
            certified_upper: hi,
        }
    }

    fn restrict(&mut self, neighbor: Self, row: Adjacent, span: f64, side: usize) -> Option<()> {
        let mut numerator = [-row.row.a, row.row.a];
        let at = usize::from(matches!(row.at, Endpoint::Right));
        numerator[at] = row.row.b.mul_add(span, numerator[at]);
        let [a, b] = [numerator[side], numerator[1 - side]];
        if !a.is_finite() || !b.is_finite() || (row.row.b != 0. && !numerator[at].is_normal()) {
            return None;
        }
        if a == 0. {
            return Some(());
        }
        let bounds = row.bounds();
        let (l, h) = if a > 0. {
            (bounds.lower, bounds.upper)
        } else {
            (bounds.upper, bounds.lower)
        };
        let (near, far) = if b == 0. {
            (0., 0.)
        } else if b.is_sign_positive() == a.is_sign_positive() {
            (neighbor.hi, neighbor.lo)
        } else {
            (neighbor.lo, neighbor.hi)
        };
        self.lo = self.lo.max((-b).mul_add(near, l * span) / a);
        self.hi = self.hi.min((-b).mul_add(far, h * span) / a);
        let denominator = a.abs().next_down();
        if !denominator.is_normal() || denominator <= 0. {
            return None;
        }
        let offset = if b == 0. {
            0.
        } else {
            (b.abs().next_up() * neighbor.certified_upper).next_up()
        };
        let limit = (l.abs().max(h.abs()) * span).next_up();
        let bound = ((limit + offset).next_up() / denominator).next_up();
        self.certified_upper = self.certified_upper.min(bound);
        (self.lo <= self.hi).then_some(())
    }

    fn midpoint(self) -> f64 {
        if self.hi.is_finite() {
            (self.lo + self.hi) * 0.5
        } else {
            self.lo + self.lo.max(1.)
        }
    }
}

impl Grid {
    fn constant_row(&self, i: usize, row: Adjacent) -> bool {
        if row.row.a == 0. {
            let at = usize::from(matches!(row.at, Endpoint::Right));
            row.row.b == 0. || self.fixed[i + at].is_some()
        } else {
            self.fixed[i].is_some() && self.fixed[i + 1].is_some()
        }
    }

    fn verify_endpoint(
        &self,
        i: usize,
        side: usize,
        support: Option<usize>,
        value: &Q,
        other: f64,
    ) -> Option<()> {
        let mut bracket = Range {
            lo: value.clone(),
            hi: Some(value.clone()),
        };
        bracket.outward(&mut false).ok()?;
        let ends = [
            number(&bracket.lo).ok()?,
            number(bracket.hi.as_ref()?).ok()?,
        ];
        for (j, &row) in self.stages[i].iter().enumerate() {
            if Some(j) == support {
                continue;
            }
            let bounds = row.bounds();
            for end in ends {
                let (l, r) = if side == 0 {
                    (end, other)
                } else {
                    (other, end)
                };
                let (_, lo, hi) = row.row_enclosure(l, r, self.spans[i])?;
                if !(lo >= bounds.lower && hi <= bounds.upper) {
                    let strip = self.exact_strip(i, row).ok()?;
                    if let Some(strip) = strip {
                        let v = &strip.c[side] * value + &strip.c[1 - side] * q(other);
                        if v < strip.lo || v > strip.hi {
                            return None;
                        }
                    }
                    break;
                }
            }
        }
        Some(())
    }

    fn supported_range(
        &self,
        i: usize,
        side: usize,
        domain: Projection,
        neighbor: Projection,
    ) -> Option<Range> {
        let span = self.spans[i];
        let rows = &self.stages[i];
        let mut range = domain;
        let mut supports = [None; 2];
        for (j, &row) in rows.iter().enumerate() {
            let prev = range;
            range.restrict(neighbor, row, span, side)?;
            if range.lo > prev.lo {
                supports[0] = Some(j);
            }
            if range.hi < prev.hi {
                supports[1] = Some(j);
            }
        }
        let endpoint = |upper: bool| -> Option<Q> {
            let support = supports[usize::from(upper)];
            let mut other = neighbor.lo;
            let mut selectable = neighbor.lo < neighbor.hi;
            let value = if let Some(j) = support {
                let row = rows[j];
                let strip = self.exact_strip(i, row).ok()??;
                let a = &strip.c[side];
                let b = &strip.c[1 - side];
                if a.is_zero() {
                    return None;
                }
                selectable &= b.is_zero();
                if !b.is_zero() && ((a > &Q::zero()) == (b > &Q::zero())) != upper {
                    other = neighbor.hi;
                }
                let rhs = if (a > &Q::zero()) == upper {
                    strip.hi
                } else {
                    strip.lo
                };
                if !other.is_finite() {
                    return None;
                }
                (rhs - b * q(other)) / a
            } else {
                let limit = if upper { domain.hi } else { domain.lo };
                if !limit.is_finite() {
                    return None;
                }
                q(limit)
            };

            if value < q(domain.lo) || (domain.hi.is_finite() && value > q(domain.hi)) {
                return None;
            }
            if selectable {
                let mut feasible = neighbor;
                let fixed = Projection::node(Some(number(&value).ok()?));
                for &row in rows {
                    feasible.restrict(fixed, row, span, 1 - side)?;
                }
                other = feasible.midpoint();
                if !other.is_finite() || other < neighbor.lo || other > neighbor.hi {
                    return None;
                }
            }
            self.verify_endpoint(i, side, support, &value, other)?;
            Some(value)
        };
        let lo = endpoint(false)?;
        if range.hi.is_infinite()
            && rows.iter().all(|r| {
                r.row.a == 0.
                    && (r.row.b == 0. || usize::from(matches!(r.at, Endpoint::Right)) != side)
            })
        {
            return Some(Range { lo, hi: None });
        }
        let hi = endpoint(true)?;
        (lo <= hi).then_some(Range { lo, hi: Some(hi) })
    }

    fn supported_seed(&self) -> Option<Vec<f64>> {
        let mut left: Vec<_> = self.fixed.iter().copied().map(Projection::node).collect();
        for i in (0..self.spans.len()).rev() {
            let span = self.spans[i];
            if span.to_bits() & ((1 << 52) - 1) != 0 {
                for &row in &self.stages[i] {
                    let at = usize::from(matches!(row.at, Endpoint::Right));
                    if row.row.a != 0. && row.row.b != 0. && self.fixed[i + at].is_none() {
                        let exact = self.exact_strip(i, row).ok()??;
                        if row.fast_coefficients(span)?[at] != number(&exact.c[at]).ok()? {
                            return None;
                        }
                    }
                }
            }
            if self.fixed[i].is_some() {
                continue;
            }
            let mut range = self.supported_range(i, 0, left[i], left[i + 1])?;
            range.outward(&mut false).ok()?;
            left[i].lo = number(&range.lo).ok()?;
            left[i].hi = if let Some(hi) = range.hi {
                number(&hi).ok()?
            } else {
                f64::INFINITY
            };
        }
        let first = Range {
            lo: q(left[0].lo),
            hi: left[0].hi.is_finite().then(|| q(left[0].hi)),
        };
        let mut x = vec![first.midpoint().ok()?];
        for i in 0..self.spans.len() {
            x.push(if let Some(v) = self.fixed[i + 1] {
                v
            } else {
                self.supported_range(i, 1, left[i + 1], Projection::node(Some(x[i])))?
                    .midpoint()
                    .ok()?
            });
        }
        Some(x)
    }

    pub(crate) fn fast_phase_one(&self) -> Option<(Interior, Vec<f64>)> {
        let mut left: Vec<_> = self.fixed.iter().copied().map(Projection::node).collect();
        let free = self.fixed.iter().filter(|x| x.is_none()).count();
        let mut m = free;
        let mut has_constant = false;
        for (i, rows) in self.stages.iter().enumerate().rev() {
            let neighbor = left[i + 1];
            for &row in rows {
                row.fast_coefficients(self.spans[i])?;
                if self.constant_row(i, row) {
                    has_constant = true;
                    continue;
                }
                m += 2;
                left[i].restrict(neighbor, row, self.spans[i], 0)?;
            }
        }
        let mut x = if has_constant {
            self.supported_seed()?
        } else {
            vec![left[0].midpoint()]
        };
        let mut right = Projection::node(self.fixed[0]);
        let mut slacks = Vec::with_capacity(m);
        slacks.resize(free, 0.);
        for (i, rows) in self.stages.iter().enumerate() {
            if !left[i].certified_upper.is_finite() && !right.certified_upper.is_finite() {
                return None;
            }
            let mut y = left[i + 1];
            let mut next = Projection::node(self.fixed[i + 1]);
            for &row in rows {
                next.restrict(right, row, self.spans[i], 1)?;
                if !has_constant {
                    y.restrict(Projection::node(Some(x[i])), row, self.spans[i], 1)?;
                }
            }
            right = next;
            if !has_constant {
                x.push(y.midpoint());
            }
            let v = x[i + 1];
            let d = v - x[i];
            if d != 0. && !(d / self.spans[i]).is_normal() {
                return None;
            }
            for &row in rows {
                let (value, lo, hi) = row.row_enclosure(x[i], v, self.spans[i])?;
                let b = row.bounds();
                let margin =
                    f64::EPSILON.sqrt() * value.abs().max(b.lower.abs().min(b.upper.abs()));
                if !(lo - b.lower > margin && b.upper - hi > margin) {
                    return None;
                }
                if self.constant_row(i, row) {
                    continue;
                }
                for slack in row.compensated_slacks(x[i], v, self.spans[i])? {
                    if !slack.is_normal() || slack <= 0. {
                        return None;
                    }
                    slacks.push(slack);
                }
            }
        }
        if !left.last()?.certified_upper.is_finite() && !right.certified_upper.is_finite() {
            return None;
        }
        let mut positivity = slacks[..free].iter_mut();
        for (&v, fixed) in x.iter().zip(&self.fixed) {
            if let Some(z) = fixed {
                if v != *z || (v != 0. && !v.is_normal()) {
                    return None;
                }
            } else {
                if !v.is_normal() || v <= 0. {
                    return None;
                }
                *positivity.next()? = v;
            }
        }
        Some((
            Interior {
                x,
                inequalities: m,
                min_slack: slacks.iter().copied().reduce(f64::min),
            },
            slacks,
        ))
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static BUILDS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    pub(crate) static LEFT_PASSES: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        barrier::{Failure, Options},
        physical::{Bounds, Row},
    };

    fn band(lo: f64, hi: f64) -> Row {
        Row::new(0., 1., Bounds::new(lo, hi).unwrap()).unwrap()
    }

    #[test]
    fn exact_classification_after_declining_narrow_or_empty_intersections() {
        for (lower, upper, expected) in [
            (1.001, 1., PhaseFailure::Infeasible),
            (1., 1., PhaseFailure::BoundaryOnly),
            (1., 1f64.next_up(), PhaseFailure::Unresolved),
        ] {
            let mut grid = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
            grid.add(0, Endpoint::Right, band(lower, 2.)).unwrap();
            grid.add(1, Endpoint::Left, band(0., upper)).unwrap();
            assert!(grid.fast_phase_one().is_none());
            assert_eq!(grid.phase_one().unwrap_err(), expected);
            assert_eq!(
                grid.barrier(Options::default()).unwrap_err(),
                Failure::Phase(expected)
            );
        }
        let mut grid = Grid::new(&[0., 0.5], &[Some(0.), None]).unwrap();
        assert!(grid.fast_phase_one().is_none());
        assert_eq!(
            grid.barrier(Options::default()).unwrap_err(),
            Failure::Unbounded
        );
        grid.add(0, Endpoint::Right, band(1., 1f64.next_up().next_up()))
            .unwrap();
        assert!(grid.fast_phase_one().is_none());
        assert_eq!(
            grid.barrier(Options::default()).unwrap().x,
            grid.phase_one().unwrap().x
        );
    }

    #[test]
    fn decline_cancelled_constant_and_unrepresentable_control() {
        let mut grid = Grid::new(&[0., 0.5], &[None, Some(1.)]).unwrap();
        grid.add(0, Endpoint::Left, band(1e18, 2e18)).unwrap();
        grid.add(
            0,
            Endpoint::Left,
            Row::new(1., 1., Bounds::new(1., 1.).unwrap()).unwrap(),
        )
        .unwrap();
        assert!(grid.fast_phase_one().is_none());
        assert_eq!(grid.phase_one().unwrap_err(), PhaseFailure::Unresolved);
        let grid = Grid::new(&[0., 1.5e-307], &[Some(0.), Some(100.)]).unwrap();
        assert!(grid.fast_phase_one().is_none());
        assert_eq!(grid.phase_one().unwrap_err(), PhaseFailure::Unresolved);
    }

    #[test]
    fn count_only_active_rows_and_validate_eliminated_constants() {
        for b in [1., 1f64.next_up(), 1f64.next_down(), 0.3] {
            for upper in [0.5, 2.] {
                let mut grid = Grid::new(&[0., 0.5], &[None, Some(1.)]).unwrap();
                grid.add(
                    0,
                    Endpoint::Left,
                    Row::new(1., b, Bounds::new(0., upper).unwrap()).unwrap(),
                )
                .unwrap();
                let expected = Problem::new(&grid)
                    .map(|p| 1. / (2. * p.m as f64))
                    .map_err(Failure::Phase);
                assert_eq!(grid.budget_mu(1.), expected);
            }
        }
    }

    fn all_pairs(
        here: &mut Range,
        neighbor: &Range,
        rows: &[Strip],
        side: usize,
    ) -> Result<bool, PhaseFailure> {
        let mut lower = vec![(Q::zero(), neighbor.lo.clone())];
        let mut upper = Vec::new();
        if let Some(hi) = &neighbor.hi {
            upper.push((Q::zero(), hi.clone()));
        }
        for row in rows {
            for (a, b, c) in [
                (row.c[side].clone(), row.c[1 - side].clone(), row.hi.clone()),
                (-&row.c[side], -&row.c[1 - side], -&row.lo),
            ] {
                if b.is_zero() {
                    here.restrict(a, c)?;
                } else {
                    let lines = if b < Q::zero() {
                        &mut lower
                    } else {
                        &mut upper
                    };
                    lines.push((-a / &b, c / b));
                }
            }
        }
        let mut tight = false;
        for (i, (m, c)) in lower.iter().enumerate() {
            for (j, (n, d)) in upper.iter().enumerate() {
                tight |= (i != 0 || j != 0 || neighbor.hi.is_none()) && m == n && c == d;
                here.restrict(m - n, d - c)?;
            }
        }
        Ok(tight)
    }

    #[test]
    fn hull_matches_all_pairs() {
        let mut grid = Grid::new(&[0., 0.5], &[None, None]).unwrap();
        grid.add(0, Endpoint::Left, band(-1., 1.)).unwrap();
        let row = grid.stages[0][0];
        let strip = |a, b, l, h| Strip {
            row,
            c: [q(a), q(b)],
            lo: q(l),
            hi: q(h),
        };
        let mut seed = 34_u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) % 9) as f64 - 4.
        };
        for case in 0..2048 {
            let side = case % 2;
            let k = if case < 24 {
                [18, 21, 32, 64][case % 4]
            } else {
                5 + case % 6
            };
            let mut rows: Vec<_> = (0..k)
                .map(|_| {
                    let (a, b) = (draw(), draw());
                    let center = if case % 3 == 0 { draw() } else { a + b };
                    let width = draw().abs() + if case % 5 == 0 { 0. } else { 1. };
                    strip(a, b, center - width, center + width)
                })
                .collect();
            match case % 8 {
                0 => rows[1] = rows[0].clone(),
                1 => {
                    rows[0] = strip(1., 1., -10., 2.);
                    rows[1] = strip(1f64.next_up(), 1., 2f64.next_up(), 10.);
                }
                2 => rows[0] = strip(0., 1., 1., 1f64.next_up()),
                3 => rows[0] = strip(1., 0., 1., 1.),
                4 => rows[0] = strip(1., 1., 2., 2.),
                5 => {
                    rows[0] = strip(1., 1., 0., 1.);
                    rows[1] = strip(1., 1., 2., 3.);
                }
                6 => {
                    for (j, r) in rows.iter_mut().enumerate() {
                        *r = strip(j as f64, 1., j as f64 + 1., j as f64 + 3.);
                    }
                }
                _ => {}
            }
            let neighbor = match case % 3 {
                0 => Range::node(None),
                1 => Range::node(Some(1.)),
                _ => Range {
                    lo: q(0.5),
                    hi: Some(q(2.)),
                },
            };
            let mut expected = Range::node((case % 7 == 0).then_some(1.));
            let mut actual = expected.clone();
            let reference = all_pairs(&mut expected, &neighbor, &rows, side)
                .map(|t| (expected.lo, expected.hi, t));
            let got =
                project(&mut actual, &neighbor, &rows, side).map(|t| (actual.lo, actual.hi, t));
            assert_eq!(got, reference, "case {case}");
        }
    }

    #[test]
    fn fixed_velocity_needs_strict_enclosure_but_no_barrier_slacks() {
        for fixed in [0f64, 1.] {
            for lower in [fixed - 1., fixed, fixed.next_up()] {
                let mut grid =
                    Grid::new(&[0., 0.5, 1.], &[Some(fixed), None, Some(fixed)]).unwrap();
                grid.add(0, Endpoint::Right, band(-1., 2.)).unwrap();
                grid.add(0, Endpoint::Left, band(lower, 2.)).unwrap();
                grid.add(1, Endpoint::Right, band(lower, 2.)).unwrap();
                let fast = grid.fast_phase_one();
                assert_eq!(fast.is_some(), lower < fixed);
                if let Some((seed, slacks)) = fast {
                    assert_eq!(seed.inequalities, 3);
                    assert_eq!(slacks.len(), Problem::new(&grid).unwrap().m);
                    assert_eq!(grid.barrier(Options::default()).unwrap().inequalities, 3);
                }
            }
        }
    }

    #[test]
    fn fixed_stop_reproduces_outward_rounded_seed() {
        for k in [18, 21, 32, 64] {
            let mut grid = Grid::new(
                &[0., 0.25, 0.5, 0.75, 1.],
                &[Some(0.), None, None, None, Some(0.)],
            )
            .unwrap();
            for i in 0..4 {
                grid.add(i, Endpoint::Left, band(-1., 3.)).unwrap();
                for j in 1..k {
                    let row = Row::new(0.7 + j as f64 / 128., 0.1, Bounds::new(-1.3, 1.7).unwrap())
                        .unwrap();
                    grid.add(i, Endpoint::Left, row).unwrap();
                }
            }
            let exact = Problem::new(&grid)
                .unwrap()
                .bounded_seed()
                .unwrap()
                .unwrap();
            let (fast, slacks) = grid.fast_phase_one().unwrap();
            assert_eq!(fast.x, exact.x);
            assert_eq!(slacks.len(), exact.inequalities);
        }
    }
}
