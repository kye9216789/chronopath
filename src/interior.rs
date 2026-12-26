//! Phase I on a chain. Strictness is relative to prescribed nodes.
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
    /// Smallest free positivity or physical slack. None for constant problems.
    pub min_slack: Option<f64>,
}

// Only adjacent free coefficients remain. Exact arithmetic is local to
// preprocessing and auditing, never propagated down the chain.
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

#[derive(Clone)]
pub(crate) struct Range {
    pub lo: Q,
    pub hi: Option<Q>,
}
impl Range {
    fn node(fixed: Option<f64>) -> Self {
        Self {
            lo: fixed.map_or_else(Q::zero, q),
            hi: fixed.map(q),
        }
    }
    fn restrict(&mut self, a: Q, b: Q) -> Result<(), PhaseFailure> {
        if a > Q::zero() {
            let upper = b / a;
            if self.hi.as_ref().is_none_or(|u| upper < *u) {
                self.hi = Some(upper)
            }
        } else if a < Q::zero() {
            self.lo = self.lo.clone().max(b / a);
        } else if b < Q::zero() {
            return Err(PhaseFailure::Infeasible);
        }
        if self.hi.as_ref().is_some_and(|u| u < &self.lo) {
            return Err(PhaseFailure::Infeasible);
        }
        Ok(())
    }
    // Rounding the propagated endpoint outwards can only enlarge the closure.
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

// Eliminate the neighboring coordinate using all lower/upper line pairs.
// Equal parallel lines force a boundary even if the projected interval is wide.
fn project(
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
    let mut tight = false;
    for r in rows {
        let (a, b) = (&r.c[side], &r.c[1 - side]);
        if b.is_zero() {
            here.restrict(a.clone(), r.hi.clone())?;
            here.restrict(-a, -&r.lo)?;
        } else {
            let slope = -a / b;
            let (l, h) = if b > &Q::zero() {
                (&r.lo, &r.hi)
            } else {
                (&r.hi, &r.lo)
            };
            lower.push((slope.clone(), l / b));
            upper.push((slope, h / b));
        }
    }
    for (i, (m, c)) in lower.iter().enumerate() {
        for (j, (n, d)) in upper.iter().enumerate() {
            // Only the first pair can be two fixed interval endpoints.
            if (i != 0 || j != 0 || neighbor.hi.is_none()) && m == n && c == d {
                tight = true;
            }
            here.restrict(m - n, d - c)?;
        }
    }
    Ok(tight)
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
            // A closed witness plus a forced equality proves empty interior.
            // Without a witness, rounded enclosures alone are insufficient.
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

    // Substitution can remove a constant whose rounded acceleration
    // no longer cancels the state term. Replay even those original rows.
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
            // A signed identity has no multiplication or addition error.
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
    pub(crate) fn fast_phase_one(&self) -> Option<(Interior, Vec<f64>)> {
        let mut left: Vec<_> = self.fixed.iter().copied().map(Projection::node).collect();
        let free = self.fixed.iter().filter(|x| x.is_none()).count();
        let mut m = free;
        for (i, rows) in self.stages.iter().enumerate().rev() {
            let neighbor = left[i + 1];
            for &row in rows {
                let c = row.fast_coefficients(self.spans[i])?;
                if (0..2).all(|k| self.fixed[i + k].is_some() || c[k] == 0.) {
                    return None;
                }
                m += 2;
                left[i].restrict(neighbor, row, self.spans[i], 0)?;
            }
        }
        let mut x = vec![left[0].midpoint()];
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
                y.restrict(Projection::node(Some(x[i])), row, self.spans[i], 1)?;
            }
            right = next;
            let v = y.midpoint();
            x.push(v);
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
                for slack in [value - b.lower, b.upper - value] {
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
}
