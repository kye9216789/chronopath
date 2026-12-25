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
        let mut stages = Vec::new();
        let mut m = grid.fixed.iter().filter(|x| x.is_none()).count();
        for (i, rows) in grid.stages.iter().enumerate() {
            let mut active = Vec::new();
            for &row in rows {
                let slope = q(row.row.a) / q(grid.spans[i]);
                let mut c = [-&slope, slope];
                c[match row.at {
                    Endpoint::Left => 0,
                    Endpoint::Right => 1,
                }] += q(row.row.b);
                let mut offset = Q::zero();
                for (k, a) in c.iter_mut().enumerate() {
                    if let Some(x) = grid.fixed[i + k] {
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
                    continue;
                }
                active.push(Strip { row, c, lo, hi });
                m += 2;
            }
            stages.push(active);
        }
        Ok(Self { grid, stages, m })
    }

    pub fn ranges(&self, side: usize) -> Result<(Vec<Range>, bool, bool), PhaseFailure> {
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
        Ok(Interior {
            x,
            inequalities: self.m,
            min_slack: min.is_finite().then_some(min),
        })
    }
}

impl Grid {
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
