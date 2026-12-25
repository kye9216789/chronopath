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

// Bounds on u as a function of x.
struct Line {
    slope: Q,
    intercept: Q,
}

fn project(
    rows: &[Adjacent],
    fixed: Option<f64>,
    next: &Region,
    span: &Q,
) -> Result<Region, Error> {
    let mut x = Region::node(fixed);
    let endpoint = |v: &Q| Line {
        slope: q(-1.) / span,
        intercept: v / span,
    };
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
            lower.push(Line {
                slope: slope.clone(),
                intercept: q(lo) / &a,
            });
            upper.push(Line {
                slope,
                intercept: q(hi) / a,
            });
        }
    }
    for l in &lower {
        for r in &upper {
            x.restrict(&l.slope - &r.slope, &r.intercept - &l.intercept)?;
        }
    }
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
