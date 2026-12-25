//! Backward projection by pairwise elimination, then greedy forward selection.
use crate::{
    Error, finite,
    grid::{Adjacent, Grid},
};

#[derive(Debug, Clone, Copy)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}
impl Interval {
    fn node(fixed: Option<f64>) -> Self {
        fixed.map_or(
            Self {
                lo: 0.,
                hi: f64::INFINITY,
            },
            |x| Self { lo: x, hi: x },
        )
    }
    // Intersect with c*x <= d. Zero inertia needs no division.
    fn restrict(&mut self, c: f64, d: f64) -> Result<(), Error> {
        finite(c)?;
        finite(d)?;
        if c > 0. {
            self.hi = self.hi.min(finite(d / c)?);
        } else if c < 0. {
            self.lo = self.lo.max(finite(d / c)?);
        } else if d < 0. {
            return Err(Error::Infeasible);
        }
        if self.lo > self.hi {
            return Err(Error::Infeasible);
        }
        Ok(())
    }
}

fn project(rows: &[Adjacent], fixed: Option<f64>, next: Interval) -> Result<Interval, Error> {
    let mut x = Interval::node(fixed);
    let mut lower = vec![(0., next.lo)];
    let mut upper = Vec::new();
    if next.hi.is_finite() {
        upper.push((0., next.hi));
    }
    for row in rows {
        let (a, b) = row.coefficients()?;
        let bounds = row.bounds();
        if b == 0. {
            x.restrict(a, bounds.upper)?;
            x.restrict(-a, -bounds.lower)?;
        } else {
            let slope = finite(-a / b)?;
            let l = finite(bounds.lower / b)?;
            let r = finite(bounds.upper / b)?;
            lower.push((slope, l.min(r)));
            upper.push((slope, l.max(r)));
        }
    }
    // Existence of y is equivalent to every lower line lying below
    // every upper line at x, including the next controllable interval.
    for &(m, c) in &lower {
        for &(n, d) in &upper {
            x.restrict(m - n, d - c)?;
        }
    }
    Ok(x)
}

#[derive(Debug)]
pub struct Profile {
    pub controllable: Vec<Interval>,
    pub x: Vec<f64>,
    pub u: Vec<f64>,
    pub seconds: f64,
}

impl Grid {
    /// Prescribe final squared speed. The start can be left free for projection.
    pub fn controllable(&self) -> Result<Vec<Interval>, Error> {
        if self.fixed.last() == Some(&None) {
            return Err(Error::InvalidInput);
        }
        let mut k: Vec<_> = self.fixed.iter().copied().map(Interval::node).collect();
        for i in (0..self.stages.len()).rev() {
            k[i] = project(&self.stages[i], self.fixed[i], k[i + 1])?;
        }
        Ok(k)
    }

    /// Start is a squared speed. Unbounded forward maxima are unsupported.
    pub fn solve(&self, start: f64) -> Result<Profile, Error> {
        if !start.is_finite() || start < 0. {
            return Err(Error::InvalidInput);
        }
        let k = self.controllable()?;
        if start < k[0].lo || start > k[0].hi {
            return Err(Error::Infeasible);
        }
        let mut x = vec![start];
        let mut u = Vec::new();
        let mut seconds = 0.;
        for (i, rows) in self.stages.iter().enumerate() {
            // Viability already provides the lower inequalities. Rebuilding
            // their intersection can invert a singleton by one ulp. Select
            // the smallest upper bound, then check both sides in physical units.
            let mut upper = k[i + 1].hi;
            for row in rows {
                let (a, b) = row.coefficients()?;
                let bounds = row.bounds();
                if b != 0. {
                    let limit = if b > 0. { bounds.upper } else { bounds.lower };
                    upper = upper.min(finite((-a).mul_add(x[i], limit) / b)?);
                }
            }
            let next = finite(upper.max(k[i + 1].lo))?;
            if x[i] == 0. && next == 0. {
                return Err(Error::GreedyStop);
            }
            let acceleration = finite((next - x[i]) / self.spans[i])?;
            for row in rows {
                let value = row.value(x[i], next)?;
                let bounds = row.bounds();
                let limit = value.clamp(bounds.lower, bounds.upper);
                let scale = value.abs().max(limit.abs());
                if (value - bounds.upper).max(bounds.lower - value) > 128. * f64::EPSILON * scale {
                    return Err(Error::Numerical);
                }
            }
            let time = self.spans[i] / (x[i].sqrt() + next.sqrt());
            if !time.is_normal() {
                return Err(Error::Numerical);
            }
            seconds = finite(seconds + time)?;
            x.push(next);
            u.push(acceleration);
        }
        Ok(Profile {
            controllable: k,
            x,
            u,
            seconds,
        })
    }
}
