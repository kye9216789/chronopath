//! A posteriori time gap for the actual exported profile.
use crate::{
    barrier::{Failure, Options, Solution, audit_gradient},
    grid::{Grid, q},
    interior::Problem,
};
use num_rational::BigRational as Q;
use num_traits::{Signed, ToPrimitive, Zero};

#[derive(Debug, Clone, Copy)]
pub struct Gap {
    pub barrier: f64,
    pub finite_iteration: f64,
    pub roundoff: f64,
    pub total: f64,
}

#[derive(Debug, Clone, Copy)]
pub enum Budget {
    Met(Gap),
    /// Upper bound is too large. The actual error may be smaller.
    BoundExceeded(Gap),
    Unverified,
}

fn directed(v: Q, up: bool) -> Option<f64> {
    let f = v.to_f64()?;
    if !f.is_finite() {
        return None;
    }
    let out = if up && q(f) < v {
        f.next_up()
    } else if !up && q(f) > v {
        f.next_down()
    } else {
        f
    };
    (out.is_finite() && if up { q(out) >= v } else { q(out) <= v }).then_some(out)
}

// Tighten and independently verify the sqrt enclosure using exact squares.
fn speed(x: f64) -> Option<[Q; 2]> {
    if x == 0. {
        return Some([Q::zero(), Q::zero()]);
    }
    let s = x.sqrt();
    let l = q(s.next_down());
    let h = q(s.next_up());
    (&l * &l <= q(x) && &h * &h >= q(x)).then_some([l, h])
}

impl Problem<'_> {
    fn gap(&self, x: &[f64], mu: f64, elapsed: f64) -> Option<Gap> {
        if x.len() != self.grid.fixed.len()
            || !mu.is_normal()
            || mu <= 0.
            || !elapsed.is_finite()
            || elapsed <= 0.
            || x.iter()
                .zip(&self.grid.fixed)
                .any(|(&v, f)| !v.is_finite() || f.map_or(v <= 0., |t| v != t))
        {
            return None;
        }
        let g = audit_gradient(self, x, mu)?;
        let (left, _, _) = self.ranges(0).ok()?;
        let (right, _, _) = self.ranges(1).ok()?;
        let mut grad = vec![[Q::zero(), Q::zero()]; x.len()];
        let mu = q(mu);
        let mut time = [0., 0.];
        for (i, rows) in self.stages.iter().enumerate() {
            let v = [speed(x[i])?, speed(x[i + 1])?];
            let span = q(self.grid.spans[i]);
            for side in 0..2 {
                let sum = &v[0][side] + &v[1][side];
                if sum.is_zero() {
                    return None;
                }
                // Smaller speeds give a larger time and a more negative derivative.
                time[1 - side] = directed(q(time[1 - side]) + &span / &sum, side == 0)?;
                for j in 0..2 {
                    if self.grid.fixed[i + j].is_none() {
                        grad[i + j][side] -= &span / (q(2.) * &v[j][side] * &sum * &sum);
                    }
                }
            }
            for row in rows {
                let value = row.value(&x[i..]);
                let l = &value - &row.lo;
                let h = &row.hi - value;
                if l <= Q::zero() || h <= Q::zero() {
                    return None;
                }
                let slope = &mu / h - &mu / l;
                for j in 0..2 {
                    let a = &slope * &row.c[j];
                    for endpoint in &mut grad[i + j] {
                        *endpoint += &a;
                    }
                }
            }
        }
        let mut roundoff = directed(
            (q(elapsed) - q(time[0]))
                .abs()
                .max((q(time[1]) - q(elapsed)).abs()),
            true,
        )?;
        let mut finite_iteration = 0.;
        for i in 0..x.len() {
            if self.grid.fixed[i].is_some() {
                continue;
            }
            let lo = left[i].lo.clone().max(right[i].lo.clone());
            let hi = left[i].hi.iter().chain(&right[i].hi).min()?;
            let radius = (q(x[i]) - lo).max(hi - q(x[i]));
            if radius < Q::zero() {
                return None;
            }
            let mut delta = Q::zero();
            for endpoint in &grad[i] {
                delta = delta.max((endpoint - &mu / q(x[i]) - q(g[i])).abs());
            }
            roundoff = directed(q(roundoff) + delta * &radius, true)?;
            finite_iteration = directed(q(finite_iteration) + q(g[i]).abs() * radius, true)?;
        }
        let barrier = directed(mu * Q::from_integer(self.m.into()), true)?;
        let total = directed(q(barrier) + q(finite_iteration) + q(roundoff), true)?;
        Some(Gap {
            barrier,
            finite_iteration,
            roundoff,
            total,
        })
    }
}

impl Grid {
    /// Audit does not trust a stored residual, convergence flag or slack.
    pub fn assess(&self, p: &Solution, seconds: f64) -> Budget {
        self.assess_export(&p.x, p.seconds, p.mu, Some(p.inequalities), seconds)
    }
    pub(crate) fn assess_export(
        &self,
        x: &[f64],
        elapsed: f64,
        mu: f64,
        count: Option<usize>,
        seconds: f64,
    ) -> Budget {
        if !seconds.is_finite() || seconds < 0. {
            return Budget::Unverified;
        }
        match Problem::new(self)
            .ok()
            .filter(|model| count.is_none_or(|m| model.m == m))
            .and_then(|model| model.gap(x, mu, elapsed))
        {
            Some(g) if g.total <= seconds => Budget::Met(g),
            Some(g) => Budget::BoundExceeded(g),
            None => Budget::Unverified,
        }
    }
    /// Reserve half the target for finite iteration and floating-point error.
    pub fn barrier_budget(
        &self,
        seconds: f64,
        iterations: usize,
    ) -> Result<(Solution, Budget), Failure> {
        let mu = self.budget_mu(seconds)?;
        let p = self.barrier(Options {
            mu,
            max_iterations: iterations,
            ..Options::default()
        })?;
        let budget = self.assess(&p, seconds);
        Ok((p, budget))
    }
    pub fn budget_mu(&self, seconds: f64) -> Result<f64, Failure> {
        if !seconds.is_normal() || seconds <= 0. {
            return Err(Failure::InvalidOptions);
        }
        let mut m = self.fixed.iter().filter(|x| x.is_none()).count();
        for (i, rows) in self.stages.iter().enumerate() {
            for &row in rows {
                let active = match &self.fixed[i..=i + 1] {
                    [Some(_), Some(_)] => false,
                    [None, None] => row.row.a != 0. || row.row.b != 0.,
                    _ => match row.fast_coefficients(self.spans[i]) {
                        Some(c) if c[usize::from(self.fixed[i].is_some())] != 0. => true,
                        _ => self.exact_strip(i, row)?.is_some(),
                    },
                };
                if active {
                    m += 2;
                }
            }
        }
        let mu = if m == 0 {
            1.
        } else {
            seconds / (2. * m as f64)
        };
        if !mu.is_normal() {
            return Err(Failure::InvalidOptions);
        }
        Ok(mu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        grid::Endpoint,
        physical::{Bounds, Row},
    };

    #[test]
    fn fast_seed_preserves_directed_gap_and_adjacent_budget_decisions() {
        let mut grid = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
        grid.add(
            0,
            Endpoint::Right,
            Row::new(1., 1e-15, Bounds::new(-1., 1.).unwrap()).unwrap(),
        )
        .unwrap();
        assert!(grid.fast_phase_one().is_some());
        let solution = grid
            .barrier(Options {
                mu: 0.02,
                ..Options::default()
            })
            .unwrap();
        let model = Problem::new(&grid).unwrap();
        let gap = model
            .gap(&solution.x, solution.mu, solution.seconds)
            .unwrap();
        let exact = q(solution.mu) * Q::from_integer(model.m.into());
        assert!(q(solution.mu * model.m as f64) < exact);
        assert!(q(gap.barrier.next_down()) < exact && exact <= q(gap.barrier));
        let sum = q(gap.barrier) + q(gap.finite_iteration) + q(gap.roundoff);
        assert!(q(gap.total.next_down()) < sum && sum <= q(gap.total));
        assert!(matches!(grid.assess(&solution, gap.total), Budget::Met(_)));
        assert!(matches!(
            grid.assess(&solution, gap.total.next_down()),
            Budget::BoundExceeded(_)
        ));
    }
}
