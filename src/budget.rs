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

#[derive(Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
}

fn ordinary(v: f64) -> bool {
    (2f64.powi(-100)..=2f64.powi(100)).contains(&v.abs())
}

impl Interval {
    fn point(v: f64) -> Self {
        Self { lo: v, hi: v }
    }

    fn outward(lo: f64, hi: f64) -> Option<Self> {
        let lo = lo.next_down();
        let hi = hi.next_up();
        (lo.is_normal() && hi.is_normal()).then_some(Self { lo, hi })
    }

    fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    fn add(self, r: Self) -> Option<Self> {
        let lo = if self.lo == -r.lo {
            0.
        } else {
            (self.lo + r.lo).next_down()
        };
        let hi = if self.hi == -r.hi {
            0.
        } else {
            (self.hi + r.hi).next_up()
        };
        ((lo == 0. || lo.is_normal()) && (hi == 0. || hi.is_normal())).then_some(Self { lo, hi })
    }

    fn scale(self, v: f64) -> Option<Self> {
        if v < 0. {
            return self.neg().scale(-v);
        }
        Self::outward(self.lo * v, self.hi * v)
    }

    fn divide(self, r: Self) -> Option<Self> {
        if r.lo <= 0. {
            return None;
        }
        Self::outward(
            self.lo / if self.lo < 0. { r.lo } else { r.hi },
            self.hi / if self.hi < 0. { r.hi } else { r.lo },
        )
    }

    fn magnitude(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
}

impl Grid {
    fn upper_ranges(&self, side: usize, upper: &mut [f64]) -> Option<()> {
        let n = self.spans.len();
        let mut neighbor = self.fixed[(1 - side) * n].unwrap_or(f64::INFINITY);
        for t in 0..n {
            let i = if side == 0 { n - 1 - t } else { t };
            let mut limit = self.fixed[i + side].unwrap_or(f64::INFINITY);
            if limit.is_infinite() {
                for row in &self.stages[i] {
                    if row.row.a == 0. {
                        let at = usize::from(matches!(row.at, crate::grid::Endpoint::Right));
                        if at == side && ordinary(row.row.b) {
                            let bounds = row.bounds();
                            let bound = (bounds.lower.abs().max(bounds.upper.abs())
                                / row.row.b.abs())
                            .next_up();
                            limit = limit.min(bound);
                        }
                        continue;
                    }
                    let mut c = [-row.row.a, row.row.a];
                    let at = usize::from(matches!(row.at, crate::grid::Endpoint::Right));
                    c[at] = row.row.b.mul_add(self.spans[i], c[at]);
                    if !ordinary(c[1 - side]) {
                        return None;
                    }
                    let denominator = c[side].abs().next_down();
                    if !ordinary(denominator) {
                        return None;
                    }
                    let offset = if neighbor == 0. {
                        0.
                    } else {
                        (c[1 - side].abs().next_up() * neighbor).next_up()
                    };
                    let bounds = row.bounds();
                    let rhs =
                        (bounds.lower.abs().max(bounds.upper.abs()) * self.spans[i]).next_up();
                    let bound = ((rhs + offset).next_up() / denominator).next_up();
                    if !bound.is_normal() {
                        return None;
                    }
                    limit = limit.min(bound);
                }
            }
            neighbor = limit;
            upper[i + side] = upper[i + side].min(limit);
        }
        Some(())
    }

    fn enclosed_gap(
        &self,
        x: &[f64],
        elapsed: f64,
        mu: f64,
        count: Option<usize>,
        seconds: f64,
    ) -> Option<Gap> {
        if x.len() != self.fixed.len()
            || !ordinary(mu)
            || mu <= 0.
            || !ordinary(elapsed)
            || elapsed <= 0.
            || x.iter()
                .zip(&self.fixed)
                .any(|(&v, f)| f.map_or(v <= 0., |t| t != v) || (v != 0. && !ordinary(v)))
            || !self.physical_feasible(x)
        {
            return None;
        }
        let point = Interval::point;
        let mut grad = vec![point(0.); x.len()];
        let mut m = 0usize;
        for (j, f) in self.fixed.iter().enumerate() {
            if f.is_none() {
                grad[j] = point(-mu).divide(point(x[j]))?;
                m += 1;
            }
        }
        let mut time = point(0.);
        for (i, &span) in self.spans.iter().enumerate() {
            if !ordinary(span) {
                return None;
            }
            let speeds = [x[i], x[i + 1]].map(|z| {
                let v = z.sqrt();
                if v == 0. {
                    point(0.)
                } else {
                    Interval {
                        lo: v.next_down(),
                        hi: v.next_up(),
                    }
                }
            });
            let sum = speeds[0].add(speeds[1])?;
            let duration = point(span).divide(sum)?;
            time = time.add(duration)?;
            let factor = duration.scale(-0.5)?.divide(sum)?;
            for k in 0..2 {
                if self.fixed[i + k].is_none() {
                    grad[i + k] = grad[i + k].add(factor.divide(speeds[k])?)?;
                }
            }
        }
        for (i, rows) in self.stages.iter().enumerate() {
            let span = self.spans[i];
            for &row in rows {
                let (_, lo, hi) = row.row_enclosure(x[i], x[i + 1], span)?;
                let value = Interval { lo, hi };
                let bounds = row.bounds();
                let l = value.add(point(-bounds.lower))?;
                let h = value.neg().add(point(bounds.upper))?;
                if ![l.lo, l.hi, h.lo, h.hi].into_iter().all(ordinary) || l.lo <= 0. || h.lo <= 0. {
                    return None;
                }
                let slope = if row.row.a == 0. {
                    point(0.)
                } else {
                    point(row.row.a).divide(point(span))?
                };
                let mut c = [slope.neg(), slope];
                let at = usize::from(matches!(row.at, crate::grid::Endpoint::Right));
                c[at] = c[at].add(point(row.row.b))?;
                let mut active = false;
                for k in 0..2 {
                    if self.fixed[i + k].is_some() || (row.row.a == 0. && k != at) {
                        continue;
                    }
                    if !ordinary(c[k].lo)
                        || !ordinary(c[k].hi)
                        || c[k].lo.signum() != c[k].hi.signum()
                    {
                        return None;
                    }
                    active = true;
                    let g = grad[i + k].add(c[k].divide(l)?.scale(-mu)?)?;
                    grad[i + k] = g.add(c[k].divide(h)?.scale(mu)?)?;
                }
                if !active {
                    if row.row.a == 0. {
                        continue;
                    }
                    return None;
                }
                m += 2;
            }
        }
        if count.is_some_and(|v| v != m) || m == 0 || m as u64 > 1 << 53 {
            return None;
        }
        let mut upper = vec![f64::INFINITY; x.len()];
        self.upper_ranges(0, &mut upper)?;
        self.upper_ranges(1, &mut upper)?;
        let mut roundoff = (elapsed - time.lo)
            .abs()
            .max((time.hi - elapsed).abs())
            .next_up();
        let mut finite_iteration = 0.;
        for (i, g) in grad.iter().enumerate() {
            if self.fixed[i].is_some() {
                continue;
            }
            let radius = x[i].max((upper[i] - x[i]).next_up());
            let delta = (g.hi - g.lo).next_up();
            roundoff = (roundoff + (delta * radius).next_up()).next_up();
            finite_iteration = (finite_iteration + (g.magnitude() * radius).next_up()).next_up();
        }
        let rounded = mu * m as f64;
        let barrier = if mu.mul_add(m as f64, -rounded) > 0. {
            rounded.next_up()
        } else {
            rounded
        };
        let total = ((barrier + finite_iteration).next_up() + roundoff).next_up();
        if !total.is_normal() || (barrier <= seconds && seconds < total) {
            return None;
        }
        Some(Gap {
            barrier,
            finite_iteration,
            roundoff,
            total,
        })
    }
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
        if p.custom {
            return Budget::Unverified;
        }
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
        match self
            .enclosed_gap(x, elapsed, mu, count, seconds)
            .or_else(|| {
                Problem::new(self)
                    .ok()
                    .filter(|model| count.is_none_or(|m| model.m == m))
                    .and_then(|model| model.gap(x, mu, elapsed))
            }) {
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
    #[test]
    fn interval_audit_dominates_rational_gap_and_defers_close_calls() {
        let mut seed = 0x33a5_u64;
        let mut worst = 0f64;
        for case in 0..32 {
            let mut draw = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 11) as f64 / (1u64 << 53) as f64
            };
            let n = 3 + case % 5;
            let mut nodes: Vec<_> = (0..=n).map(|i| i as f64 / n as f64).collect();
            nodes[1] = nodes[1].next_up();
            let mut fixed = vec![None; n + 1];
            fixed[0] = Some(0.);
            fixed[n] = Some(0.);
            let mut grid = Grid::new(&nodes, &fixed).unwrap();
            for i in 0..n {
                let a = 0.8 + 0.4 * draw();
                let b = 0.4 * draw() - 0.2;
                let row = Row::new(a, b, Bounds::new(-1., 1. + draw()).unwrap()).unwrap();
                grid.add(
                    i,
                    if i % 2 == 0 {
                        Endpoint::Left
                    } else {
                        Endpoint::Right
                    },
                    row,
                )
                .unwrap();
            }
            let mu = [0.02, 1e-7, 0.001, 1e-5][case % 4];
            let mut p = grid
                .barrier(Options {
                    mu,
                    ..Options::default()
                })
                .unwrap();
            p.x[1] = p.x[1].next_down();
            let model = Problem::new(&grid).unwrap();
            let exact = model.gap(&p.x, mu, p.seconds).unwrap();
            let upper = grid
                .enclosed_gap(&p.x, p.seconds, mu, Some(model.m), 1e30)
                .unwrap();
            assert!(
                upper.roundoff >= exact.roundoff
                    && upper.finite_iteration >= exact.finite_iteration
            );
            assert!(upper.total >= exact.total);
            worst = worst.max(upper.total - exact.total);
            if case < 4 {
                assert!(
                    grid.enclosed_gap(&p.x, p.seconds, mu, None, exact.total)
                        .is_none()
                );
                assert!(
                    matches!(grid.assess(&p,exact.total),Budget::Met(g) if g.total==exact.total)
                );
                assert!(
                    matches!(grid.assess(&p,exact.total.next_down()),Budget::BoundExceeded(g) if g.total==exact.total)
                );
            }
        }
        println!("max_gap_excess={worst:e}");
    }
    #[test]
    fn velocity_and_fixed_stops_enclose_exact_gap() {
        for case in 0..64 {
            let mut grid =
                Grid::new(&[0., 0.33, 0.7, 1.], &[Some(0.), None, None, Some(0.)]).unwrap();
            for i in 0..3 {
                for at in [Endpoint::Left, Endpoint::Right] {
                    let b = if case % 2 == 0 { 1. } else { -1. } * 2f64.powi(case % 17 - 8);
                    grid.add(
                        i,
                        at,
                        Row::new(0., b, Bounds::new(-3. * b.abs(), 3. * b.abs()).unwrap()).unwrap(),
                    )
                    .unwrap();
                }
                grid.add(
                    i,
                    Endpoint::Left,
                    Row::new(1., 0.1, Bounds::new(-4., 4.).unwrap()).unwrap(),
                )
                .unwrap();
            }
            let mu = 2f64.powi(-1 - case % 22);
            let model = Problem::new(&grid).unwrap();
            let x = [0., 0.5 + (case as f64 / 128.), 1f64.next_up(), 0.];
            let exact = model.gap(&x, mu, 2.).unwrap();
            let upper = grid.enclosed_gap(&x, 2., mu, Some(model.m), 1e30).unwrap();
            assert!(
                upper.total >= exact.total
                    && upper.finite_iteration >= exact.finite_iteration
                    && upper.roundoff >= exact.roundoff,
                "{case}: {upper:?} {exact:?}"
            );
        }
    }
}
