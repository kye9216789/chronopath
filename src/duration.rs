use crate::{
    grid::{ReachGrid, q},
    reachability::{Interval, Status},
};
use num_rational::BigRational as Q;
use num_traits::{ToPrimitive, Zero};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DurationStatus {
    Ok,
    Infeasible,
    BelowMinimumDuration,
    AboveMaximumDuration,
    #[default]
    UnresolvedPredicate,
    InvalidInput,
}

#[derive(Debug, Default)]
pub struct DurationResult {
    pub status: DurationStatus,
    pub t_min: Option<f64>,
    pub t_max: Option<f64>,
    pub dwell_limit: bool,
    pub seconds: Option<f64>,
    pub alpha: Option<f64>,
    pub x: Vec<f64>,
    pub u: Vec<f64>,
    pub fast: Vec<f64>,
    pub slow: Vec<f64>,
    pub d_alpha_dt: Option<f64>,
    pub dx_dt: Vec<f64>,
    pub du_dt: Vec<f64>,
    pub stage_diff: Vec<f64>,
    pub escalated: bool,
}
#[derive(Debug)]
pub struct DurationTangent {
    pub alpha: f64,
    pub x: Vec<f64>,
    pub u: Vec<f64>,
}

fn compensated(terms: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut c) = (0., 0.);
    for v in terms {
        let y = v - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

fn evaluate(h: &[f64], x: &[f64], delta: &[f64]) -> (f64, f64) {
    if x.iter().zip(delta).any(|(&v, &d)| v == 0. && d != 0.) || x.windows(2).any(|w| w == [0., 0.])
    {
        return (f64::INFINITY, f64::NAN);
    }
    let value = compensated(
        h.iter()
            .enumerate()
            .map(|(i, &s)| s / (x[i].sqrt() + x[i + 1].sqrt())),
    );
    let dr = |i: usize| {
        if delta[i] == 0. {
            0.
        } else {
            0.5 * (delta[i] / x[i].sqrt())
        }
    };
    let slope = compensated(h.iter().enumerate().map(|(i, &s)| {
        let den = x[i].sqrt() + x[i + 1].sqrt();
        -(s / den) * ((dr(i) + dr(i + 1)) / den)
    }));
    (value, slope)
}
fn diff(h: &[f64], x: &[f64]) -> Vec<f64> {
    x.windows(2)
        .zip(h)
        .map(|(w, s)| (w[1] - w[0]) / s)
        .collect()
}

fn jump(x: &[f64], i: usize) -> f64 {
    x[i + 1] - x[i]
}

fn exact_jump(x: &[f64], i: usize) -> Q {
    q(x[i + 1]) - q(x[i])
}

impl DurationResult {
    pub fn saturate(mut self, grid: &ReachGrid) -> Self {
        let (x, alpha, time) = match self.status {
            DurationStatus::BelowMinimumDuration => (&self.fast, 1., self.t_min),
            DurationStatus::AboveMaximumDuration => (&self.slow, 0., self.t_max),
            _ => return self,
        };
        if x.len() != grid.nodes() {
            return self;
        }
        let mut profile = x.clone();
        let mut u = diff(&grid.spans, &profile);
        let mut time = time;
        if !feasible(grid, &profile, &u) {
            for ((v, &lo), &hi) in profile.iter_mut().zip(&self.slow).zip(&self.fast) {
                if lo < hi {
                    *v = if alpha == 1. {
                        hi.next_down()
                    } else {
                        lo.next_up()
                    };
                }
            }
            u = diff(&grid.spans, &profile);
            if !feasible(grid, &profile, &u) {
                return self;
            }
            time = Some(evaluate(&grid.spans, &profile, &vec![0.; profile.len()]).0);
        }
        if time.is_some_and(f64::is_normal) {
            self.x = profile;
            self.u = u;
            self.seconds = time;
            self.alpha = Some(alpha);
            self.status = DurationStatus::Ok;
        }
        self
    }

    pub fn jvp(
        &self,
        grid: &ReachGrid,
        fast: &[f64],
        slow: &[f64],
        target: f64,
    ) -> Option<DurationTangent> {
        let a = self.alpha?;
        let n = grid.nodes();
        if [
            self.x.len(),
            self.fast.len(),
            self.slow.len(),
            fast.len(),
            slow.len(),
        ] != [n; 5]
            || self.status != DurationStatus::Ok
            || !target.is_finite()
            || !a.is_finite()
            || !fast
                .iter()
                .chain(slow)
                .chain(&self.fast)
                .chain(&self.slow)
                .all(|v| v.is_finite())
        {
            return None;
        }
        if target == 1. && fast.iter().chain(slow).all(|&v| v == 0.) && self.du_dt.len() == n - 1 {
            return Some(DurationTangent {
                alpha: self.d_alpha_dt?,
                x: self.dx_dt.clone(),
                u: self.du_dt.clone(),
            });
        }
        let mut x: Vec<_> = fast
            .iter()
            .zip(slow)
            .map(|(f, s)| a * f + (1. - a) * s)
            .collect();
        if (0..n).any(|i| self.x[i] == 0. && (fast[i] != 0. || slow[i] != 0.)) {
            return None;
        }
        let da = (target - evaluate(&grid.spans, &self.x, &x).1) * self.d_alpha_dt?;
        for (i, v) in x.iter_mut().enumerate() {
            *v += da * (self.fast[i] - self.slow[i]);
        }
        if !da.is_finite() {
            return None;
        }
        let mut u = Vec::with_capacity(n - 1);
        for (i, &h) in grid.spans.iter().enumerate() {
            let slope = *self.stage_diff.get(i)?;
            if !slope.is_finite() {
                return None;
            }
            let direct_f = a * jump(fast, i);
            let direct_s = (1. - a) * jump(slow, i);
            let indirect = da * slope;
            let numerator = indirect * h + direct_f + direct_s;
            let scale = (indirect * h).abs().max(direct_f.abs()).max(direct_s.abs());
            if jump(fast, i) == 0. && jump(slow, i) == 0. {
                u.push(indirect);
            } else if numerator.is_normal() && numerator.abs() >= 0.5 * scale {
                u.push(numerator / h);
            } else {
                let delta = q(slope) * q(h);
                let direct = exact_jump(slow, i);
                let total = q(da) * delta + &direct + q(a) * (exact_jump(fast, i) - &direct);
                u.push((total / q(h)).to_f64()?);
            }
        }
        x.iter()
            .chain(&u)
            .all(|v| v.is_finite())
            .then_some(DurationTangent { alpha: da, x, u })
    }
}

fn feasible(g: &ReachGrid, x: &[f64], u: &[f64]) -> bool {
    if !x.iter().chain(u).all(|z| z.is_finite()) {
        return false;
    }
    g.stages.iter().enumerate().all(|(i, rows)| {
        let acc = if i < u.len() {
            (q(x[i + 1]) - q(x[i])) / q(g.spans[i])
        } else {
            Q::zero()
        };
        let exported = q(u.get(i).copied().unwrap_or_default());
        rows.iter().all(|r| {
            let b = q(r.b) * q(x[i]);
            [&acc, &exported].iter().all(|&v| {
                let z = q(r.a) * v + &b;
                (!r.bounds.lower.is_finite() || z >= q(r.bounds.lower))
                    && (!r.bounds.upper.is_finite() || z <= q(r.bounds.upper))
            })
        })
    })
}

fn supported(g: &ReachGrid, x: &[f64], start: Interval, end: Interval, upper: bool) -> bool {
    let n = x.len();
    let mut known = vec![false; n];
    let mut right = vec![false; n];
    let mut left = vec![false; n];
    let bound = |r: Interval| if upper { r.hi } else { r.lo };
    known[0] = x[0] == bound(start);
    known[n - 1] = x[n - 1] == bound(end);
    for (i, rows) in g.stages.iter().enumerate() {
        known[i] |= !upper && x[i] == 0.;
        for r in rows {
            let a = if i + 1 < n {
                q(r.a) / q(g.spans[i])
            } else {
                Q::zero()
            };
            let b = q(r.b) - &a;
            let v = &b * q(x[i]) + &a * q(x.get(i + 1).copied().unwrap_or_default());
            for (d, sign) in [(r.bounds.upper, upper), (r.bounds.lower, !upper)] {
                if !d.is_finite() || v != q(d) {
                    continue;
                }
                let (l, r) = if sign {
                    (b.clone(), a.clone())
                } else {
                    (-&b, -&a)
                };
                if l > Q::zero() {
                    known[i] |= r.is_zero();
                    left[i] |= r < Q::zero();
                }
                if r > Q::zero() {
                    known[i + 1] |= l.is_zero();
                    right[i] |= l < Q::zero();
                }
            }
        }
    }
    for i in 1..n {
        known[i] |= right[i - 1] && known[i - 1];
    }
    for i in (0..n - 1).rev() {
        known[i] |= left[i] && known[i + 1];
    }
    known.into_iter().all(|b| b)
}

fn compare_time(
    g: &ReachGrid,
    x: &[f64],
    start: Interval,
    end: Interval,
    upper: bool,
    target: f64,
) -> Option<Ordering> {
    let mut lo = 0.;
    let mut hi = 0.;
    for (i, &h) in g.spans.iter().enumerate() {
        let a = x[i];
        let b = x[i + 1];
        if a == 0. && b == 0. {
            return Some(Ordering::Greater);
        }
        let den_hi = (a.next_up().sqrt().next_up() + b.next_up().sqrt().next_up()).next_up();
        let den_lo = (a.next_down().max(0.).sqrt().next_down()
            + b.next_down().max(0.).sqrt().next_down())
        .next_down();
        lo = (lo + (h / den_hi).next_down()).next_down();
        hi = if den_lo > 0. {
            (hi + (h / den_lo).next_up()).next_up()
        } else {
            f64::INFINITY
        };
    }
    if target < lo {
        return Some(Ordering::Greater);
    }
    if target > hi {
        return Some(Ordering::Less);
    }
    if !supported(g, x, start, end, upper) || !feasible(g, x, &diff(&g.spans, x)) {
        return None;
    }
    let mut weights = vec![Q::zero(); x.len()];
    for (i, &s) in g.spans.iter().enumerate() {
        if x[i] == x[i + 1] {
            weights[i] += q(s) / (q(2.) * q(x[i]));
        } else {
            let c = q(s) / (q(x[i + 1]) - q(x[i]));
            weights[i] -= &c;
            weights[i + 1] += c;
        }
    }
    let mut low = Q::zero();
    let mut high = Q::zero();
    for (&v, c) in x.iter().zip(weights) {
        if c.is_zero() || v == 0. {
            continue;
        }
        let scale = q(f64::from_bits(v.sqrt().to_bits() & (!0_u64 << 52))) / q(2f64.powi(160));
        let z = q(v) / (&scale * &scale);
        let k = z.to_integer().sqrt();
        let a = Q::from_integer(k) * &scale;
        let b = if &a * &a == q(v) {
            a.clone()
        } else {
            &a + scale
        };
        let (a, b) = if c < Q::zero() { (b, a) } else { (a, b) };
        low += a * &c;
        high += b * c;
    }
    let t = q(target);
    (low.cmp(&t) == high.cmp(&t)).then(|| low.cmp(&t))
}

pub fn solve_duration(
    g: &ReachGrid,
    start: Interval,
    end: Interval,
    target: f64,
) -> DurationResult {
    use DurationStatus::{AboveMaximumDuration, BelowMinimumDuration, Infeasible, InvalidInput};
    let mut r = DurationResult::default();
    if !target.is_finite() || target <= 0. {
        r.status = InvalidInput;
        return r;
    }
    let mut profiles = Vec::with_capacity(g.nodes());
    let Ok(sets) = g.reachability_with_extrema(start, end, Some(&mut profiles)) else {
        r.status = InvalidInput;
        return r;
    };
    match sets.status {
        Status::Infeasible => {
            r.status = Infeasible;
            return r;
        }
        Status::Ok => {}
        _ => return r,
    }
    for (k, l) in sets.controllable.into_iter().zip(sets.reachable) {
        let (Some(k), Some(l)) = (k, l) else { return r };
        r.fast.push(k.hi.min(l.hi));
        r.slow.push(k.lo.max(l.lo));
    }
    let h = &g.spans;
    if r.fast
        .iter()
        .chain(&r.slow)
        .any(|v| !v.is_finite() || v.is_subnormal())
    {
        return r;
    }
    if g.stages.iter().zip(h).any(|(rows, &s)| {
        rows.iter()
            .any(|v| v.a != 0. && q(s) * q(v.b) / q(v.a) > q(1.))
    }) && [&r.fast, &r.slow]
        .iter()
        .any(|x| !feasible(g, x, &diff(h, x)))
    {
        return r;
    }
    let delta: Vec<_> = r.fast.iter().zip(&r.slow).map(|(f, s)| f - s).collect();
    let zeros = vec![0.; g.nodes()];
    let min = evaluate(h, &r.fast, &zeros).0;
    r.dwell_limit = r.slow.windows(2).any(|w| w == [0., 0.]);
    let max = if r.dwell_limit {
        f64::INFINITY
    } else {
        evaluate(h, &r.slow, &zeros).0
    };
    if !min.is_normal() || (!r.dwell_limit && !max.is_normal()) {
        return r;
    }
    r.t_min = Some(min);
    r.t_max = Some(max);
    let Some(l) = compare_time(g, &r.fast, start, end, true, target) else {
        return r;
    };
    if l == Ordering::Greater {
        r.status = BelowMinimumDuration;
        return r;
    }
    let Some(b) = compare_time(g, &r.slow, start, end, false, target) else {
        return r;
    };
    if b == Ordering::Less {
        r.status = AboveMaximumDuration;
        return r;
    }
    let (mut low, mut high) = (0., 1.);
    let mut a: f64 = if l == Ordering::Equal {
        1.
    } else if b == Ordering::Equal {
        0.
    } else {
        0.5
    };
    let mut x = vec![0.; g.nodes()];
    for _ in 0..1100 {
        for (i, v) in x.iter_mut().enumerate() {
            *v = if a == 1. {
                r.fast[i]
            } else {
                a.mul_add(delta[i], r.slow[i]).min(r.fast[i])
            };
        }
        let (t, slope) = evaluate(h, &x, if a == 0. || a == 1. { &zeros } else { &delta });
        let err = t - target;
        if err.abs() <= 8. * f64::EPSILON * target {
            if x[0] < start.lo
                || x[0] > start.hi
                || x[g.nodes() - 1] < end.lo
                || x[g.nodes() - 1] > end.hi
            {
                return r;
            }
            let mut u = Vec::with_capacity(h.len());
            let alpha = q(a);
            for (w, &span) in profiles.windows(2).zip(h) {
                let ds = &w[1].1 - &w[0].1;
                let delta = &w[1].0 - &w[0].0 - &ds;
                let span = q(span);
                u.push(
                    ((ds + &alpha * &delta) / &span)
                        .to_f64()
                        .unwrap_or(f64::NAN),
                );
                r.stage_diff
                    .push((delta / span).to_f64().unwrap_or(f64::NAN));
            }
            if !feasible(g, &x, &u) {
                return r;
            }
            r.x = x;
            r.u = u;
            r.alpha = Some(a);
            r.seconds = Some(t);
            r.status = DurationStatus::Ok;
            if a > 0. && a < 1. && slope < 0. && slope.is_normal() && (1. / slope).is_normal() {
                r.d_alpha_dt = Some(1. / slope);
                if let Some(d) = r.jvp(g, &zeros, &zeros, 1.) {
                    r.dx_dt = d.x;
                    r.du_dt = d.u;
                } else {
                    r.d_alpha_dt = None
                }
            }
            return r;
        }
        if a == 0. || a == 1. {
            break;
        }
        if err > 0. || !t.is_finite() {
            low = a
        } else {
            high = a
        }
        let next = a - err / slope;
        let mid = low + 0.5 * (high - low);
        if mid == low || mid == high {
            break;
        }
        a = if next > low && next < high && next != a {
            next
        } else {
            mid
        };
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_stage_tangent() {
        let bounds = Interval::new(0., 1.).unwrap();
        for (k, j) in [(52, 52), (28, 52), (14, 23)] {
            let h = 2f64.powi(-k);
            let length = if k == 52 { 1. } else { h };
            let a = 2f64.powi(k - j - 1);
            for limit in [a.next_down(), a, a.next_up(), 2.] {
                let mut g = ReachGrid::new(&[0., h / 2., length]).unwrap();
                g.add(0, 1., 0., -2., limit).unwrap();
                let slope = if limit == 2. {
                    let excess = 2f64.powi(1 - j);
                    g.add(1, 0., 3., 0., 3. + excess).unwrap();
                    excess / (3. * h)
                } else {
                    g.add(1, 0., 1., 0., 2.).unwrap();
                    limit
                };
                let target = 1.5 * length;
                let r = solve_duration(&g, bounds, bounds, target);
                let u = slope * (2. / (1. + (1. + h * slope).sqrt()) / 1.5).powi(2);
                assert_eq!(r.status, DurationStatus::Ok);
                assert!((r.u[0] / u - 1.).abs() < 1e-14);
                assert!((r.du_dt[0] / (-2. * u / target) - 1.).abs() < 1e-14);
                assert!(feasible(&g, &r.x, &r.u));
                let d = r.jvp(&g, &[0.; 3], &[0.; 3], 1.).unwrap();
                assert_eq!(d.u, r.du_dt);
                let d = r.jvp(&g, &[1.; 3], &[1.; 3], 0.).unwrap();
                assert_eq!(d.u[0], d.alpha * slope);
            }
        }
    }

    #[test]
    fn short_stage_tangent() {
        let e = f64::EPSILON;
        let mut g = ReachGrid::new(&[0., e / 2., 1.]).unwrap();
        g.add(0, 1., 0., -2., 2.).unwrap();
        g.add(1, 0., 1., 0., 1. + e).unwrap();
        let range = Interval::new(0., 1.).unwrap();
        let r = solve_duration(&g, range, range, 1.5);
        assert!((r.u[0] - 4. / 9.).abs() < 1e-14);
        assert!((r.du_dt[0] + 16. / 27.).abs() < 1e-14);
        let d = r.jvp(&g, &[1., 1. + e, 1.], &[1.; 3], 0.).unwrap();
        assert!((d.u[0] - (d.alpha + r.alpha.unwrap())).abs() < 1e-14);
    }

    #[test]
    fn varying_floor_and_cap() {
        let g = ReachGrid::new(&[0., 1.]).unwrap();
        let range = Interval::new(0.25, 1.).unwrap();
        let r = solve_duration(&g, range, range, 1.5);
        assert_eq!(r.status, DurationStatus::Ok);
        let d = r.jvp(&g, &[1.; 2], &[-1.; 2], 0.).unwrap();
        let exact = (1. - 2. * (4. / 9. - 0.25) / 0.75) / 0.75;
        assert!((d.alpha - exact).abs() < 1e-13);
        assert!(d.x.iter().chain(&d.u).all(|v| v.abs() < 1e-13));
        assert!(r.jvp(&g, &[], &[], 1.).is_none());
    }

    #[test]
    fn isolated_stop_has_finite_time() {
        let mut g = ReachGrid::new(&[0., 0.5, 1.]).unwrap();
        g.add(1, 0., 1., 0., 0.).unwrap();
        let range = Interval::new(1., 4.).unwrap();
        let r = solve_duration(&g, range, range, 1.5);
        assert_eq!(
            (r.t_min, r.t_max, r.dwell_limit),
            (Some(1.), Some(2.), false)
        );
        assert_eq!(r.dx_dt[1], 0.);
        assert!(r.jvp(&g, &[0., 1., 0.], &[0.; 3], 0.).is_none());
    }
}
