use crate::{
    grid::ReachGrid,
    reachability::{Interval, Status},
};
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
        let profile = x.clone();
        let u = extreme_controls(grid, &profile, alpha == 1.);
        if !feasible(grid, &profile, &u) {
            return self;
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
                u.push(da.mul_add(slope, (direct_f + direct_s) / h));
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
            jump(x, i) / g.spans[i]
        } else {
            0.
        };
        let exported = u.get(i).copied().unwrap_or_default();
        x[i] >= 0.
            && rows.iter().all(|r| {
                r.accepts(x[i], exported)
                    && (r.accepts(x[i], acc)
                        || (i < u.len() && exported.mul_add(g.spans[i], x[i]) == x[i + 1]))
            })
    })
}

fn extreme_controls(g: &ReachGrid, x: &[f64], upper: bool) -> Vec<f64> {
    let mut u = diff(&g.spans, x);
    for (i, (&h, v)) in g.spans.iter().zip(&mut u).enumerate() {
        if jump(x, i).abs() > 1e-6 * x[i] {
            continue;
        }
        let mut best = if upper {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
        for row in &g.stages[i] {
            if row.a == 0. {
                continue;
            }
            let d = if (row.a > 0.) == upper {
                row.bounds.upper
            } else {
                row.bounds.lower
            };
            let candidate = (-row.b).mul_add(x[i], d) / row.a;
            best = if upper {
                best.min(candidate)
            } else {
                best.max(candidate)
            };
        }
        for row in &g.stages[i + 1] {
            if row.a != 0. || row.b == 0. {
                continue;
            }
            let d = if (row.b > 0.) == upper {
                row.bounds.upper
            } else {
                row.bounds.lower
            };
            let candidate = (-row.b).mul_add(x[i], d) / row.b / h;
            best = if upper {
                best.min(candidate)
            } else {
                best.max(candidate)
            };
        }
        if best.is_finite() && best.mul_add(h, x[i]) == x[i + 1] {
            *v = best
        }
    }
    u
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

    let Ok(sets) = g.project(start, end, false) else {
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
    if g.stages
        .iter()
        .zip(h)
        .any(|(rows, &span)| rows.iter().any(|r| r.a != 0. && span * r.b / r.a > 1.))
    {
        return r;
    }
    let fast = extreme_controls(g, &r.fast, true);
    let slow = extreme_controls(g, &r.slow, false);
    if !feasible(g, &r.fast, &fast)
        || !feasible(g, &r.slow, &slow)
        || r.fast.iter().zip(&r.slow).any(|(f, s)| f < s)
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
    if min > target {
        r.status = BelowMinimumDuration;
        return r;
    }
    if max < target {
        r.status = AboveMaximumDuration;
        return r;
    }
    let (mut low, mut high) = (0., 1.);
    let mut a: f64 = if min == target {
        1.
    } else if max == target {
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
            for (&f, &s) in fast.iter().zip(&slow) {
                r.stage_diff.push(f - s);
                u.push(if a == 1. { f } else { a.mul_add(f - s, s) });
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
