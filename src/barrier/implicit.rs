//! Implicit derivative of the stationary point at fixed grid and μ.
use super::*;
mod wide;
use crate::grid::q;
use wide::{Wide, export};

use crate::{grid::Endpoint, interior::CANCELLATION_BITS};

impl Equilibrated {
    pub(super) fn cone_sensitivity(&self, rhs: &[f64]) -> Result<Vec<f64>, Failure> {
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(Failure::Numerical);
        }
        let b: Vec<_> = rhs.iter().copied().map(Wide::of).collect();
        self.sensitivity(&b)
            .and_then(|v| export(&v))
            .map_err(|_| Failure::Numerical)
    }
}

#[derive(Debug, PartialEq)]
pub enum Error {
    Forward(Failure),
    NotConverged(Status),
    /// Forward tolerance met, but the derivative residual limit was exceeded.
    InsufficientAccuracy,
    Domain,
    Range,
}
impl From<Failure> for Error {
    fn from(e: Failure) -> Self {
        Self::Forward(e)
    }
}

/// Row order is stage-major, then insertion order. Columns are a,b,lower,upper.
#[derive(Debug, Clone)]
pub struct Parameters {
    pub rows: Vec<[f64; 4]>,
    /// Squared-speed coordinates. Free nodes and zero stops are masked.
    pub fixed: Vec<f64>,
}
#[derive(Debug, Clone)]
pub struct Profile {
    pub x: Vec<f64>,
    pub u: Vec<f64>,
    pub seconds: f64,
}
/// Two free stationarity equations against four row parameters.
struct Block {
    row: crate::physical::Row,
    i: usize,
    mixed: [[f64; 4]; 2],
    at: usize,
    opposite: Option<f64>,
}

impl Block {
    fn scaled_tangent(&self, k: usize, da: f64, db: f64, scale: Wide) -> Option<Wide> {
        let row = self.row;
        if row.a == 0. {
            return None;
        }
        let [_, b, low, high] = self.mixed[k];
        let residual = Wide::difference_of_products(row.a, db, row.b, da) * b;
        let lower = Wide::of(low) * row.bounds.lower * da;
        let upper = Wide::of(high) * row.bounds.upper * da;
        let limit = scale * row.a;
        if limit.larger(residual) && limit.larger(lower) && limit.larger(upper) {
            Some((residual - (lower + upper)) / row.a)
        } else {
            None
        }
    }

    #[cold]
    fn endpoint_tangent(&self, k: usize, da: f64, db: f64, span: f64, x: &[f64]) -> Option<Wide> {
        let signed_da = if self.at == 1 { da } else { -da };
        let (slope, residual) = Wide::quotient(signed_da, span);
        let endpoint = Wide::of(db) + slope + residual;
        if !endpoint.loses_bits(Wide::of(db), CANCELLATION_BITS) {
            return None;
        }
        let [_, b, low, high] = self.mixed[k];
        let opposite = if k == self.at {
            (Wide::of(low) + Wide::of(high)) * x[self.i + 1 - k]
        } else {
            Wide::of(self.opposite?)
        };
        let selected = endpoint * b;
        let mixed = selected + opposite * signed_da / span;
        if mixed.loses_bits(selected, CANCELLATION_BITS) {
            if let Some(scaled) = self.scaled_tangent(k, da, db, selected) {
                return Some(scaled);
            }
        }
        Some(mixed)
    }
}

/// Immutable pairing of the grid, final solution and final Hessian.
pub type Linearization<'a> = OwnedLinearization;
pub struct OwnedLinearization {
    fixed: Vec<Option<f64>>,
    spans: Vec<f64>,
    p: Solution,
    h: Equilibrated,
    blocks: Vec<Block>,
    // Entry k multiplies the fixed coordinate opposite free side k.
    cross: Vec<[f64; 2]>,
    time: Vec<f64>,
}

fn checked(v: f64) -> Result<f64, Error> {
    if v == 0. || v.is_normal() {
        Ok(v)
    } else {
        Err(Error::Range)
    }
}
pub struct Solved {
    cost: Option<QuadraticCost>,
    grid: Grid,
    solution: Solution,
    system: System,
    factor: std::sync::OnceLock<Result<Equilibrated, Failure>>,
}

struct DerivativeTolerance(f64);

impl DerivativeTolerance {
    fn new(value: f64) -> Result<Self, Failure> {
        if value.is_normal() && value > 0. && value < 1. {
            Ok(Self(value))
        } else {
            Err(Failure::InvalidOptions)
        }
    }
}

impl Solved {
    pub fn assess(&self, target: f64) -> crate::budget::Budget {
        self.grid.assess(&self.solution, target)
    }
    pub fn solution(&self) -> &Solution {
        &self.solution
    }

    pub fn linearize(&self) -> Result<OwnedLinearization, Error> {
        self.linearize_with_tolerance(Options::default().tolerance)
    }

    pub fn linearize_with_tolerance(&self, tolerance: f64) -> Result<OwnedLinearization, Error> {
        let tolerance = DerivativeTolerance::new(tolerance)?;
        self.grid
            .linearize_solution(self.solution.clone(), self.cost.as_ref(), tolerance, || {
                self.factor
                    .get_or_init(|| Equilibrated::new(&self.system))
                    .clone()
            })
    }
}

impl Grid {
    pub fn prepare(self, options: Options) -> Result<Solved, Failure> {
        self.prepare_with_cost(options, None)
    }
    pub fn prepare_with_cost(
        self,
        options: Options,
        cost: Option<QuadraticCost>,
    ) -> Result<Solved, Failure> {
        let (solution, system) = self.solve_cost(options, cost.as_ref())?;
        Ok(Solved {
            cost,
            grid: self,
            solution,
            system,
            factor: Default::default(),
        })
    }

    pub fn linearize(&self, options: Options) -> Result<Linearization<'_>, Error> {
        self.linearize_with_tolerance(options, Options::default().tolerance)
    }

    pub fn linearize_with_tolerance(
        &self,
        options: Options,
        tolerance: f64,
    ) -> Result<Linearization<'_>, Error> {
        let tolerance = DerivativeTolerance::new(tolerance)?;
        let (solution, system) = self.solve_system(options)?;
        self.linearize_solution(solution, None, tolerance, || Equilibrated::new(&system))
    }

    fn linearize_solution(
        &self,
        p: Solution,
        cost: Option<&QuadraticCost>,
        DerivativeTolerance(tolerance): DerivativeTolerance,
        factor: impl FnOnce() -> Result<Equilibrated, Failure>,
    ) -> Result<OwnedLinearization, Error> {
        if p.scaled_residual > tolerance && p.status == Status::Converged {
            return Err(Error::InsufficientAccuracy);
        }
        if p.status != Status::Converged {
            return Err(Error::NotConverged(p.status));
        }
        let h = factor()?;
        let mut time = vec![0.; p.x.len()];
        let mut cross = vec![[0.; 2]; self.spans.len()];
        let mut blocks = Vec::new();
        for (i, &span) in self.spans.iter().enumerate() {
            let x = [p.x[i], p.x[i + 1]];
            let v = x.map(f64::sqrt);
            let sum = v[0] + v[1];
            for k in 0..2 {
                if x[k] == 0. {
                    continue;
                }
                let g = 0.5 * (span / sum) / sum / v[k];
                if !g.is_normal() {
                    return Err(Error::Range);
                }
                time[i + k] = checked(time[i + k] - g)?;
                if self.fixed[i + k].is_none() && v[1 - k] > 0. && self.fixed[i + 1 - k].is_some() {
                    let mixed = g / v[1 - k] / sum;
                    cross[i][k] = checked(cost.map_or(mixed, |c| {
                        let cross = stage_hessian(c.stages[i], span)[1];
                        c.time_weight.mul_add(mixed, cross)
                    }))?;
                }
            }
            for r in &self.stages[i] {
                let at = match r.at {
                    Endpoint::Left => 0,
                    Endpoint::Right => 1,
                };
                let point = RowPoint {
                    r: *r,
                    at,
                    span,
                    x,
                    mu: p.mu,
                    fixed: [self.fixed[i], self.fixed[i + 1]],
                };
                let (mixed, opposite) = if let Some(mixed) = point.fast(&mut cross[i]) {
                    (mixed, None)
                } else {
                    #[cfg(test)]
                    FALLBACKS.set(FALLBACKS.get() + 1);
                    match point.compensated() {
                        Some(block) => block,
                        None => point.exact(&mut cross[i])?,
                    }
                };
                blocks.push(Block {
                    row: r.row,
                    i,
                    mixed,
                    at,
                    opposite,
                });
            }
        }
        Ok(OwnedLinearization {
            fixed: self.fixed.clone(),
            spans: self.spans.clone(),
            p,
            h,
            blocks,
            cross,
            time,
        })
    }
}

type Mixed = [[f64; 4]; 2];
#[derive(Clone, Copy)]
struct RowPoint {
    r: Adjacent,
    at: usize,
    span: f64,
    x: [f64; 2],
    mu: f64,
    fixed: [Option<f64>; 2],
}

fn product(a: f64, b: f64) -> Option<f64> {
    let v = a * b;
    (a == 0. || b == 0. || v.is_normal()).then_some(v)
}

fn guarded_sum(a: f64, b: f64) -> Option<f64> {
    let v = a + b;
    if a == 0. && b == 0. {
        return Some(0.);
    }
    (v.is_normal() && v.abs() > a.abs().max(b.abs()) * 2f64.powi(-(CANCELLATION_BITS as i32)))
        .then_some(v)
}

const MAX_RELATIVE_SLACK_ERROR: f64 = 128. * f64::EPSILON;

#[derive(Clone, Copy)]
pub(super) struct Compensated {
    hi: f64,
    lo: f64,
    error: f64,
}

impl Compensated {
    fn of(hi: f64) -> Self {
        Self {
            hi,
            lo: 0.,
            error: 0.,
        }
    }

    pub(super) fn sum(a: f64, b: f64) -> (f64, f64) {
        let hi = a + b;
        let z = hi - a;
        (hi, (a - (hi - z)) + (b - z))
    }

    fn normalize(a: f64, b: f64, error: f64) -> Self {
        let (hi, lo) = Self::sum(a, b);
        Self {
            hi,
            lo,
            error: error * (1. + 32. * f64::EPSILON) + f64::MIN_POSITIVE,
        }
    }

    fn add(self, r: Self) -> Self {
        let (hi, tail) = Self::sum(self.hi, r.hi);
        let lo = tail + (self.lo + r.lo);
        let error =
            self.error + r.error + 4. * f64::EPSILON * (tail.abs() + self.lo.abs() + r.lo.abs());
        Self::normalize(hi, lo, error)
    }

    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
            ..self
        }
    }

    fn mul(self, r: Self) -> Self {
        let hi = self.hi * r.hi;
        let tail = self.hi.mul_add(r.hi, -hi);
        let a = self.lo * r.hi;
        let b = self.hi * r.lo;
        let error = self.error * (r.hi.abs() + r.lo.abs() + r.error)
            + r.error * (self.hi.abs() + self.lo.abs())
            + (self.lo * r.lo).abs()
            + 8. * f64::EPSILON * (tail.abs() + a.abs() + b.abs());
        Self::normalize(hi, tail + (a + b), error)
    }

    fn div(self, r: Self) -> Self {
        let hi = self.hi / r.hi;
        let tail = (-hi).mul_add(r.hi, self.hi);
        let a = hi * r.lo;
        let lo = ((tail + self.lo) - a) / r.hi;
        let error = self.error
            + (hi.abs() + lo.abs()) * r.error
            + (lo * r.lo).abs()
            + 8. * f64::EPSILON * (tail.abs() + self.lo.abs() + a.abs())
            + f64::MIN_POSITIVE;
        let denominator = r.hi.abs() * 0.5;
        let radius = if r.lo.abs() + r.error < denominator && denominator.is_normal() {
            error / denominator
        } else {
            f64::NAN
        };
        Self::normalize(hi, lo, radius)
    }

    fn certified(self) -> Option<f64> {
        (self.hi.is_normal() && self.lo.abs() + self.error <= 4. * f64::EPSILON * self.hi.abs())
            .then_some(self.hi)
    }
}

impl QuadraticCost {
    pub(crate) fn objective(&self, x: &[f64], spans: &[f64], seconds: f64) -> f64 {
        let f = Compensated::of;
        let mut sum = f(self.time_weight).mul(f(seconds));
        for (i, r) in self.stages.iter().enumerate() {
            let [a, b, c, d, e] = r.map(f);
            let z = f(x[i]);
            let u = f(x[i + 1]).add(z.neg()).div(f(spans[i]));
            let quadratic = a
                .mul(u)
                .add(b.mul(z))
                .mul(u)
                .add(b.mul(u).add(c.mul(z)).mul(z));
            sum = sum.add(quadratic.mul(f(0.5))).add(d.mul(u)).add(e.mul(z));
        }
        sum.certified().unwrap_or_else(|| {
            let mut exact = q(self.time_weight) * q(seconds);
            for (i, r) in self.stages.iter().enumerate() {
                let [a, b, c, d, e] = r.map(q);
                let z = q(x[i]);
                let u = (q(x[i + 1]) - &z) / q(spans[i]);
                exact += (&a * &u * &u + &c * &z * &z) * q(0.5) + b * &u * &z + d * u + e * z;
            }
            number(&exact).unwrap_or(f64::NAN)
        })
    }

    pub(super) fn nodal_gradient(&self, spans: &[f64], i: usize, x: impl Fn(usize) -> f64) -> f64 {
        let f = Compensated::of;
        if (i == 0 || self.stages[i - 1] == [0.; 5])
            && (i == spans.len() || self.stages[i] == [0.; 5])
        {
            return 0.;
        }
        let z = f(x(i));
        let mut linear = f(0.);
        let mut quadratic = f(0.);
        if i > 0 {
            let [a, b, _, d, _] = self.stages[i - 1].map(f);
            let h = f(spans[i - 1]);
            let prev = f(x(i - 1));
            linear = d.div(h);
            quadratic = z.add(prev.neg()).mul(a).div(h).add(b.mul(prev)).div(h);
        }
        if i < spans.len() {
            let [a, b, c, d, e] = self.stages[i].map(f);
            let h = f(spans[i]);
            linear = linear.add(d.neg().div(h)).add(e);
            let slope = b.mul(h).add(a.neg());
            let offset = c.mul(h).add(b.neg());
            let delta = f(x(i + 1)).add(z.neg());
            quadratic = quadratic.add(slope.mul(delta).div(h).add(offset.mul(z)).div(h));
        }
        quadratic.add(linear).certified().unwrap_or_else(|| {
            let mut g = q(0.);
            let z = q(x(i));
            if i > 0 {
                let [a, b, _, d, _] = self.stages[i - 1].map(q);
                let h = q(spans[i - 1]);
                let prev = q(x(i - 1));
                g += (a * (&z - &prev) / &h + b * prev + d) / h;
            }
            if i < spans.len() {
                let [a, b, c, d, e] = self.stages[i].map(q);
                let h = q(spans[i]);
                let u = (q(x(i + 1)) - &z) / &h;
                g += &b * &u + c * &z + e - (a * u + b * z + d) / h;
            }
            number(&g).unwrap_or(f64::NAN)
        })
    }
}

pub(super) fn stage_hessian(r: [f64; 5], h: f64) -> [f64; 3] {
    if r[..3] == [0.; 3] {
        return [0.; 3];
    }
    let f = Compensated::of;
    let [a, b, c, _, _] = r.map(f);
    let span = f(h);
    let bx = b.mul(span).add(a.neg());
    let cx = c.mul(span).add(b.neg());
    let values = [cx.mul(span).add(bx.neg()), bx, a];
    if let [Some(ll), Some(lr), Some(rr)] = values.map(|v| v.div(span).div(span).certified()) {
        return [ll, lr, rr];
    }
    let [a, b, c, _, _] = r.map(q);
    let h = q(h);
    let rr = a / &h / &h;
    let lr = b / &h - &rr;
    let ll = c - &lr - &lr - &rr;
    [ll, lr, rr].map(|v| number(&v).unwrap_or(f64::NAN))
}

impl Adjacent {
    pub(crate) fn compensated_slacks(self, left: f64, right: f64, span: f64) -> Option<[f64; 2]> {
        let state = match self.at {
            Endpoint::Left => left,
            Endpoint::Right => right,
        };
        let r = self.row;
        if r.a == 0. && (r.b == 0. || r.b.abs() == 1.) {
            let y = r.b * state;
            return Some([y - r.bounds.lower, r.bounds.upper - y]);
        }
        let (delta, delta_error) = Compensated::sum(right, -left);
        let u = delta / span;
        let slope = r.a * u;
        let offset = r.b * state;
        let (center, addition_error) = Compensated::sum(slope, offset);
        let remainder = (-u).mul_add(span, delta) + delta_error;
        let correction = addition_error
            + (r.a.mul_add(u, -slope) + r.b.mul_add(state, -offset))
            + r.a * (remainder / span);
        let (low, low_error) = Compensated::sum(center, -r.bounds.lower);
        let (high, high_error) = Compensated::sum(r.bounds.upper, -center);
        let l = low + (correction + low_error);
        let h = high + (high_error - correction);
        let error = 32. * f64::EPSILON * f64::EPSILON * slope.abs().max(offset.abs())
            + 16. * f64::from_bits(1) * (1. + r.a.abs() + (r.a / span).abs());
        if error <= f64::EPSILON * l.min(h) {
            return Some([l, h]);
        }
        let exact = q(r.a) * ((q(right) - q(left)) / q(span)) + q(r.b) * q(state);
        Some([
            number(&(&exact - q(r.bounds.lower))).ok()?,
            number(&(q(r.bounds.upper) - exact)).ok()?,
        ])
    }
}

impl RowPoint {
    fn certified_slacks(self) -> Option<(f64, f64)> {
        let Self { r, x, span, .. } = self;
        let (value, lo, hi) = r.row_enclosure(x[0], x[1], span)?;
        let bounds = r.bounds();
        let l = value - bounds.lower;
        let t = bounds.upper - value;
        for (fp, min, max) in [
            (l, lo - bounds.lower, hi - bounds.lower),
            (t, bounds.upper - hi, bounds.upper - lo),
        ] {
            if !fp.is_normal()
                || fp <= 0.
                || ![min.next_down(), max.next_up()]
                    .iter()
                    .all(|&e| e.is_normal() && (e / fp - 1.).abs() <= MAX_RELATIVE_SLACK_ERROR)
            {
                return None;
            }
        }
        Some((l, t))
    }

    fn compensated(self) -> Option<(Mixed, Option<f64>)> {
        let Self {
            r,
            at,
            span,
            x,
            mu,
            fixed,
        } = self;
        if fixed.iter().flatten().any(|&v| v != 0.) {
            return None;
        }
        r.fast_coefficients(span)?;
        self.certified_slacks()?;
        let d = Compensated::of;
        let u = d(x[1]).add(d(-x[0])).div(d(span));
        let y = d(r.row.a).mul(u).add(d(r.row.b).mul(d(x[at])));
        let bounds = r.bounds();
        let l = y.add(d(-bounds.lower));
        let t = d(bounds.upper).add(y.neg());
        let center = d(bounds.lower).add(d(bounds.upper));
        let w = d(mu).mul(y.add(y).add(center.neg())).div(l.mul(t));
        let low = d(mu).div(l.mul(l));
        let high = d(mu).div(t.mul(t));
        let curvature = low.add(high);
        let inv = d(1.).div(d(span));
        let mut mixed = [[0.; 4]; 2];
        let mut opposite = None;
        for k in 0..2 {
            if fixed[k].is_some() {
                continue;
            }
            let da = if k == 0 { inv.neg() } else { inv };
            let slope = d(r.row.a).mul(da);
            let c = if k == at {
                slope.add(d(r.row.b))
            } else {
                slope
            };
            let a = curvature.mul(c);
            let state = a.mul(d(x[at]));
            mixed[k] = [
                if x[0] == x[1] && r.row.b == 0. && bounds.lower == -bounds.upper {
                    0.
                } else {
                    a.mul(u).add(w.mul(da)).certified()?
                },
                if k == at { state.add(w) } else { state }.certified()?,
                low.neg().mul(c).certified()?,
                high.neg().mul(c).certified()?,
            ];
            if k != at {
                let signed_span = if at == 1 { span } else { -span };
                let state = Wide::of(mixed[k][1]);
                let difference = Wide::of(mixed[k][0]) * signed_span - state;
                if difference.loses_bits(state, CANCELLATION_BITS - 2) {
                    opposite = Some(a.mul(d(x[k])).add(w).neg().certified()?);
                }
            }
        }
        Some((mixed, opposite))
    }

    fn fast(self, cross: &mut [f64; 2]) -> Option<Mixed> {
        let Self {
            r,
            at,
            span,
            x,
            mu,
            fixed,
        } = self;
        let c = r.fast_coefficients(span)?;
        let (l, t) = self.certified_slacks()?;
        let u = (x[1] - x[0]) / span;
        let inv = 1. / span;
        let (ml, mt) = (mu / l, mu / t);
        let w = guarded_sum(mt, -ml)?;
        let (low, high) = (ml / l, mt / t);
        let curvature = low + high;
        if ![inv, ml, mt, low, high, curvature]
            .into_iter()
            .all(f64::is_normal)
            || (x[0] != x[1] && !u.is_normal())
        {
            return None;
        }
        let mut mixed = [[0.; 4]; 2];
        let mut updated = *cross;
        for k in 0..2 {
            if fixed[k].is_some() {
                continue;
            }
            let a = product(curvature, c[k])?;
            mixed[k] = [
                guarded_sum(product(a, u)?, product(w, if k == 0 { -inv } else { inv })?)?,
                guarded_sum(product(a, x[at])?, if k == at { w } else { 0. })?,
                product(-low, c[k])?,
                product(-high, c[k])?,
            ];
            if k != at {
                let signed_span = if at == 1 { span } else { -span };
                let state = Wide::of(mixed[k][1]);
                let difference = Wide::of(mixed[k][0]) * signed_span - state;
                if difference.loses_bits(state, CANCELLATION_BITS - 2) {
                    return None;
                }
            }
            if fixed[1 - k].is_some_and(|z| z > 0.) {
                updated[k] = guarded_sum(updated[k], product(a, c[1 - k])?)?;
            }
        }
        *cross = updated;
        Some(mixed)
    }

    #[cold]
    fn exact(self, cross: &mut [f64; 2]) -> Result<(Mixed, Option<f64>), Error> {
        let Self {
            r,
            at,
            span,
            x,
            mu,
            fixed,
        } = self;
        let u = (q(x[1]) - q(x[0])) / q(span);
        let y = q(r.row.a) * &u + q(r.row.b) * q(x[at]);
        let l = &y - q(r.bounds().lower);
        let t = q(r.bounds().upper) - &y;
        let actual = r.value(x[0], x[1]).map_err(|_| Error::Range)?;
        for (exact, fp) in [
            (&l, actual - r.bounds().lower),
            (&t, r.bounds().upper - actual),
        ] {
            if !fp.is_normal()
                || fp <= 0.
                || number(exact).map_err(|_| Error::Range)? <= 0.
                || (number(exact).map_err(|_| Error::Range)? / fp - 1.).abs() > f64::EPSILON.sqrt()
            {
                return Err(Error::Domain);
            }
        }
        let da = [-q(1.) / q(span), q(1.) / q(span)];
        let db = [q((at == 0) as u8 as f64), q((at == 1) as u8 as f64)];
        let c = [0, 1].map(|k| q(r.row.a) * &da[k] + q(r.row.b) * &db[k]);
        let w = q(mu) / &t - q(mu) / &l;
        let low = q(mu) / &l / &l;
        let high = q(mu) / &t / &t;
        let curvature = &low + &high;
        let mut mixed = [[0.; 4]; 2];
        let mut opposite = None;
        for k in 0..2 {
            if fixed[k].is_some() {
                continue;
            }
            let a = &curvature * &c[k];
            let entries = [
                &a * &u + &w * &da[k],
                &a * q(x[at]) + &w * &db[k],
                -&low * &c[k],
                -&high * &c[k],
            ];
            for (out, value) in mixed[k].iter_mut().zip(entries) {
                *out = number(&value).map_err(|_| Error::Range)?;
            }
            if k != at {
                let signed_span = if at == 1 { span } else { -span };
                let state = Wide::of(mixed[k][1]);
                let difference = Wide::of(mixed[k][0]) * signed_span - state;
                if difference.loses_bits(state, CANCELLATION_BITS - 2) {
                    opposite = number(&(-&a * q(x[k]) - &w)).ok();
                }
            }
            if fixed[1 - k].is_some_and(|z| z > 0.) {
                cross[k] =
                    checked(cross[k] + number(&(&a * &c[1 - k])).map_err(|_| Error::Range)?)?;
            }
        }

        Ok((mixed, opposite))
    }
}

impl OwnedLinearization {
    pub fn solution(&self) -> &Solution {
        &self.p
    }
    pub fn condition(&self) -> f64 {
        self.h.condition
    }
    pub fn zeros(&self) -> Parameters {
        Parameters {
            rows: vec![[0.; 4]; self.blocks.len()],
            fixed: vec![0.; self.p.x.len()],
        }
    }
    /// Export each of x, u and time with at most one binary64 epsilon
    /// times its group peak in final conversion error.
    pub fn jvp(&self, d: &Parameters) -> Result<Profile, Error> {
        self.jvp_with_cost(d, None)
    }
    pub fn jvp_with_cost(
        &self,
        d: &Parameters,
        cost: Option<&QuadraticCost>,
    ) -> Result<Profile, Error> {
        if d.fixed.len() != self.p.x.len() || d.rows.len() != self.blocks.len() {
            return Err(Error::Domain);
        }
        let mut rhs = vec![Wide::default(); d.fixed.len()];
        for (i, &v) in d.fixed.iter().enumerate() {
            checked(v)?;
            if v != 0. && !self.fixed[i].is_some_and(|x| x > 0.) {
                return Err(Error::Domain);
            }
        }
        for (block, row) in self.blocks.iter().zip(&d.rows) {
            let [da, db, dl, du] = *row;
            for &v in row {
                checked(v)?;
            }
            let span = self.spans[block.i];
            for (k, &[a, b, low, high]) in block.mixed.iter().enumerate() {
                let state_term = Wide::of(db) * b;
                let mut mixed = Wide::of(da) * a + state_term;
                if mixed.loses_bits(state_term, CANCELLATION_BITS) {
                    if let Some(tangent) = block.endpoint_tangent(k, da, db, span, &self.p.x) {
                        mixed = tangent;
                    }
                }
                let r = &mut rhs[block.i + k];
                *r = *r - mixed - Wide::of(dl) * low - Wide::of(du) * high;
            }
        }
        for (i, c) in self.cross.iter().enumerate() {
            for k in 0..2 {
                rhs[i + k] = rhs[i + k] - Wide::of(d.fixed[i + 1 - k]) * c[k];
            }
        }
        if let Some(c) = cost {
            if c.stages.len() != self.spans.len() {
                return Err(Error::Domain);
            }
            let weight = checked(c.time_weight)?;
            for &value in c.stages.as_flattened() {
                checked(value)?;
            }
            for (i, v) in rhs.iter_mut().enumerate() {
                if self.fixed[i].is_none() {
                    let g = c.nodal_gradient(&self.spans, i, |j| self.p.x[j]);
                    *v = *v - Wide::of(checked(g)?) - Wide::of(weight) * self.time[i];
                }
            }
        }
        let mut x = self.h.sensitivity(&rhs)?;
        let mut seconds = Wide::default();
        for (i, v) in x.iter_mut().enumerate() {
            *v = *v + Wide::of(d.fixed[i]);
            seconds = seconds + *v * self.time[i];
        }
        let u: Vec<_> = x
            .windows(2)
            .zip(&self.spans)
            .map(|(w, &h)| (w[1] - w[0]) / h)
            .collect();
        Ok(Profile {
            x: export(&x)?,
            u: export(&u)?,
            seconds: export(&[seconds])?[0],
        })
    }

    #[cold]
    fn loss_partial(&self, loss: &Profile, i: usize) -> Wide {
        let edge = |j: usize| Wide::quotient(loss.u[j], self.spans[j]);
        let (left, left_error) = i.checked_sub(1).map(edge).unwrap_or_default();
        let (right, right_error) = if i < loss.u.len() {
            edge(i)
        } else {
            Default::default()
        };
        let (edges, edge_error) = left.add_with_error(Wide::default() - right);
        let (state, state_error) =
            Wide::of(loss.x[i]).add_with_error(Wide::of(loss.seconds) * self.time[i]);
        (state + edges) + ((left_error - right_error) + edge_error + state_error)
    }

    /// Pull back a scalar loss on (x,u,T). Locked coordinates return zero.
    /// Final conversion is checked separately for each parameter column
    /// and the prescribed-node vector, as for JVP.
    pub fn vjp(&self, loss: &Profile) -> Result<Parameters, Error> {
        self.pullback(loss, None)
    }
    pub fn vjp_with_cost(&self, loss: &Profile) -> Result<(Parameters, QuadraticCost), Error> {
        let mut cost = QuadraticCost {
            time_weight: 0.,
            stages: Vec::with_capacity(self.spans.len()),
        };
        let rows = self.pullback(loss, Some(&mut cost))?;
        Ok((rows, cost))
    }
    fn pullback(
        &self,
        loss: &Profile,
        cost: Option<&mut QuadraticCost>,
    ) -> Result<Parameters, Error> {
        let n = self.p.x.len();
        if loss.x.len() != n || loss.u.len() != n - 1 {
            return Err(Error::Domain);
        }
        let time = Wide::of(checked(loss.seconds)?);
        let mut rhs = Vec::with_capacity(n);
        let mut incoming = Wide::default();
        for (i, (&v, &g)) in loss.x.iter().zip(&self.time).enumerate() {
            let outgoing = match loss.u.get(i) {
                Some(&w) => Wide::of(checked(w)?) / self.spans[i],
                None => Wide::default(),
            };
            let state = Wide::of(checked(v)?) + time * g;
            let mut total = state + incoming - outgoing;
            if total.loses_bits(incoming, CANCELLATION_BITS)
                || total.loses_bits(outgoing, CANCELLATION_BITS)
            {
                total = self.loss_partial(loss, i);
            }
            rhs.push(total);
            incoming = outgoing;
        }
        let mut fixed = vec![Wide::default(); n];
        for (i, f) in self.fixed.iter().enumerate() {
            if let Some(x) = f {
                if *x > 0. {
                    fixed[i] = rhs[i];
                }
                rhs[i] = Wide::default();
            }
        }
        let lambda = self.h.sensitivity(&rhs)?;
        if let Some(c) = cost {
            let mut t = Wide::default();
            for (i, &v) in lambda.iter().enumerate() {
                t = t - v * self.time[i];
            }
            c.time_weight = export(&[t])?[0];
            for (i, &h) in self.spans.iter().enumerate() {
                let x = self.p.x[i];
                let u = (self.p.x[i + 1] - x) / h;
                let a = (lambda[i] - lambda[i + 1]) / h;
                let b = Wide::default() - lambda[i];
                let mut mixed = a * x + b * u;
                if mixed.loses_bits(a * x, CANCELLATION_BITS) {
                    let left = q(export(&[lambda[i]])?[0]);
                    let right = q(export(&[lambda[i + 1]])?[0]);
                    let exact =
                        ((&left - right) * q(x) - left * (q(self.p.x[i + 1]) - q(x))) / q(h);
                    mixed = Wide::of(number(&exact).map_err(|_| Error::Range)?);
                }
                let mut row = [0.; 5];
                for (v, w) in row.iter_mut().zip([a * u, mixed, b * x, a, b]) {
                    *v = export(&[w])?[0];
                }
                c.stages.push(row);
            }
        }
        let mut out = self.zeros();
        for j in 0..4 {
            let column: Vec<_> = self
                .blocks
                .iter()
                .map(|b| {
                    Wide::default() - lambda[b.i] * b.mixed[0][j] - lambda[b.i + 1] * b.mixed[1][j]
                })
                .collect();
            for (row, v) in out.rows.iter_mut().zip(export(&column)?) {
                row[j] = v;
            }
        }
        for (i, c) in self.cross.iter().enumerate() {
            for k in 0..2 {
                let r = &mut fixed[i + 1 - k];
                *r = *r - lambda[i + k] * c[k];
            }
        }
        out.fixed = export(&fixed)?;
        Ok(out)
    }
}

#[cfg(test)]
thread_local! {
    static FALLBACKS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        interior::{BUILDS, LEFT_PASSES},
        physical::{Bounds, Row},
    };

    fn row(a: f64, b: f64, lo: f64, hi: f64) -> Row {
        Row::new(a, b, Bounds::new(lo, hi).unwrap()).unwrap()
    }

    fn solve(grid: Grid) -> Solved {
        grid.prepare(Options {
            mu: 0.02,
            ..Options::default()
        })
        .unwrap()
    }

    #[test]
    fn ordinary_rows_use_fast_mixed_partials_and_cruise_is_local() {
        for (n, b, expected) in [(16, 0., 0), (16, 1e-15, 0), (16, 0.3, 0), (17, 0., 1)] {
            let nodes: Vec<_> = (0..=n).map(|i| i as f64 / n as f64).collect();
            let mut fixed = vec![None; n + 1];
            fixed[0] = Some(0.);
            fixed[n] = Some(0.);
            let mut grid = Grid::new(&nodes, &fixed).unwrap();
            for i in 0..n {
                grid.add(i, Endpoint::Left, row(1., b, -1., 1.)).unwrap()
            }
            let (seed, slacks) = grid.fast_phase_one().unwrap();
            let model = Problem::new(&grid).unwrap();
            assert_eq!(seed.inequalities, model.m);
            assert_eq!(
                slacks,
                Newton::new(&model, 0.02).unwrap().slacks(&seed.x).unwrap()
            );
            for (i, stage) in model.stages.iter().enumerate() {
                for strip in stage {
                    let value = strip.value(&seed.x[i..]);
                    assert!(strip.lo < value && value < strip.hi);
                }
            }
            BUILDS.set(0);
            FALLBACKS.set(0);
            let solved = solve(grid);
            let lin = solved.linearize().unwrap();
            assert_eq!(BUILDS.get(), 0);
            assert_eq!(FALLBACKS.get(), expected);
            for block in &lin.blocks {
                let i = block.i;
                let point = RowPoint {
                    r: solved.grid.stages[i][0],
                    at: 0,
                    span: solved.grid.spans[i],
                    x: [lin.p.x[i], lin.p.x[i + 1]],
                    mu: lin.p.mu,
                    fixed: [fixed[i], fixed[i + 1]],
                };
                let (exact, _) = point.exact(&mut [0.; 2]).unwrap();
                for (&a, &e) in block.mixed.iter().flatten().zip(exact.iter().flatten()) {
                    assert!(
                        (a - e).abs() <= 128. * f64::EPSILON * e.abs().max(1.),
                        "{n} {b} {i} {a} {e}"
                    );
                }
            }
        }
    }

    #[test]
    fn exact_seed_and_factor_are_reused() {
        let mut grid = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
        grid.add(0, Endpoint::Right, row(0., 1., -1., 1.)).unwrap();
        grid.add(1, Endpoint::Left, row(1., 1., -1., 1.)).unwrap();
        assert!(grid.fast_phase_one().is_none());
        BUILDS.set(0);
        LEFT_PASSES.set(0);
        FALLBACKS.set(0);
        let solved = solve(grid);
        assert!(solved.factor.get().is_none());
        let first = solved.linearize().unwrap();
        assert!(solved.factor.get().unwrap().is_ok());
        assert_eq!(FALLBACKS.get(), 1);
        assert_eq!(solved.linearize().unwrap().condition(), first.condition());
        assert_eq!((BUILDS.get(), LEFT_PASSES.get()), (1, 1));
    }

    #[test]
    fn endpoint_cancellation_and_one_sided_bounds_use_exact_rows() {
        for (small, large) in [(-12, 15), (-99, 80)] {
            for upper in [1., 1e8, 1e16] {
                let mut grid = Grid::new(&[0., 0.1], &[None, None]).unwrap();
                grid.add(0, Endpoint::Right, row(-1., 5., 0., upper))
                    .unwrap();
                let point = RowPoint {
                    r: grid.stages[0][0],
                    at: 1,
                    span: 0.2,
                    x: [2f64.powi(small), 2f64.powi(large)],
                    mu: 0.02,
                    fixed: [None, None],
                };
                assert!(point.fast(&mut [0.; 2]).is_none());
            }
        }
        let mut grid = Grid::new(&[0., 0.1, 0.2, 0.3], &[Some(0.), None, None, Some(0.)]).unwrap();
        let small = 2f64.powi(-12);
        let large = 2f64.powi(15);
        grid.add(0, Endpoint::Left, row(0.2, 0., -small, small))
            .unwrap();
        grid.add(1, Endpoint::Right, row(1., -5., -20. * small, 20. * small))
            .unwrap();
        grid.add(2, Endpoint::Left, row(0.2, 0., -large, large))
            .unwrap();
        FALLBACKS.set(0);
        solve(grid).linearize().unwrap();
        assert!(FALLBACKS.get() > 0);
    }

    #[test]
    fn near_zero_slack_is_checked_exactly() {
        let mut grid = Grid::new(&[0., 0.5], &[None, None]).unwrap();
        grid.add(0, Endpoint::Left, row(1., 0., 0., 1f64.next_up()))
            .unwrap();
        let point = RowPoint {
            r: grid.stages[0][0],
            at: 0,
            span: 1.,
            x: [1., 2.],
            mu: 0.02,
            fixed: [None, None],
        };
        assert!(point.fast(&mut [0.; 2]).is_none());
        assert!(point.compensated().is_none());
        assert!(point.exact(&mut [0.; 2]).is_ok());
    }

    #[test]
    fn offset_slacks_preserve_exact_mixed_and_cross_terms() {
        let span = 1.786918341656629e9;
        let x = [9.694204066935333e-14, 3.988446723501417e-19];
        let center = 4.072772293159784e-8;
        for (lo, hi) in [
            (center - 1e-15, center + 1.004e-15),
            (4.072772171781711e-8, 4.072772415486123e-8),
        ] {
            let mut grid = Grid::new(&[0., span / 2.], &[None, None]).unwrap();
            grid.add(
                0,
                Endpoint::Left,
                row(1355.769880826554, 420124.46458172007, lo, hi),
            )
            .unwrap();
            let point = RowPoint {
                r: grid.stages[0][0],
                at: 0,
                span,
                x,
                mu: 1e-6,
                fixed: [None, None],
            };
            assert!(point.fast(&mut [0.; 2]).is_none());
            assert!(point.exact(&mut [0.; 2]).is_ok());
        }

        let span = 9.292191527901361e-20;
        let x = [1.7872322928320874, 0.001940119342802465];
        let fixed = [Some(x[0]), None];
        let mut grid = Grid::new(&[0., span / 2.], &fixed).unwrap();
        grid.add(
            0,
            Endpoint::Right,
            row(
                81489.66047127063,
                -10.172160923911962,
                -1.5656470488630375e24,
                -1.5634037820010353e24,
            ),
        )
        .unwrap();
        let point = RowPoint {
            r: grid.stages[0][0],
            at: 1,
            span,
            x,
            mu: 1e-12,
            fixed,
        };
        let initial = [41.61683315813333, 1.3687171499950104];
        let mut cross = initial;
        assert!(point.fast(&mut cross).is_none());
        assert_eq!(cross, initial);
        point.exact(&mut cross).unwrap();
        assert_eq!(cross[1], -0.01116267090126577);
    }

    fn exact_active_block(grid: &Grid, mu: f64, i: usize) -> OwnedLinearization {
        FALLBACKS.set(0);
        let lin = grid
            .linearize(Options {
                mu,
                max_iterations: 200,
                ..Options::default()
            })
            .unwrap();
        assert!(FALLBACKS.get() > 0);
        let r = grid.stages[i][0];
        let point = RowPoint {
            r,
            at: usize::from(matches!(r.at, Endpoint::Right)),
            span: grid.spans[i],
            x: [lin.p.x[i], lin.p.x[i + 1]],
            mu,
            fixed: [grid.fixed[i], grid.fixed[i + 1]],
        };
        assert!(point.fast(&mut [0.; 2]).is_none());
        assert_eq!(lin.blocks[i].mixed, point.exact(&mut [0.; 2]).unwrap().0);
        lin
    }

    #[test]
    fn narrow_sliver_widening_and_one_sided_state_cancellation() {
        for (half, mu) in [(2e-7, 1e-5), (1e-7, 1e-6), (1e-3, 1e-6)] {
            let mut grid = Grid::new(&[0., 0.15, 0.30], &[Some(0.), None, Some(0.)]).unwrap();
            grid.add(0, Endpoint::Left, row(1., 0., 1. - half, 1. + half))
                .unwrap();
            grid.add(1, Endpoint::Left, row(1., 0., -2., 2.)).unwrap();
            let lin = exact_active_block(&grid, mu, 0);
            if half == 2e-7 {
                let mut d = lin.zeros();
                d.rows[0] = [0., 0., 1., -1.];
                let reference = 0.005999676941717434;
                assert!((lin.jvp(&d).unwrap().seconds / reference - 1.).abs() <= 8. * f64::EPSILON);
            }
        }
        let mut grid = Grid::new(&[0., 0.15, 0.30], &[Some(1.), None, Some(1.)]).unwrap();
        grid.add(0, Endpoint::Left, row(1., -3., 0., 10.)).unwrap();
        grid.add(1, Endpoint::Left, row(0., 1., 0., 1.9 + 3e-7))
            .unwrap();
        let lin = exact_active_block(&grid, 1e-9, 0);
        let v = lin
            .vjp(&Profile {
                x: vec![0.; 3],
                u: vec![0.; 2],
                seconds: 1.,
            })
            .unwrap();
        assert!((v.rows[0][0] / 0.00025420243672783855 - 1.).abs() <= 8. * f64::EPSILON);
    }

    #[test]
    fn small_mu_on_decimal_grid_preserves_active_column() {
        let nodes: Vec<_> = (0..=16).map(|i| i as f64 * 0.1).collect();
        let mut fixed = [None; 17];
        fixed[0] = Some(0.);
        fixed[16] = Some(0.);
        let mut grid = Grid::new(&nodes, &fixed).unwrap();
        for i in 0..16 {
            grid.add(i, Endpoint::Left, row(1., 0.3, -1., 1.)).unwrap();
        }
        let lin = exact_active_block(&grid, 1e-7, 5);
        let mut d = lin.zeros();
        d.rows[5][1] = 1.;
        let j = lin.jvp(&d).unwrap();
        assert!((j.x[4] / -8.949629600957514e-10 - 1.).abs() <= 8. * f64::EPSILON);
    }

    #[test]
    fn ordinary_four_lane_batches_need_no_exact_derivative_rows() {
        for step in [1. / 16., 0.1] {
            let nodes: Vec<_> = (0..=16).map(|i| i as f64 * step).collect();
            let mut fixed = [None; 17];
            fixed[0] = Some(0.);
            fixed[16] = Some(0.);
            for b in [0., 1e-15, 0.3] {
                for lane in 0..4 {
                    let mut grid = Grid::new(&nodes, &fixed).unwrap();
                    for i in 0..16 {
                        let upper = if i == 0 { 1. + lane as f64 / 16. } else { 1. };
                        grid.add(i, Endpoint::Left, row(1., b, -1., upper)).unwrap();
                    }
                    FALLBACKS.set(0);
                    solve(grid).linearize().unwrap();
                    assert_eq!(FALLBACKS.get(), 0, "step={step} b={b} lane={lane}");
                }
            }
        }
    }

    #[test]
    fn high_offset_and_cp39_active_rows_keep_exact_derivatives() {
        let mut grid = Grid::new(&[0., 0.5], &[Some(1.), None]).unwrap();
        grid.add(0, Endpoint::Left, row(1., 1e4, 1e4 - 1e-3, 1e4 + 1.004e-3))
            .unwrap();
        let lin = exact_active_block(&grid, 0.02, 0);
        let mut d = lin.zeros();
        d.rows[0][0] = 1.;
        assert!(
            (lin.jvp(&d).unwrap().x[1] / -9.278761892115402e-6 - 1.).abs() <= 8. * f64::EPSILON
        );

        let ds = 0.2;
        let mut grid = Grid::new(
            &[0., ds, 2. * ds, 3. * ds],
            &[Some(0.), None, None, Some(0.)],
        )
        .unwrap();
        let (small, large) = (2f64.powi(-12), 2f64.powi(15));
        grid.add(0, Endpoint::Left, row(2. * ds, 0., -small, small))
            .unwrap();
        grid.add(1, Endpoint::Right, row(1., -2.5, -20. * small, 20. * small))
            .unwrap();
        grid.add(2, Endpoint::Left, row(2. * ds, 0., -large, large))
            .unwrap();
        let lin = exact_active_block(&grid, 0.02, 0);
        let mut d = lin.zeros();
        d.rows.fill([0.1, 0.2, -0.3, 0.4]);
        assert!((lin.jvp(&d).unwrap().x[1] / 0.3992884224746174 - 1.).abs() <= 8. * f64::EPSILON);
    }
    #[test]
    fn uncertain_zero_mixed_entry_retries_rationals() {
        let mut grid = Grid::new(&[0., 0.5], &[None, None]).unwrap();
        grid.add(0, Endpoint::Left, row(1., 0.5, -0.5, 1.5))
            .unwrap();
        let point = RowPoint {
            r: grid.stages[0][0],
            at: 0,
            span: 1.,
            x: [1., 1.],
            mu: 0.02,
            fixed: [None, None],
        };
        assert!(point.certified_slacks().is_some());
        assert!(point.fast(&mut [0.; 2]).is_none());
        assert!(point.compensated().is_none());
        assert_eq!(point.exact(&mut [0.; 2]).unwrap().0[0][0], 0.);
    }

    #[test]
    fn certified_cruise_and_nonuniform_rows_match_rational_columns() {
        let mut worst = 0f64;
        let mut certified = 0;
        for n in [15, 17, 33, 65, 129] {
            for i in [0, n / 2, n - 1] {
                let node = |j| 0.5 * (1. - (std::f64::consts::PI * j as f64 / n as f64).cos());
                let span = 2. * (node(i + 1) - node(i));
                for (a, b) in [
                    (1., 0.),
                    (1., 1e-15),
                    (1., 0.3),
                    (
                        1. + 0.35 * (2.3 * node(i)).sin(),
                        0.25 * (3.1 * node(i)).cos(),
                    ),
                ] {
                    let mut grid = Grid::new(&[0., span / 2.], &[None, None]).unwrap();
                    grid.add(0, Endpoint::Left, row(a, b, -2., 2.)).unwrap();
                    for right in [1., 1f64.next_up(), 1. - span * b / a] {
                        let point = RowPoint {
                            r: grid.stages[0][0],
                            at: 0,
                            span,
                            x: [1., right],
                            mu: 0.02,
                            fixed: [None, None],
                        };
                        let (reference, _) = point.exact(&mut [0.; 2]).unwrap();
                        let (actual, _) = point.compensated().unwrap();
                        for (&v, &e) in actual.iter().flatten().zip(reference.iter().flatten()) {
                            if e == 0. {
                                assert_eq!(v, e);
                            } else {
                                worst = worst.max(((v - e) / e).abs());
                            }
                        }
                        certified += 1;
                    }
                }
            }
        }
        println!("certified={certified} max_relative={worst:e}");
        assert!(worst <= 8. * f64::EPSILON);
    }
}
