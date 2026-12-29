use super::{rows::*, *};
use crate::pentadiag::Bands;

type Failure = (Status, &'static str);
const ACCURACY: Failure = (Status::InsufficientAccuracy, "unreliable Newton system");
const STALLED: Failure = (Status::Unresolved, "line search or iteration limit");

struct Solver<'a> {
    s: &'a Spec,
    p: &'a [f64],
    diag: Diagnostics,
    scratch: &'a mut Bands,
}
impl Spec {
    pub fn solve(&self, input: Inputs) -> Result<Prepared, JerkError> {
        input.validate(self)?;
        Ok(run(Arc::new(self.clone()), input, &mut Bands::default()))
    }
}
pub(super) fn run(spec: Arc<Spec>, input: Inputs, scratch: &mut Bands) -> Prepared {
    let mut solver = Solver {
        s: &spec,
        p: input.params,
        diag: Diagnostics::default(),
        scratch,
    };
    let mut output = vec![0.; spec.output_len()];
    let outcome = input
        .validate(&spec)
        .map_err(|_| (Status::InvalidInput, "invalid parameters"))
        .and_then(|_| spec.check(input))
        .and_then(|_| solver.solve(&mut output));
    let (status, reason, factor) = match outcome {
        Ok(f) => (Status::Ok, "strict sampled solution", f),
        Err((status, reason)) => {
            output.fill(0.);
            (status, reason, None)
        }
    };
    let result = Solution {
        status,
        reason,
        model: spec.options.model,
        mu: spec.options.mu,
        diagnostics: solver.diag,
        output,
    };
    Prepared {
        spec,
        params: if factor.is_some() {
            input.params.to_vec()
        } else {
            Vec::new()
        },
        result,
        factor,
    }
}
impl<'a> Solver<'a> {
    fn point<'b>(&self, x: &'b [f64], stage: Stage<'b>) -> Point<'b>
    where
        'a: 'b,
    {
        Point {
            s: self.s,
            p: self.p,
            x,
            stage,
        }
    }
    fn seed(&mut self, stage: Stage) -> Result<Vec<f64>, Failure> {
        let s = self.s;
        let mut x = vec![0.; s.n()];
        for i in [0, s.n() - 1] {
            x[i] = self.p[s.boundary(i).unwrap()].powi(2);
        }
        if matches!(stage, Stage::Cap) {
            for i in 1..s.n() - 1 {
                if s.free[i].is_some() && self.point(&x, stage).cap(i).0 == 0. {
                    return Err((Status::InsufficientAccuracy, "missing finite cap"));
                }
            }
        }
        let mut beta = s.options.beta;
        let mut initial = Vec::new();
        for attempt in 0..=64 {
            let mut left = 0;
            for right in 1..s.n() {
                if s.free[right].is_some() {
                    continue;
                }
                for i in left + 1..right {
                    let a = s.s[i] - s.s[left];
                    let b = s.s[right] - s.s[i];
                    x[i] = (b * x[left] + a * x[right]) / (a + b) + beta * a * b;
                }
                left = right;
            }
            if attempt == 0 {
                initial = x.clone();
            }
            if let Some(sys) = self
                .point(&x, stage)
                .system(None, std::mem::take(self.scratch))
            {
                *self.scratch = sys.h;
                return Ok(x);
            }
            beta = if attempt == 63 { 0. } else { beta * 0.25 };
        }
        self.restore(initial, stage)
    }
    fn restore(&mut self, mut x: Vec<f64>, stage: Stage) -> Result<Vec<f64>, Failure> {
        for power in 4..=12 {
            let delta = Some(10f64.powi(-power));
            for _ in 0..40 {
                self.diag.restoration_iterations += 1;
                let tangent = if matches!(stage, Stage::Exact) {
                    Stage::Restore(&x)
                } else {
                    stage
                };
                let pt = self.point(&x, tangent);
                let sys = pt.system(delta, Bands::default()).ok_or(ACCURACY)?;
                let shift = 1e-10 * sys.h.norm().max(1.);
                let value = sys.value;
                let factor = sys.h.factor(shift).ok_or(ACCURACY)?;
                let rhs = sys.g.iter().map(|g| -g).collect::<Vec<_>>();
                let (step, _) = factor
                    .solve(&rhs, |v, out| pt.apply(delta, shift, v, out))
                    .ok_or(ACCURACY)?;
                let mut accepted = None;
                for j in 0..55 {
                    let trial = self.advance(&x, &step, 0.5_f64.powi(j));
                    if !self.positive(&trial) {
                        continue;
                    }
                    if self
                        .point(&trial, tangent)
                        .value(delta)
                        .is_some_and(|v| v < value)
                    {
                        if self.point(&trial, stage).value(None).is_some() {
                            return Ok(trial);
                        }
                        accepted = Some(trial);
                        break;
                    }
                }
                if let Some(trial) = accepted {
                    x = trial
                } else {
                    break;
                }
            }
        }
        Err((Status::Unresolved, "no strict seed"))
    }
    fn positive(&self, x: &[f64]) -> bool {
        x.iter()
            .zip(&self.s.free)
            .all(|(&v, k)| v.is_finite() && (k.is_none() || v > 0.))
    }
    fn advance(&self, x: &[f64], step: &[f64], eta: f64) -> Vec<f64> {
        x.iter()
            .zip(&self.s.free)
            .map(|(&v, k)| k.map_or(v, |i| eta.mul_add(step[i], v)))
            .collect()
    }
    fn direction(
        &mut self,
        pt: Point,
        mut sys: System,
        stationary: bool,
    ) -> Result<Option<(Vec<f64>, f64)>, Failure> {
        let size = sys.h.norm();
        let min = sys.h.0.iter().map(|r| r[0]).fold(0., f64::min);
        let rhs = sys.g.iter().map(|v| -v).collect::<Vec<_>>();
        let mut shift = 0.;
        for _ in 0..12 {
            if let Some(f) = sys.h.factor(shift) {
                if let Some((step, res)) = f.solve(&rhs, |v, y| pt.apply(None, shift, v, y)) {
                    self.diag.linear_residual = res;
                    *self.scratch = f.into_bands();
                    if stationary && shift == 0. && pt.small_step(&step) {
                        return Ok(None);
                    }
                    let slope = sys.g.iter().zip(&step).map(|(a, b)| a * b).sum::<f64>();
                    if slope < 0. && slope.is_finite() {
                        return Ok(Some((step, slope)));
                    }
                }
            }
            if !matches!(pt.stage, Stage::Exact) || shift > size {
                return Err(ACCURACY);
            }
            shift = if shift == 0. {
                1e-8 * size - min
            } else {
                shift * 10.
            };
            self.diag.shifts += 1;
            sys = pt.system(None, Bands::default()).ok_or(ACCURACY)?;
        }
        Err(ACCURACY)
    }
    fn newton(&mut self, x: &mut Vec<f64>, stage: Stage, tol: f64) -> Result<(), Failure> {
        let warm = matches!(stage, Stage::Frozen(_));
        for _ in 0..100 {
            let point = self.point(x, stage);
            let sys = point
                .system(None, std::mem::take(self.scratch))
                .ok_or(ACCURACY)?;
            let residual = sys.residual();
            if !warm {
                self.diag.residual = residual;
            }
            if warm && residual <= tol {
                *self.scratch = sys.h;
                return Ok(());
            }
            let value = sys.value;
            let Some((step, slope)) = self.direction(point, sys, residual <= tol)? else {
                return Ok(());
            };
            if warm {
                self.diag.warm_iterations += 1
            } else {
                self.diag.iterations += 1
            }
            let true_value = if warm {
                Some(self.point(x, Stage::Exact).value(None).ok_or(ACCURACY)?)
            } else {
                None
            };
            let mut eta = point.fraction(&step);
            let mut accepted = None;
            for _ in 0..55 {
                let trial = self.advance(x, &step, eta);
                if trial == *x {
                    break;
                }
                if let Some(next) = self
                    .point(&trial, stage)
                    .system(None, std::mem::take(self.scratch))
                {
                    let change = next.value - value;
                    let armijo = 1e-4 * eta * slope;
                    let near = 32. * f64::EPSILON * (1. + value.abs());
                    let descent = if change.abs() <= near {
                        next.residual() < residual || (change < 0. && change <= armijo)
                    } else {
                        change <= armijo
                    };
                    *self.scratch = next.h;
                    if descent
                        && true_value.is_none_or(|v| {
                            self.point(&trial, Stage::Exact)
                                .value(None)
                                .is_some_and(|b| b < v)
                        })
                    {
                        accepted = Some(trial);
                        break;
                    }
                }
                eta *= 0.5;
                self.diag.backtracks += 1;
            }
            *x = accepted.ok_or(if residual < 1e-6 { ACCURACY } else { STALLED })?;
        }
        Err(STALLED)
    }
    fn solve(&mut self, out: &mut [f64]) -> Result<Option<Factor>, Failure> {
        let options = self.s.options;
        let stage = Stage::target(options.model);
        let mut x = self.seed(stage)?;
        if options.model == Model::CThenB {
            for _ in 0..40 {
                let anchor = x.clone();
                if self
                    .point(&x, Stage::Exact)
                    .system(None, Bands::default())
                    .ok_or(ACCURACY)?
                    .residual()
                    <= 1e-5
                {
                    break;
                }
                self.diag.anchors += 1;
                let inner = self.newton(&mut x, Stage::Frozen(&anchor), 1e-10);
                if inner.is_err() {
                    self.diag.inexact_anchors += 1;
                }
                if x == anchor {
                    break;
                }
            }
        }
        let tol = options
            .tolerance
            .unwrap_or(if self.s.count > 15 { 1e-10 } else { 2e-12 });
        self.newton(&mut x, stage, tol)?;
        let pt = self.point(&x, stage);
        let sys = pt
            .system(None, std::mem::take(self.scratch))
            .ok_or(ACCURACY)?;
        self.diag.residual = sys.residual();
        if sys.residual() > tol {
            return Err(ACCURACY);
        }
        self.diag.objective = sys.value;
        self.diag.minimum_scaled(&sys);
        let f = sys.h.factor(0.).ok_or(ACCURACY)?;
        let rhs = sys.g.iter().map(|g| -g).collect::<Vec<_>>();
        let (step, res) = f
            .solve(&rhs, |v, y| pt.apply(None, 0., v, y))
            .ok_or(ACCURACY)?;
        self.diag.linear_residual = res;
        if !pt.small_step(&step) {
            return Err(ACCURACY);
        }
        self.diag.min_pivot = f.pivot;
        self.diag.condition = f.condition(false);
        self.diag.scaled_condition = f.condition(true);
        if !pt.replay(out) {
            return Err((Status::InsufficientAccuracy, "physical replay"));
        }
        self.diag.sensitivity_error = if [self.diag.condition, self.diag.scaled_condition]
            .iter()
            .any(|&k| !k.is_finite() || k > 1e12)
        {
            Some("ill-conditioned Hessian")
        } else if matches!(stage, Stage::Cap)
            && (1..self.s.n() - 1).any(|i| self.s.free[i].is_some() && pt.cap(i).2)
        {
            Some("tied velocity cap")
        } else {
            None
        };
        Ok(self.diag.sensitivity_error.is_none().then_some(f))
    }
}
impl Diagnostics {
    fn minimum_scaled(&mut self, sys: &System) {
        self.min_slack = sys.minimum;
        self.scaled_residual = sys
            .g
            .iter()
            .zip(&sys.h.0)
            .map(|(g, r)| g.abs() / r[0].sqrt())
            .fold(0., f64::max);
    }
}
impl Point<'_> {
    fn small_step(self, step: &[f64]) -> bool {
        self.x
            .iter()
            .zip(&self.s.free)
            .all(|(&x, k)| k.is_none_or(|i| step[i].abs() <= 1e-10 * x.abs().max(1.)))
    }
    pub fn sample(self, duration: f64) -> (usize, f64) {
        let target = self.s.options.fraction * duration;
        let mut start = 0.;
        for i in 0..self.s.n() - 1 {
            let end = start + self.s.span(i) / (self.speed(i) + self.speed(i + 1));
            if target <= end || i == self.s.n() - 2 {
                return (i, target - start);
            }
            start = end;
        }
        unreachable!()
    }
    fn replay(self, out: &mut [f64]) -> bool {
        let Self { s, p, x, .. } = self;
        let n = s.n();
        out[1..=n].copy_from_slice(x);
        let mut time = Sum::default();
        for i in 0..n {
            let v = self.speed(i);
            for j in 0..s.d {
                if (p[s.jet(i, j)[0]] * v).abs() >= p[j] {
                    return false;
                }
            }
            if i + 1 < n {
                let u = (x[i + 1] - x[i]) / s.span(i);
                out[n + 1 + i] = u;
                time.add(s.span(i) / (v + self.speed(i + 1)));
                for k in [i, i + 1] {
                    for j in 0..s.d {
                        let [q, r, _] = s.jet(k, j).map(|idx| p[idx]);
                        if (q * u + r * x[k]).abs() >= p[s.d + j] {
                            return false;
                        }
                    }
                }
            }
        }
        for i in 1..n - 1 {
            let l = s.span(i - 1);
            let r = s.span(i);
            let b = 4. * (out[n + 1 + i] - out[n + i]) / (l + r);
            let m = (r * out[n + i] + l * out[n + 1 + i]) / (l + r);
            for j in 0..s.d {
                let [q, r, k] = s.jet(i, j).map(|idx| p[idx]);
                let a = q * b + 3. * r * m + k * x[i];
                let jerk = self.speed(i) * a;
                let limit = p[2 * s.d + j];
                if jerk.abs() >= limit || limit * limit - x[i] * a * a <= 0. {
                    return false;
                }
                out[2 * n + (i - 1) * s.d + j] = jerk;
            }
        }
        out[0] = time.value;
        let (i, tau) = self.sample(out[0]);
        out[out.len() - 1] = s.s[i] + self.speed(i) * tau + 0.5 * out[n + 1 + i] * tau * tau;
        out.iter().all(|v| v.is_finite())
    }
}
