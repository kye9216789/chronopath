use super::{rows::*, *};
use crate::pentadiag::Bands;

type Failure = (Status, &'static str);
const ACCURACY: Failure = (Status::InsufficientAccuracy, "unreliable Newton system");
const STALLED: Failure = (Status::Unresolved, "line search or iteration limit");

struct Solver<'a> {
    s: &'a Spec,
    auto: bool,
    intervals: &'a [[f64; 2]],
    p: &'a [f64],
    diag: Diagnostics,
    scratch: &'a mut Bands,
}
impl Spec {
    pub fn solve_auto(&self, input: Inputs) -> Result<AutoSolution, JerkError> {
        input.validate(self)?;
        Ok(run_auto(self, input, &mut Bands::default()))
    }
    pub fn solve(&self, input: Inputs) -> Result<Prepared, JerkError> {
        input.validate(self)?;
        Ok(run(Arc::new(self.clone()), input, &mut Bands::default()))
    }
}
pub(super) fn run(mut spec: Arc<Spec>, input: Inputs, scratch: &mut Bands) -> Prepared {
    let checked = input
        .validate(&spec)
        .map_err(|_| (Status::InvalidInput, "invalid parameters"))
        .and_then(|_| {
            if spec.pack.layout().endpoints.contains(&EndpointKind::Box) {
                Arc::make_mut(&mut spec).resolve(input.params);
            }
            spec.check(input)
        });
    let mut solver = Solver {
        intervals: checked.as_deref().unwrap_or_default(),
        s: &spec,
        auto: false,
        p: input.params,
        diag: Diagnostics::default(),
        scratch,
    };
    let mut output = vec![0.; spec.output_len()];
    let outcome = checked
        .as_ref()
        .map_err(|e| *e)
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
        let ends = [0, s.n() - 1];
        for i in ends {
            if let Some(k) = s.boundary(i) {
                x[i] = self.p[k].powi(2)
            }
        }
        let targets = ends.map(|i| {
            if s.free[i].is_none() {
                return x[i];
            }
            let [lo, hi] = self.intervals[i];
            let other = x[s.n() - 1 - i];
            let [floor, ceiling] = s.bounds(self.p, i);
            if lo < other && other < hi && other > floor * floor && other < ceiling * ceiling {
                other
            } else if hi.is_finite() {
                lo + 0.5 * (hi - lo)
            } else {
                lo + lo.max(1.)
            }
        });
        if matches!(stage, Stage::Cap) {
            for i in 1..s.n() - 1 {
                let alpha = self.point(&x, stage).cap(i).0;
                if s.center(i) && (!alpha.is_finite() || alpha == 0.) {
                    return Err((Status::InsufficientAccuracy, "missing finite cap"));
                }
            }
        }
        let mut beta = s.options.beta;
        let mut initial = Vec::new();
        let mut scale = 1.;
        for attempt in 0..=64 {
            for (i, target) in ends.into_iter().zip(targets) {
                if s.free[i].is_some() {
                    let lo = s.bounds(self.p, i)[0].powi(2);
                    x[i] = lo + (target - lo) * scale;
                }
            }
            let mut left = 0;
            for right in 1..s.n() {
                if s.center(right) {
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
            scale *= 0.25;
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
                    if shift == 0.
                        && if self.auto && !matches!(pt.stage, Stage::Frozen(_)) {
                            pt.centered(&sys.g, &step)
                        } else {
                            stationary && pt.small_step(&step)
                        }
                    {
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
        let x = self.initialize(stage)?;
        Ok(self.target(x, stage, out)?.0)
    }
    fn initialize(&mut self, stage: Stage) -> Result<Vec<f64>, Failure> {
        let options = self.s.options;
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
        Ok(x)
    }
    fn target(
        &mut self,
        mut x: Vec<f64>,
        stage: Stage,
        out: &mut [f64],
    ) -> Result<(Option<Factor>, f64, f64), Failure> {
        let options = self.s.options;
        let tol = options
            .tolerance
            .unwrap_or(if self.s.count > 15 { 1e-10 } else { 2e-12 });
        self.newton(&mut x, stage, tol)?;
        let pt = self.point(&x, stage);
        let sys = pt
            .system(None, std::mem::take(self.scratch))
            .ok_or(ACCURACY)?;
        self.diag.residual = sys.residual();
        if !self.auto && sys.residual() > tol {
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
        let centered = if self.auto {
            pt.centered(&sys.g, &step)
        } else {
            pt.small_step(&step)
        };
        if !centered {
            return Err(ACCURACY);
        }
        self.diag.min_pivot = f.pivot;
        self.diag.condition = f.condition(false);
        self.diag.scaled_condition = f.condition(true);
        if self.auto && !self.diag.scaled_residual.is_finite() {
            return Err(ACCURACY);
        }
        if self.auto
            && [self.diag.condition, self.diag.scaled_condition]
                .iter()
                .any(|&k| !k.is_finite() || k > 1e11)
        {
            return Err(CONDITION);
        }
        let mut margin = 1.;
        if !pt.replay(out, &mut margin, self.auto) {
            return Err(REPLAY);
        }
        if self.auto {
            *self.scratch = f.into_bands();
            let mut gap = self.s.terms() * options.mu;
            if matches!(stage, Stage::Cap) {
                for (i, k) in self.s.free.iter().enumerate() {
                    if let Some(k) = k {
                        let g = sys.g[*k];
                        let upper = if self.s.fixed_ends() {
                            pt.cap(i).0.recip().powi(2)
                        } else {
                            self.intervals[i][1]
                        };
                        let lower = self.s.bounds(self.p, i)[0].powi(2);
                        if !upper.is_finite() {
                            return Err(ACCURACY);
                        }
                        gap += (g * (x[i] - lower)).max(g * (x[i] - upper));
                    }
                }
            }
            let ratio = gap / out[0];
            if !ratio.is_finite() || ratio < 0. || margin <= 0. {
                return Err(REPLAY);
            }
            return Ok((None, ratio, margin));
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
        Ok((self.diag.sensitivity_error.is_none().then_some(f), 0., 0.))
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
    fn centered(self, g: &[f64], step: &[f64]) -> bool {
        if !self
            .x
            .iter()
            .zip(&self.s.free)
            .all(|(&x, k)| k.is_none_or(|i| step[i].abs() / x <= 1e-9))
        {
            return false;
        }
        let mut time = Sum::default();
        for i in 0..self.s.n() - 1 {
            time.add(self.s.span(i) / (self.speed(i) + self.speed(i + 1)))
        }
        let decrement = -g.iter().zip(step).map(|(a, b)| a * b).sum::<f64>() / time.value;
        time.value.is_finite() && time.value > 0. && (0. ..=1e-16).contains(&decrement)
    }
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
    fn replay(self, out: &mut [f64], margin: &mut f64, auto: bool) -> bool {
        let Self { s, p, x, .. } = self;
        let n = s.n();
        out[1..=n].copy_from_slice(x);
        let mut time = Sum::default();
        for i in 0..n {
            let v = self.speed(i);
            if auto && v > 0. && x[i] == 0. {
                return false;
            }
            if s.free[i].is_some() && s.endpoint(i).is_some() {
                let [lo, hi] = s.bounds(p, i);
                if v <= lo || v >= hi || x[i] <= lo * lo || x[i] >= hi * hi {
                    return false;
                }
                *margin = margin.min((v - lo) / v);
                if hi.is_finite() {
                    *margin = margin.min((hi - v) / hi)
                }
            }
            for j in 0..s.d {
                let limit = p[s.pack.velocity(i, j)];
                let speed = (p[s.jet(i, j)[0]] * v).abs();
                if auto {
                    *margin = margin.min(1. - speed / limit);
                    let slack = limit * limit - p[s.jet(i, j)[0]].powi(2) * x[i];
                    if !slack.is_finite() || slack <= 0. {
                        return false;
                    }
                }
                if speed >= limit {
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
                        let acc = (q * u + r * x[k]).abs();
                        if auto {
                            *margin = margin.min(1. - acc / p[s.pack.acceleration(j)]);
                        }
                        if acc >= p[s.pack.acceleration(j)] || (auto && !acc.is_finite()) {
                            return false;
                        }
                    }
                }
            }
        }
        for i in 1..n - 1 {
            if !s.center(i) {
                out[2 * n + (i - 1) * s.d..2 * n + i * s.d].fill(0.);
                continue;
            }
            let l = s.span(i - 1);
            let r = s.span(i);
            let b = 4. * (out[n + 1 + i] - out[n + i]) / (l + r);
            let m = (r * out[n + i] + l * out[n + 1 + i]) / (l + r);
            for j in 0..s.d {
                let [q, r, k] = s.jet(i, j).map(|idx| p[idx]);
                let a = q * b + 3. * r * m + k * x[i];
                let jerk = self.speed(i) * a;
                let limit = p[s.pack.jerk(j)];
                let slack = limit * limit - x[i] * a * a;
                if auto {
                    *margin = margin.min(1. - jerk.abs() / limit);
                }
                if jerk.abs() >= limit || slack <= 0. || (auto && !slack.is_finite()) {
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

const CONDITION: Failure = (Status::InsufficientAccuracy, "ill-conditioned Hessian");
const REPLAY: Failure = (Status::InsufficientAccuracy, "physical replay");

impl Spec {
    fn terms(&self) -> f64 {
        let c = if self.options.model == Model::A { 2 } else { 1 };
        let centers = (1..self.n() - 1).filter(|&i| self.center(i)).count();
        let boxes = [0, self.n() - 1]
            .into_iter()
            .filter(|&i| {
                self.free[i].is_some() && matches!(self.endpoint(i), Some((EndpointKind::Box, _)))
            })
            .count();
        (self.count + boxes + self.d * (self.n() + 4 * (self.n() - 1) + c * centers)) as f64
    }
    fn scales(&self, p: &[f64]) -> Result<(f64, f64), Failure> {
        let mut w = vec![1.; self.n()];
        let mut pins = (0..self.n()).filter(|&i| self.free[i].is_none());
        if let Some(first) = pins.next() {
            let mut left = first;
            w[first] = 0.;
            for right in pins {
                for (i, v) in w.iter_mut().enumerate().take(right).skip(left + 1) {
                    *v = 4. * (self.s[i] - self.s[left]) * (self.s[right] - self.s[i]);
                }
                w[right] = 0.;
                left = right;
            }
            for (pin, tip) in [(first, 0), (left, self.n() - 1)] {
                let length = (self.s[pin] - self.s[tip]).abs();
                for (i, v) in w
                    .iter_mut()
                    .enumerate()
                    .take(pin.max(tip) + 1)
                    .skip(pin.min(tip))
                {
                    let a = (self.s[i] - self.s[pin]).abs();
                    *v = a * (2. * length - a);
                }
            }
        }
        let stage = Stage::target(self.options.model);
        let pt = Point {
            s: self,
            p,
            x: &w,
            stage,
        };
        let mut tau = 0_f64;
        let mut include = |v: f64| {
            tau = if v.is_finite() {
                tau.max(v)
            } else {
                f64::INFINITY
            }
        };
        let mut time = Sum::default();
        for i in 0..self.n() {
            if i + 1 < self.n() {
                time.add(self.span(i) / (w[i].sqrt() + w[i + 1].sqrt()));
                let u = (w[i + 1] - w[i]) / self.span(i);
                for k in [i, i + 1] {
                    for j in 0..self.d {
                        let [q, r, _] = self.jet(k, j).map(|a| p[a]);
                        include(((q * u + r * w[k]).abs() / p[self.pack.acceleration(j)]).sqrt());
                    }
                }
            }
            if self.free[i].is_none() {
                continue;
            }
            let alpha = pt.cap(i).0;
            include(alpha * w[i].sqrt());
            if !self.center(i) {
                let hi = self.bounds(p, i)[1];
                if hi.is_finite() {
                    include(w[i].sqrt() / hi)
                }
                continue;
            }
            if matches!(stage, Stage::Cap) && alpha == 0. {
                return Err((Status::InsufficientAccuracy, "missing finite cap"));
            }
            let basis = Stencil::new(self, i).basis([w[i - 1], w[i], w[i + 1]]);
            for j in 0..self.d {
                let l = dot(basis, self.jet(i, j).map(|a| p[a])).abs();
                let limit = p[self.pack.jerk(j)];
                include(if matches!(stage, Stage::Cap) {
                    (l / (limit * alpha)).sqrt()
                } else {
                    (w[i].sqrt() * l / limit).cbrt()
                });
            }
        }
        let mu = tau * time.value / (8. * self.terms());
        let beta = 2. / tau / tau;
        if [mu, beta].iter().all(|a| a.is_finite() && *a > 0.) {
            Ok((mu, beta))
        } else {
            Err(ACCURACY)
        }
    }
}

pub(super) fn run_auto(s: &Spec, input: Inputs, scratch: &mut Bands) -> AutoSolution {
    let mut result = AutoSolution::empty(s);
    let mut local = s.clone();
    let scales = input
        .validate(s)
        .map_err(|_| (Status::InvalidInput, "invalid parameters"))
        .and_then(|_| {
            local.resolve(input.params);
            let intervals = local.check(input)?;
            if local.options.model == Model::A
                && !local.fixed_ends()
                && intervals
                    .iter()
                    .zip(&local.free)
                    .any(|(range, k)| k.is_some() && !range[1].is_finite())
            {
                return Err((Status::InsufficientAccuracy, "no finite gap bound"));
            }
            Ok((local.scales(input.params)?, intervals))
        });
    let ((mu, beta), intervals) = match scales {
        Ok(scales) => scales,
        Err((status, reason)) => {
            result.status = status;
            result.reason = reason;
            return result;
        }
    };
    local.options.beta = beta;
    let stage = Stage::target(local.options.model);
    let mut diag = Diagnostics::default();
    result.continue_with(
        mu,
        |mu, previous, out| {
            local.options.mu = mu;
            let mut solver = Solver {
                s: &local,
                intervals: &intervals,
                p: input.params,
                diag: std::mem::take(&mut diag),
                scratch,
                auto: true,
            };
            let seed = match previous {
                Some(x) => Ok(x.to_vec()),
                None => solver.initialize(stage),
            };
            let attempt = seed.and_then(|x| solver.target(x, stage, out));
            diag = solver.diag;
            attempt.map(|(_, gap, margin)| {
                [
                    diag.residual,
                    diag.scaled_residual,
                    diag.linear_residual,
                    diag.min_slack,
                    diag.min_pivot,
                    diag.condition,
                    diag.scaled_condition,
                    diag.objective,
                    gap,
                    margin,
                ]
            })
        },
        s.n(),
    );
    result.diagnostics[..7].copy_from_slice(
        &[
            diag.iterations,
            diag.warm_iterations,
            diag.anchors,
            diag.inexact_anchors,
            diag.restoration_iterations,
            diag.shifts,
            diag.backtracks,
        ]
        .map(|v| v as f64),
    );
    result
}

impl AutoSolution {
    fn empty(s: &Spec) -> Self {
        let mut result = Self {
            status: Status::InsufficientAccuracy,
            reason: "no checkpoint",
            model: s.options.model,
            output: vec![0.; s.output_len()],
            diagnostics: [0.; AUTO_DIAGNOSTICS],
        };
        result.diagnostics[15] = 1.;
        result.diagnostics[23] = 7.;
        result
    }
    fn continue_with(
        &mut self,
        initial: f64,
        mut attempt: impl FnMut(f64, Option<&[f64]>, &mut [f64]) -> Result<[f64; 10], Failure>,
        n: usize,
    ) {
        let mut trial = vec![0.; self.output.len()];
        let mut mu = initial;
        let mut retry = false;
        let mut stable = false;
        let d = &mut self.diagnostics;
        for _ in 0..12 {
            if mu < initial / 65536. || mu == 0. {
                d[23] = 5.;
                return;
            }
            d[18] += 1.;
            let previous = (d[17] > 0.).then_some(&self.output[1..=n]);
            let candidate = attempt(mu, previous, &mut trial);
            let failure = match candidate {
                Err((status, reason)) if previous.is_none() => {
                    self.status = status;
                    self.reason = reason;
                    return;
                }
                Err(CONDITION) => 1.,
                Err(REPLAY) => 3.,
                Err(_) => 2.,
                Ok(_) if previous.is_some() && trial[0] > self.output[0] * (1. + 1e-9) => 4.,
                Ok(values) => {
                    let change = if previous.is_some() {
                        (trial[0] - self.output[0]).abs() / trial[0]
                    } else {
                        0.
                    };
                    let small = previous.is_some() && change <= 0.0025;
                    std::mem::swap(&mut self.output, &mut trial);
                    self.status = Status::Ok;
                    self.reason = "strict sampled solution";
                    d[7..15].copy_from_slice(&values[..8]);
                    d[16] = mu;
                    d[17] += 1.;
                    d[19] = values[8];
                    d[20] = change;
                    d[21] = values[9];
                    if stable && small && d[19] <= 0.0025 {
                        d[22] = 1.;
                        d[23] = 0.;
                        return;
                    }
                    stable = small;
                    retry = false;
                    mu *= 0.25;
                    continue;
                }
            };
            if retry {
                d[23] = failure;
                return;
            }
            retry = true;
            mu = d[16] * 0.5;
        }
        d[23] = 6.;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn atomic_auto_retries() {
        let s = Spec::new(&[0., 0.5, 1.], 1, &[], Options::default()).unwrap();
        for (code, error) in [
            (1, Some(CONDITION)),
            (2, Some(STALLED)),
            (3, Some(REPLAY)),
            (4, None),
        ] {
            let mut record = AutoSolution::empty(&s);
            let mut schedule = vec![];
            record.continue_with(
                1.,
                |mu, x, out| {
                    schedule.push(mu);
                    if let Some(x) = x {
                        assert_eq!(x, [0., 0.5, 0.]);
                        out.fill(2.);
                        if let Some(failure) = error {
                            return Err(failure);
                        }
                        return Ok([99.; 10]);
                    }
                    out[..4].copy_from_slice(&[1., 0., 0.5, 0.]);
                    Ok([0.25; 10])
                },
                3,
            );
            assert_eq!(schedule, [1., 0.25, 0.5]);
            assert!(record.feasible() && !record.converged());
            assert_eq!(record.output, [1., 0., 0.5, 0., 0., 0., 0., 0.]);
            assert_eq!(record.diagnostics[7..15], [0.25; 8]);
            assert_eq!(
                record.diagnostics[16..],
                [1., 1., 3., 0.25, 0., 0.25, 0., code as f64]
            );
        }
        let mut record = AutoSolution::empty(&s);
        record.continue_with(
            1.,
            |_, _, out| {
                out.fill(f64::NAN);
                Err(STALLED)
            },
            3,
        );
        assert_eq!(record.status, Status::Unresolved);
        assert_eq!(record.diagnostics[23], 7.);
        assert_eq!(record.output, [0.; 8]);
        let mut record = AutoSolution::empty(&s);
        let mut schedule = vec![];
        record.continue_with(
            1.,
            |mu, _, out| {
                schedule.push(mu);
                if mu == 0.25 {
                    return Err(REPLAY);
                }
                out[0] = 1.;
                Ok([0.001; 10])
            },
            3,
        );
        assert_eq!(schedule, [1., 0.25, 0.5, 0.125]);
        assert!(record.converged());
        assert_eq!(record.diagnostics[17..19], [3., 4.]);
    }
}
