//! Structured Newton steps for the finite-grid log barrier.
use crate::{
    grid::{Adjacent, Grid},
    interior::{PhaseFailure, Problem, number},
    ldlt::Ldlt,
};
use implicit::stage_hessian;

#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub mu: f64,
    pub tolerance: f64,
    pub max_iterations: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            mu: 1e-3,
            tolerance: 1e-9,
            max_iterations: 100,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failure {
    Phase(PhaseFailure),
    InvalidOptions,
    InvalidInput,
    Numerical,
    IllConditioned,
    Unbounded,
}
impl From<PhaseFailure> for Failure {
    fn from(e: PhaseFailure) -> Self {
        Self::Phase(e)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Converged,
    IterationLimit,
    Stalled,
}

#[derive(Debug, Clone)]
pub struct Solution {
    pub objective: f64,
    pub(crate) custom: bool,
    pub x: Vec<f64>,
    pub seconds: f64,
    pub mu: f64,
    pub inequalities: usize,
    pub status: Status,
    pub iterations: usize,
    pub backtracks: usize,
    pub min_slack: Option<f64>,
    pub residual_inf: f64,
    pub scaled_residual: f64,
    pub max_condition: f64,
    pub max_linear_residual: f64,
}

struct Constraint {
    i: usize,
    row: Adjacent,
    derivative: [f64; 2],
}
struct System {
    g: Vec<f64>,
    diag: Vec<f64>,
    off: Vec<f64>,
    scale: Vec<f64>,
    seconds: f64,
}
impl System {
    fn accumulate(&mut self, i: usize, grad: f64, curvature: f64) {
        self.accumulate_with_error(i, grad, curvature);
    }
    fn accumulate_with_error(&mut self, i: usize, grad: f64, curvature: f64) -> f64 {
        let (sum, error) = implicit::Compensated::sum(self.g[i], grad);
        self.g[i] = sum;
        self.scale[i] += grad.abs();
        self.diag[i] += curvature;
        error
    }
    fn symmetric_gauss_seidel(&self, x: &[f64]) -> Vec<f64> {
        let mut y = x.to_vec();
        for i in (0..x.len()).chain((0..x.len()).rev()) {
            let mut g = self.g[i];
            if i > 0 {
                g = self.off[i - 1].mul_add(y[i - 1] - x[i - 1], g);
            }
            if i + 1 < x.len() {
                g = self.off[i].mul_add(y[i + 1] - x[i + 1], g);
            }
            y[i] = x[i] - g / self.diag[i];
        }
        y
    }
    fn residual(&self) -> (f64, f64) {
        let mut absolute = 0f64;
        let mut relative = 0f64;
        for (&g, &s) in self.g.iter().zip(&self.scale) {
            absolute = absolute.max(g.abs());
            if s > 0. {
                relative = relative.max(g.abs() / s);
            }
        }
        (absolute, relative)
    }
}
#[derive(Debug, Clone)]
pub struct QuadraticCost {
    pub time_weight: f64,
    pub stages: Vec<[f64; 5]>,
}
impl QuadraticCost {
    pub fn is_minimum_time(&self) -> bool {
        self.time_weight == 1. && self.stages.as_flattened().iter().all(|&x| x == 0.)
    }
    pub fn valid(&self, n: usize) -> bool {
        use crate::grid::q;
        self.time_weight.is_finite()
            && self.time_weight >= 0.
            && self.stages.len() == n
            && self.stages.iter().all(|r| {
                let [a, b, c, _, _] = *r;
                if !r.iter().all(|x| x.is_finite()) || a < 0. || c < 0. {
                    return false;
                }
                let ac = a * c;
                let bb = b * b;
                if ac != bb {
                    return ac > bb;
                }
                if b == 0. {
                    return true;
                }
                q(a) * q(c) >= q(b) * q(b)
            })
    }
}
struct Iterate {
    mu: f64,
    x: Vec<f64>,
    slacks: Vec<f64>,
}

#[derive(Default)]
struct Restarts {
    intermediate: Option<Iterate>,
    on_target_failure: Option<Iterate>,
}

struct Newton<'a> {
    cost: Option<&'a QuadraticCost>,
    grid: &'a Grid,
    rows: Vec<Constraint>,
    mu: f64,
}

impl<'a> Newton<'a> {
    fn new(p: &Problem<'a>, mu: f64) -> Result<Self, Failure> {
        let mut rows = Vec::new();
        for (i, stage) in p.stages.iter().enumerate() {
            for r in stage {
                rows.push(Constraint {
                    i,
                    row: r.row,
                    derivative: [number(&r.c[0])?, number(&r.c[1])?],
                });
            }
        }
        Ok(Self {
            grid: p.grid,
            cost: None,
            rows,
            mu,
        })
    }
    fn from_grid(grid: &'a Grid, mu: f64) -> Result<Self, Failure> {
        let mut rows = Vec::new();
        for (i, stage) in grid.stages.iter().enumerate() {
            for &row in stage {
                let derivative = if let Some(mut c) = row.fast_coefficients(grid.spans[i]) {
                    for (k, v) in c.iter_mut().enumerate() {
                        if grid.fixed[i + k].is_some() {
                            *v = 0.;
                        }
                    }
                    if c == [0., 0.] {
                        grid.exact_strip(i, row)?;
                        continue;
                    }
                    c
                } else {
                    let Some(r) = grid.exact_strip(i, row)? else {
                        continue;
                    };
                    [number(&r.c[0])?, number(&r.c[1])?]
                };
                rows.push(Constraint { i, row, derivative });
            }
        }
        Ok(Self {
            grid,
            rows,
            mu,
            cost: None,
        })
    }

    // Enclose the original difference-form physical evaluation. A strict
    // trial must be separated from both endpoints even after rounding.
    fn slacks(&self, x: &[f64]) -> Option<Vec<f64>> {
        self.slacks_with(x, |row, left, right, span| {
            let (_, lo, hi) = row.row_enclosure(left, right, span)?;
            let bounds = row.bounds();
            if !(lo > bounds.lower && hi < bounds.upper) {
                return None;
            }
            row.compensated_slacks(left, right, span)
        })
    }

    fn slacks_with(
        &self,
        x: &[f64],
        gaps: impl Fn(Adjacent, f64, f64, f64) -> Option<[f64; 2]>,
    ) -> Option<Vec<f64>> {
        if !self.grid.physical_feasible(x) {
            return None;
        }
        let mut slacks = Vec::new();
        for (&v, fixed) in x.iter().zip(&self.grid.fixed) {
            if fixed.is_none() {
                if !v.is_normal() || v <= 0. {
                    return None;
                }
                slacks.push(v);
            }
        }
        for c in &self.rows {
            let i = c.i;
            let (l, r) = (x[i], x[i + 1]);
            for s in gaps(c.row, l, r, self.grid.spans[i])? {
                if !s.is_normal() || s <= 0. {
                    return None;
                }
                slacks.push(s);
            }
        }
        Some(slacks)
    }

    fn system(&self, x: &[f64], slacks: &[f64]) -> Result<System, Failure> {
        let n = x.len();
        let mut h = System {
            g: vec![0.; n],
            diag: vec![0.; n],
            off: vec![0.; n - 1],
            scale: vec![0.; n],
            seconds: 0.,
        };
        let mut tails = vec![0.; n];
        let mut offset = 0;
        for (i, fixed) in self.grid.fixed.iter().enumerate() {
            if fixed.is_some() {
                h.diag[i] = 1.;
            } else {
                let g = self.mu / x[i];
                tails[i] += h.accumulate_with_error(i, -g, g / x[i]);
                offset += 1;
            }
        }
        for (i, &span) in self.grid.spans.iter().enumerate() {
            let v = [x[i].sqrt(), x[i + 1].sqrt()];
            let sum = v[0] + v[1];
            let t = span / sum;
            if !t.is_normal() {
                return Err(Failure::Numerical);
            }
            h.seconds += t;
            for (k, &speed) in v.iter().enumerate() {
                let j = i + k;
                if self.grid.fixed[j].is_some() {
                    continue;
                }
                let g = 0.5 * t / sum / speed * self.cost.map_or(1., |c| c.time_weight);
                tails[j] += h.accumulate_with_error(j, -g, g * (0.5 / x[j] + 1. / speed / sum));
                if k == 0 && self.grid.fixed[j + 1].is_none() {
                    h.off[i] += g / v[1] / sum;
                }
            }
        }
        if let Some(cost) = self.cost {
            for (i, fixed) in self.grid.fixed.iter().enumerate() {
                if fixed.is_none() {
                    tails[i] += h.accumulate_with_error(
                        i,
                        cost.nodal_gradient(&self.grid.spans, i, |j| x[j]),
                        0.,
                    );
                }
            }
            for (i, &r) in cost.stages.iter().enumerate() {
                let span = self.grid.spans[i];
                let [left, mixed, right] = stage_hessian(r, span);
                if self.grid.fixed[i].is_none() {
                    h.diag[i] += left;
                    if self.grid.fixed[i + 1].is_none() {
                        h.off[i] += mixed;
                    }
                }
                if self.grid.fixed[i + 1].is_none() {
                    h.diag[i + 1] += right;
                }
            }
        }
        for (c, s) in self.rows.iter().zip(slacks[offset..].as_chunks::<2>().0) {
            for (sign, slack) in [(-1., s[0]), (1., s[1])] {
                let d = c.derivative.map(|v| v / slack);
                for (k, &a) in d.iter().enumerate() {
                    tails[c.i + k] +=
                        h.accumulate_with_error(c.i + k, sign * self.mu * a, self.mu * a * a);
                }
                h.off[c.i] += self.mu * d[0] * d[1];
            }
        }
        for (g, tail) in h.g.iter_mut().zip(tails) {
            *g += tail;
        }
        if !h.seconds.is_finite()
            || h.g
                .iter()
                .chain(&h.scale)
                .chain(&h.off)
                .any(|v| !v.is_finite())
            || h.diag.iter().any(|v| !v.is_normal() || *v <= 0.)
        {
            return Err(Failure::Numerical);
        }
        Ok(h)
    }

    fn backoff(
        &mut self,
        target: f64,
        centered: Option<Iterate>,
        restarts: &mut Restarts,
        x: &mut Vec<f64>,
        s: &mut Vec<f64>,
    ) {
        if let Some(previous) = centered {
            self.mu += (previous.mu - self.mu) * 0.5;
            *x = previous.x;
            *s = previous.slacks;
        } else if let Some(seed) = restarts.intermediate.take() {
            self.mu = seed.mu;
            restarts.on_target_failure = Some(Iterate {
                mu: target,
                x: std::mem::replace(x, seed.x),
                slacks: std::mem::replace(s, seed.slacks),
            });
        } else {
            self.mu = target;
        }
    }

    fn line_search(
        &self,
        h: &System,
        x: &[f64],
        s: &[f64],
        direction: &[f64],
        backtracks: &mut usize,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let mut alpha = 1.;
        for _ in 0..64 {
            let y: Vec<_> = x
                .iter()
                .zip(direction)
                .map(|(&v, &d)| d.mul_add(alpha, v))
                .collect();
            if y == x {
                break;
            }
            if let Some(t) = self.armijo(h, x, &y, s) {
                return Some((y, t));
            }
            alpha *= 0.5;
            *backtracks += 1;
        }
        let y = h.symmetric_gauss_seidel(x);
        self.armijo(h, x, &y, s).map(|t| (y, t))
    }

    fn armijo(&self, h: &System, x: &[f64], y: &[f64], s: &[f64]) -> Option<Vec<f64>> {
        let slope: f64 = h.g.iter().enumerate().map(|(i, g)| g * (y[i] - x[i])).sum();
        if !slope.is_finite() || slope >= 0. {
            return None;
        }
        let t = self.slacks(y)?;
        let change = self.change(x, y, s);
        (change.is_finite() && change <= 1e-4 * slope).then_some(t)
    }

    // Stable differences avoid subtracting two nearly equal objectives.
    fn change(&self, x: &[f64], y: &[f64], s: &[f64]) -> f64 {
        let mut change = 0.;
        for (i, &span) in self.grid.spans.iter().enumerate() {
            let mut old = 0.;
            let mut new = 0.;
            let mut delta = 0.;
            for j in i..=i + 1 {
                let (a, b) = (x[j].sqrt(), y[j].sqrt());
                old += a;
                new += b;
                if x[j] != y[j] {
                    delta += (y[j] - x[j]) / (a + b);
                }
            }
            change -= span / old * (delta / new);
        }
        if let Some(cost) = self.cost {
            change *= cost.time_weight;
            let mid = |j: usize| x[j] + 0.5 * (y[j] - x[j]);
            for (i, (&old, &new)) in x.iter().zip(y).enumerate() {
                if new != old {
                    change = cost
                        .nodal_gradient(&self.grid.spans, i, mid)
                        .mul_add(new - old, change);
                }
            }
        }
        for (i, fixed) in self.grid.fixed.iter().enumerate() {
            if fixed.is_none() {
                change -= self.mu * ((y[i] - x[i]) / x[i]).ln_1p();
            }
        }
        let offset = s.len() - 2 * self.rows.len();
        for (c, pair) in self.rows.iter().zip(s[offset..].as_chunks::<2>().0) {
            let i = c.i;
            let ds = c.derivative[0].mul_add(y[i] - x[i], c.derivative[1] * (y[i + 1] - x[i + 1]));
            change -= self.mu * ((ds / pair[0]).ln_1p() + (-ds / pair[1]).ln_1p());
        }
        change
    }
}

struct Step {
    direction: Vec<f64>,
    condition: f64,
    residual: f64,
}
pub mod implicit;

fn absmax(x: &[f64]) -> f64 {
    x.iter().fold(0f64, |m, v| m.max(v.abs()))
}

fn factor_failure(e: crate::ldlt::FactorError) -> Failure {
    match e {
        crate::ldlt::FactorError::Pivot(_) => Failure::IllConditioned,
        _ => Failure::Numerical,
    }
}

#[derive(Clone)]
struct Equilibrated {
    scale: Vec<f64>,
    off: Vec<f64>,
    factor: Ldlt,
    norm: f64,
    condition: f64,
}

impl Equilibrated {
    fn new(h: &System) -> Result<Self, Failure> {
        let n = h.g.len();
        let scale: Vec<_> = h.diag.iter().map(|d| d.sqrt()).collect();
        let off: Vec<_> = h
            .off
            .iter()
            .enumerate()
            .map(|(i, e)| e / scale[i] / scale[i + 1])
            .collect();
        if off
            .iter()
            .zip(&h.off)
            .any(|(&v, &e)| e != 0. && !v.is_normal())
        {
            return Err(Failure::Numerical);
        }
        let factor = Ldlt::factor(&vec![1.; n], &off).map_err(factor_failure)?;
        // Signature transform gives a nonnegative inverse, so one signed
        // solve recovers its absolute row sums.
        let mut signs = vec![1.; n];
        let mut norm = 1f64;
        for (i, e) in off.iter().enumerate() {
            signs[i + 1] = if *e > 0. { -signs[i] } else { signs[i] };
            let prev = if i == 0 { 0. } else { off[i - 1].abs() };
            norm = norm.max(1. + prev + e.abs());
        }
        let condition = norm * absmax(&factor.solve(&signs).map_err(factor_failure)?);
        if !condition.is_finite() || condition * f64::EPSILON > f64::EPSILON.sqrt() {
            return Err(Failure::IllConditioned);
        }
        Ok(Self {
            scale,
            off,
            factor,
            norm,
            condition,
        })
    }

    fn solve(&self, b: &[f64]) -> Result<Step, Failure> {
        let n = b.len();
        let scale = &self.scale;
        let off = &self.off;
        let rhs: Vec<_> = b.iter().zip(scale).map(|(g, s)| g / s).collect();
        if b.iter().zip(&rhs).any(|(&v, &r)| v != 0. && !r.is_normal()) {
            return Err(Failure::Numerical);
        }
        let z = self.factor.solve(&rhs).map_err(factor_failure)?;
        let mut residual = 0f64;
        for i in 0..n {
            let mut sum = z[i] - rhs[i];
            if i > 0 {
                sum += off[i - 1] * z[i - 1];
            }
            if i + 1 < n {
                sum += off[i] * z[i + 1];
            }
            if !sum.is_finite() {
                return Err(Failure::Numerical);
            }
            residual = residual.max(sum.abs());
        }
        let denominator = self.norm * absmax(&z) + absmax(&rhs);
        if denominator.is_normal() {
            residual /= denominator;
        } else if absmax(b) != 0. {
            return Err(Failure::Numerical);
        }
        if residual > 128. * f64::EPSILON {
            return Err(Failure::IllConditioned);
        }
        let direction: Vec<_> = z.iter().zip(scale).map(|(v, s)| v / s).collect();
        if z.iter()
            .zip(&direction)
            .any(|(&v, &d)| v != 0. && !d.is_normal())
        {
            return Err(Failure::Numerical);
        }
        Ok(Step {
            direction,
            condition: self.condition,
            residual,
        })
    }
}
fn direction(h: &System) -> Result<Step, Failure> {
    Equilibrated::new(h)?.solve(&h.g.iter().map(|g| -g).collect::<Vec<_>>())
}

impl Grid {
    pub fn barrier(&self, options: Options) -> Result<Solution, Failure> {
        self.solve_system(options).map(|(p, _)| p)
    }

    fn solve_system(&self, options: Options) -> Result<(Solution, System), Failure> {
        self.solve_cost(options, None)
    }
    fn solve_cost(
        &self,
        options: Options,
        cost: Option<&QuadraticCost>,
    ) -> Result<(Solution, System), Failure> {
        self.solve_seeded(options, cost, None)
    }
    pub(crate) fn refined_barrier(
        &self,
        options: Options,
        warm: Option<&[f64]>,
    ) -> Result<(Solution, bool), Failure> {
        let seed = warm.and_then(|x| {
            let mut bounded: Vec<_> = self.fixed.iter().map(Option::is_some).collect();
            for (i, rows) in self.stages.iter().enumerate() {
                for r in rows {
                    if r.row.a == 0. && r.row.b != 0. {
                        bounded[i + usize::from(matches!(r.at, crate::grid::Endpoint::Right))] =
                            true;
                    }
                }
            }
            let solver = Newton::from_grid(self, options.mu).ok()?;
            let s = solver.slacks(x)?;
            if !bounded.into_iter().all(|b| b) {
                let problem = Problem::new(self).ok()?;
                let left = problem.ranges(0).ok()?.0;
                let right = problem.ranges(1).ok()?.0;
                if left
                    .iter()
                    .zip(right)
                    .any(|(l, r)| l.hi.is_none() && r.hi.is_none())
                {
                    return None;
                }
            }
            Some((
                crate::interior::Interior {
                    x: x.to_vec(),
                    inequalities: s.len(),
                    min_slack: None,
                },
                s,
            ))
        });
        let used = seed.is_some();
        self.solve_seeded(options, None, seed)
            .map(|(p, _)| (p, used))
    }
    fn solve_seeded(
        &self,
        options: Options,
        cost: Option<&QuadraticCost>,
        warm: Option<(crate::interior::Interior, Vec<f64>)>,
    ) -> Result<(Solution, System), Failure> {
        if cost.is_some_and(|c| !c.valid(self.spans.len())) {
            return Err(Failure::InvalidInput);
        }
        if !options.mu.is_normal()
            || options.mu <= 0.
            || !(0. < options.tolerance && options.tolerance < 1.)
        {
            return Err(Failure::InvalidOptions);
        }
        let (seed, mut s, mut solver) =
            if let Some((seed, slacks)) = warm.or_else(|| self.fast_phase_one()) {
                (seed, slacks, Newton::from_grid(self, options.mu)?)
            } else {
                let problem = Problem::new(self)?;
                let seed = problem.bounded_seed()?.ok_or(Failure::Unbounded)?;
                let solver = Newton::new(&problem, options.mu)?;
                let slacks = solver.slacks(&seed.x).ok_or(Failure::Numerical)?;
                (seed, slacks, solver)
            };
        solver.cost = cost;
        let mut x = seed.x;
        let continuation = options.mu < 1e-3 && options.max_iterations > 0;
        let minimum_time = cost.is_none_or(QuadraticCost::is_minimum_time);
        let mut restarts = Restarts::default();
        if continuation {
            let coupled_bounds = solver.rows.iter().any(|row| {
                let [left, right] = row.derivative;
                left != 0. && right != 0.
            });
            solver.mu = (16384. * options.mu).min(0.02);
            if solver.mu < 0.02 {
                let restart = |mu| Iterate {
                    mu,
                    x: x.clone(),
                    slacks: s.clone(),
                };
                if minimum_time && coupled_bounds {
                    restarts.intermediate = Some(restart(solver.mu));
                    solver.mu = 0.02;
                } else if !minimum_time {
                    restarts.on_target_failure = Some(restart(0.02));
                }
            }
        }
        let (mut max_condition, mut max_linear_residual) = (0f64, 0f64);
        let mut centered = None;
        let mut best_time = f64::INFINITY;
        let mut best_x = Vec::new();
        let mut backtracks = 0;
        let mut iterations = 0;
        loop {
            if iterations == options.max_iterations {
                solver.mu = options.mu;
            }
            let h = match solver.system(&x, &s) {
                Ok(h) => h,
                Err(_) if solver.mu > options.mu => {
                    solver.backoff(options.mu, centered.take(), &mut restarts, &mut x, &mut s);
                    continue;
                }
                Err(e) => return Err(e),
            };
            let (residual_inf, scaled_residual) = h.residual();
            if continuation && minimum_time {
                if iterations == options.max_iterations
                    && scaled_residual > options.tolerance
                    && h.seconds > best_time
                {
                    x = std::mem::take(&mut best_x);
                    s = solver.slacks(&x).ok_or(Failure::Numerical)?;
                    best_time = f64::INFINITY;
                    continue;
                }
                if h.seconds < best_time {
                    best_time = h.seconds;
                    best_x.clone_from(&x);
                }
            }
            if solver.mu > options.mu && scaled_residual <= options.tolerance.max(0.05) {
                if let Some(seed) = restarts.intermediate.take() {
                    restarts.on_target_failure = Some(seed);
                }
                centered = Some(Iterate {
                    mu: solver.mu,
                    x: x.clone(),
                    slacks: s.clone(),
                });
                solver.mu = (solver.mu * 0.125).max(options.mu);
                continue;
            }
            let status = if scaled_residual <= options.tolerance {
                Status::Converged
            } else if iterations == options.max_iterations {
                Status::IterationLimit
            } else {
                let trial = direction(&h).map(|step| {
                    max_condition = max_condition.max(step.condition);
                    max_linear_residual = max_linear_residual.max(step.residual);
                    solver.line_search(&h, &x, &s, &step.direction, &mut backtracks)
                });
                if let Ok(Some((y, t))) = trial {
                    x = y;
                    s = t;
                    iterations += 1;
                    continue;
                }
                if solver.mu == options.mu
                    && matches!(trial, Err(Failure::IllConditioned))
                    && let Some(seed) = restarts.on_target_failure.take()
                {
                    (solver.mu, x, s) = (seed.mu, seed.x, seed.slacks);
                    centered = None;
                    continue;
                }
                if solver.mu > options.mu {
                    solver.backoff(options.mu, centered.take(), &mut restarts, &mut x, &mut s);
                    continue;
                }
                trial?;
                Status::Stalled
            };
            let objective = cost.map_or(h.seconds, |c| c.objective(&x, &self.spans, h.seconds));
            if !objective.is_finite() {
                return Err(Failure::Numerical);
            }
            return Ok((
                Solution {
                    objective,
                    custom: !minimum_time,
                    x,
                    seconds: h.seconds,
                    mu: options.mu,
                    inequalities: seed.inequalities,
                    status,
                    iterations,
                    backtracks,
                    min_slack: s.iter().copied().reduce(f64::min),
                    residual_inf,
                    scaled_residual,
                    max_condition,
                    max_linear_residual,
                },
                h,
            ));
        }
    }
}

/// Re-evaluate the FP64 gradient at the supplied export for a separate audit.
pub(crate) fn audit_gradient(problem: &Problem<'_>, x: &[f64], mu: f64) -> Option<Vec<f64>> {
    let solver = Newton::new(problem, mu).ok()?;
    let s = solver.slacks(x)?;
    Some(solver.system(x, &s).ok()?.g)
}

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", target_os = "linux")
))]
pub(crate) fn replay_gpu(grid: &Grid, x: &[f64], mu: f64) -> Option<(f64, f64)> {
    replay_with(grid, x, mu, None, |solver| solver.slacks(x))
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub(crate) fn replay_cuda(
    grid: &Grid,
    x: &[f64],
    mu: f64,
    cost: Option<&QuadraticCost>,
    double: bool,
) -> Option<(f64, f64)> {
    if !double && cost.is_none() {
        return replay_gpu(grid, x, mu);
    }
    replay_with(grid, x, mu, cost, |solver| {
        if !double {
            return solver.slacks(x);
        }
        solver.slacks_with(x, Adjacent::compensated_slacks)
    })
}

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", target_os = "linux")
))]
fn replay_with(
    grid: &Grid,
    x: &[f64],
    mu: f64,
    cost: Option<&QuadraticCost>,
    slacks: impl FnOnce(&Newton<'_>) -> Option<Vec<f64>>,
) -> Option<(f64, f64)> {
    if x.iter()
        .zip(&grid.fixed)
        .any(|(&v, f)| !v.is_finite() || f.is_some_and(|a| a != v))
    {
        return None;
    }
    let mut solver = Newton::from_grid(grid, mu).ok()?;
    solver.cost = cost;
    let h = solver.system(x, &slacks(&solver)?).ok()?;
    Some((h.seconds, h.residual().1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::Endpoint;
    use crate::physical::{Bounds, Row};
    #[test]
    fn cancellation_recovers_small_gradient() {
        let mut h = System {
            g: vec![0.],
            diag: vec![0.],
            off: vec![],
            scale: vec![0.],
            seconds: 0.,
        };
        let mut tail = 0.;
        for term in [1., 2f64.powi(-60), -1.] {
            tail += h.accumulate_with_error(0, term, 1.);
        }
        assert_eq!(h.g[0] + tail, 2f64.powi(-60));
        assert_eq!(h.diag[0], 3.);
        assert_eq!(h.scale[0], 2.);
    }

    #[test]
    fn backoff_halves_failed_jump_then_keeps_warm_state() {
        let grid = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
        let mut solver = Newton::from_grid(&grid, 0.001).unwrap();
        let mut x = vec![0., 0.5, 0.];
        let mut s = solver.slacks(&x).unwrap();
        let mut restarts = Restarts::default();
        let center = Iterate {
            mu: 0.008,
            x: vec![0., 1., 0.],
            slacks: vec![1.],
        };
        solver.backoff(1e-10, Some(center), &mut restarts, &mut x, &mut s);
        assert!((solver.mu - 0.0045).abs() < f64::EPSILON);
        assert_eq!(x[1], 1.);
        assert_eq!(s, solver.slacks(&x).unwrap());
        solver.backoff(1e-10, None, &mut restarts, &mut x, &mut s);
        assert_eq!(solver.mu, 1e-10);
        assert_eq!(x[1], 1.);
        assert_eq!(s, solver.slacks(&x).unwrap());
    }

    #[test]
    fn derivative_and_condition() {
        let mut grid =
            Grid::new(&[0., 0.25, 0.625, 1.], &[Some(0.), None, None, Some(0.)]).unwrap();
        grid.add(
            1,
            Endpoint::Right,
            Row::new(0.7, -0.3, Bounds::new(-1., 2.).unwrap()).unwrap(),
        )
        .unwrap();
        let model = Problem::new(&grid).unwrap();
        let solver = Newton::new(&model, 0.1).unwrap();
        let x = [0., 0.3, 0.4, 0.];
        let sys = |v: &[f64]| solver.system(v, &solver.slacks(v).unwrap()).unwrap();
        let h = sys(&x);
        let mut worst = 0f64;
        for j in 1..=2 {
            let mut p = x;
            let mut m = x;
            let step = 1e-5;
            p[j] += step;
            m[j] -= step;
            for i in 1..=2 {
                let approx = (sys(&p).g[i] - sys(&m).g[i]) / (2. * step);
                let expected = if i == j { h.diag[i] } else { h.off[1] };
                worst = worst.max((approx - expected).abs());
            }
        }
        println!("Hessian FD max {worst:e}");
        assert!(worst < 1e-7);
        let ill = System {
            diag: vec![1., 1.],
            off: vec![1. - 1e-12],
            g: vec![1., 1.],
            scale: vec![1., 1.],
            seconds: 1.,
        };
        assert!(matches!(direction(&ill), Err(Failure::IllConditioned)));
    }
}

#[cfg(test)]
mod cost_tests {
    use super::*;
    use crate::budget::Budget;

    #[test]
    fn rank_one_constant_on_nonuniform_spans() {
        let s = 2f64.powi(55);
        for h in [0.5, 1., 1.5] {
            let r = [s * h * h, s * h, s, 0., -1.];
            let stage = QuadraticCost {
                time_weight: 0.,
                stages: vec![r],
            };
            let gradient = [0, 1].map(|i| stage.nodal_gradient(&[h], i, |j| [2., 1.][j]));
            let hessian = stage_hessian(r, h);
            assert_eq!(gradient, [-1., s]);
            assert_eq!(hessian, [0., 0., s]);
            let cost = QuadraticCost {
                time_weight: 0.,
                stages: vec![[h * h, h, 1., 0., 0.]],
            };
            assert_eq!(cost.objective(&[2f64.powi(30), 1.], &[h], 1.), 0.5);
        }
    }

    #[test]
    fn telescoping_force_and_tangent() {
        use crate::{
            grid::Endpoint,
            physical::{Bounds, Row},
        };
        use implicit::{Parameters, Profile};
        for (h, root) in [(1., 1.057503548642828), (2., 1.0580619259512616)] {
            let mut grid =
                Grid::new(&[0., 0.5, 0.5 + h / 2.], &[Some(1.), None, Some(1.)]).unwrap();
            for i in 0..2 {
                grid.add(
                    i,
                    Endpoint::Left,
                    Row::new(1., 0., Bounds::new(-3., 3.).unwrap()).unwrap(),
                )
                .unwrap();
            }
            let solve = |s, c| {
                grid.clone()
                    .prepare_with_cost(
                        Options {
                            mu: 0.0625,
                            tolerance: 1e-13,
                            ..Options::default()
                        },
                        Some(QuadraticCost {
                            time_weight: 0.,
                            stages: vec![[1., 0., 0., s, 0.], [0., 0., 0., s * h, c]],
                        }),
                    )
                    .unwrap()
            };
            for k in [14, 26, 29, 45, 55] {
                let s = 2f64.powi(k);
                assert!((solve(s, 0.).solution().x[1] - root).abs() < 1e-12);
            }
            if h == 1. {
                let linear = solve(0., -1.).linearize().unwrap();
                let s = 2f64.powi(55);
                let seed = QuadraticCost {
                    time_weight: 0.,
                    stages: vec![[0., 0., 0., s, 0.], [0., 0., 0., s, -1.]],
                };
                let d = Parameters {
                    fixed: vec![0.; 3],
                    rows: vec![[0.; 4]; 2],
                };
                let j = linear.jvp_with_cost(&d, Some(&seed)).unwrap();
                let (_, g) = linear
                    .vjp_with_cost(&Profile {
                        x: vec![0., 1., 0.],
                        u: vec![0.; 2],
                        seconds: 0.,
                    })
                    .unwrap();
                assert!((j.x[1] - 128. / 135.).abs() < 1e-13);
                assert!(
                    (j.x[1] - ((g.stages[0][3] + g.stages[1][3]) * s - g.stages[1][4])).abs()
                        < 1e-13
                );
            }
        }
    }

    #[test]
    fn psd_and_budget() {
        let mut cost = QuadraticCost {
            time_weight: 0.,
            stages: vec![[1., 0.5, 0.25, 0., 0.]],
        };
        for scale in [f64::MIN_POSITIVE, 1., f64::MAX] {
            cost.stages[0] = [scale, scale, scale, 0., 0.];
            assert!(cost.valid(1));
            cost.stages[0][0] = scale.next_down();
            assert!(!cost.valid(1));
        }
        let grid = Grid::new(&[0., 1.], &[Some(1.), Some(1.)]).unwrap();
        assert!(matches!(
            grid.clone()
                .prepare_with_cost(Options::default(), Some(cost.clone())),
            Err(Failure::InvalidInput)
        ));
        cost.stages[0] = [0.; 5];
        let identity = QuadraticCost {
            time_weight: 1.,
            ..cost.clone()
        };
        let solved = grid
            .clone()
            .prepare_with_cost(Options::default(), Some(identity))
            .unwrap();
        assert!(matches!(solved.assess(1.), Budget::Met(_)));
        let solved = grid
            .prepare_with_cost(Options::default(), Some(cost))
            .unwrap();
        assert!(matches!(solved.assess(1.), Budget::Unverified));
        assert_eq!(solved.solution().objective, 0.);
    }
}
pub(crate) mod socp;
