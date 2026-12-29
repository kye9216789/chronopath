//! Adaptive forward solves. Differentiation is local to a frozen mesh.
use crate::{
    Error,
    barrier::{Failure, Options, Solution, Status},
    budget::Budget,
    grid::{Endpoint, Grid, q},
    interior::number,
    physical::{self, Bounds, Row, Torque},
    validation::{Check, Method, Path, PiecewisePath, Quantity, Verdict},
};

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_nodes: usize,
    /// Number of additional solves after the initial mesh.
    pub max_refinements: usize,
    pub depth: u8,
}
#[derive(Debug, PartialEq)]
pub enum Termination {
    Proven,
    NodeLimit,
    RoundLimit,
    Precision,
    Model(Error),
    Solver(Failure),
    Nonconverged(Status),
}
#[derive(Debug)]
pub struct Round {
    pub nodes: usize,
    pub warm: bool,
    pub mu: f64,
    pub inequalities: usize,
    pub budget: Option<Budget>,
    pub status: Status,
    pub iterations: usize,
    pub seconds: f64,
    pub violations: usize,
    pub unresolved: usize,
}
#[derive(Debug)]
pub struct Snapshot {
    pub nodes: Vec<f64>,
    pub fixed: Vec<Option<f64>>,
    pub grid: Grid,
    pub solution: Solution,
    pub checks: Vec<Check>,
}
#[derive(Debug)]
pub struct Report {
    pub termination: Termination,
    pub history: Vec<Round>,
    pub last: Option<Snapshot>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scheme {
    Collocation,
    #[default]
    Interpolation,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Settings {
    pub scheme: Scheme,
    pub budget: Option<f64>,
    pub warm: bool,
}
impl Path {
    pub fn grid(&self, nodes: &[f64], fixed: &[Option<f64>]) -> Result<Grid, Error> {
        self.validate()?;
        Grid::new(nodes, fixed)?;
        self.on(nodes).grid(nodes, fixed, Scheme::Interpolation)
    }
    pub fn refine(
        &self,
        nodes: &[f64],
        fixed: &[Option<f64>],
        op: Options,
        limits: Limits,
    ) -> Result<Report, Error> {
        self.refine_with(nodes, fixed, op, limits, Settings::default())
    }
    pub fn refine_with(
        &self,
        nodes: &[f64],
        fixed: &[Option<f64>],
        op: Options,
        limits: Limits,
        settings: Settings,
    ) -> Result<Report, Error> {
        self.validate()?;
        Grid::new(nodes, fixed)?;
        self.on(nodes)
            .run(nodes, fixed, op, limits, settings, false)
    }
}
impl PiecewisePath {
    pub fn grid(
        &self,
        nodes: &[f64],
        fixed: &[Option<f64>],
        scheme: Scheme,
    ) -> Result<Grid, Error> {
        self.validate(nodes)?;
        let mut g = Grid::new(nodes, fixed)?;
        let mut velocity: Vec<Vec<Option<Bounds>>> = vec![vec![]; nodes.len()];
        for (i, w) in nodes.windows(2).enumerate() {
            let k = self.knots.partition_point(|s| *s <= w[0]) - 1;
            if w[1] > self.knots[k + 1] {
                return Err(Error::InvalidInput);
            }
            let terminal =
                i + 2 == nodes.len() && w[1] == self.knots[k + 1] && k + 1 < self.segments.len();
            let endpoints = [(i, Endpoint::Left, k), (i + 1, Endpoint::Right, k)];
            for (n, side, piece) in
                endpoints
                    .into_iter()
                    .chain(terminal.then_some((i + 1, Endpoint::Right, k + 1)))
            {
                let span = self.span(piece);
                let s = q(nodes[n]);
                let collocated = n == i || piece != k || scheme == Scheme::Interpolation;
                let mut rows = vec![];
                for (j, a) in span.segment.axes.iter().enumerate() {
                    let [t, c] = span.jets(a, &s);
                    let tangent = number(&t).map_err(|_| Error::Numerical)?;
                    if let Some(b) = a.velocity {
                        if let Some(r) = physical::velocity_row(tangent, b, fixed[n] == Some(0.))? {
                            let v = &mut velocity[n];
                            if v.len() <= j {
                                v.resize(j + 1, None)
                            }
                            let b = v[j].get_or_insert(r.bounds);
                            b.lower = b.lower.max(r.bounds.lower);
                            b.upper = b.upper.min(r.bounds.upper);
                            if b.lower > b.upper {
                                return Err(Error::Infeasible);
                            }
                        }
                    }
                    if collocated {
                        if let Some(b) = a.acceleration {
                            rows.push(Row::new(
                                tangent,
                                number(&c).map_err(|_| Error::Numerical)?,
                                b,
                            )?)
                        }
                    }
                }
                if collocated {
                    for e in &span.segment.efforts {
                        let [a, b, c] = span
                            .effort(&e.model, &s)
                            .map(|v| number(&v).map_err(|_| Error::Numerical));
                        physical::append_torques(
                            &mut rows,
                            &[Torque {
                                inertia: a?,
                                quadratic: b?,
                                bias: c?,
                                limits: e.model.limits,
                            }],
                        )?;
                    }
                }
                for row in rows {
                    g.add(i, side, row)?;
                }
            }
        }
        for (n, rows) in velocity.into_iter().enumerate() {
            let (i, side) = if n + 1 == nodes.len() {
                (n - 1, Endpoint::Right)
            } else {
                (n, Endpoint::Left)
            };
            for b in rows.into_iter().flatten() {
                g.add(i, side, Row::new(0., 1., b)?)?;
            }
        }
        Ok(g)
    }
    pub fn refine(
        &self,
        nodes: &[f64],
        fixed: &[Option<f64>],
        op: Options,
        limits: Limits,
        settings: Settings,
    ) -> Result<Report, Error> {
        self.run(nodes, fixed, op, limits, settings, true)
    }
    fn run(
        &self,
        nodes: &[f64],
        fixed: &[Option<f64>],
        mut op: Options,
        limits: Limits,
        settings: Settings,
        piecewise: bool,
    ) -> Result<Report, Error> {
        self.validate(nodes)?;
        if nodes.len() != fixed.len() || limits.depth > 12 || limits.max_nodes < nodes.len() {
            return Err(Error::InvalidInput);
        }
        let mut history = vec![];
        let mut last = None;
        let mut mesh = Vec::with_capacity(nodes.len());
        let mut prescribed = Vec::with_capacity(nodes.len());
        let mut k = self.knots.partition_point(|s| *s <= nodes[0]);
        for (&node, &value) in nodes.iter().zip(fixed) {
            while self.knots[k] < node {
                mesh.push(self.knots[k]);
                prescribed.push(None);
                k += 1;
            }
            if self.knots[k] == node {
                k += 1
            }
            mesh.push(node);
            prescribed.push(value);
        }
        if mesh.len() > limits.max_nodes {
            return Err(Error::InvalidInput);
        }
        let mut nodes = mesh;
        let mut fixed = prescribed;
        Grid::new(&nodes, &fixed)?;
        let mut warm = None;
        let termination = loop {
            let grid = match self.grid(&nodes, &fixed, settings.scheme) {
                Ok(g) => g,
                Err(e) => break Termination::Model(e),
            };
            if let Some(b) = settings.budget {
                op.mu = match grid.budget_mu(b) {
                    Ok(v) => v,
                    Err(e) => break Termination::Solver(e),
                };
            }
            let (solution, used) = match grid.refined_barrier(op, warm.as_deref()) {
                Ok(p) => p,
                Err(e) => break Termination::Solver(e),
            };
            if !matches!(solution.status, Status::Converged | Status::Stalled) {
                break Termination::Nonconverged(solution.status);
            }
            let budget = settings.budget.map(|b| grid.assess(&solution, b));
            let checks: Vec<_> = self
                .inspect(
                    &nodes,
                    &solution.x,
                    None,
                    Method::Enclose(limits.depth),
                    piecewise,
                )?
                .into_iter()
                .map(|r| r.check)
                .collect();
            let mut split = vec![false; nodes.len() - 1];
            let mut round = Round {
                nodes: nodes.len(),
                warm: used,
                mu: op.mu,
                inequalities: solution.inequalities,
                budget,
                status: solution.status,
                iterations: solution.iterations,
                seconds: solution.seconds,
                violations: 0,
                unresolved: 0,
            };
            let mut endpoint = false;
            for c in &checks {
                match c.verdict {
                    Verdict::Proven => continue,
                    Verdict::Violated(t) => {
                        round.violations += 1;
                        endpoint |= t == 0.
                            || t == 1.
                                && (settings.scheme == Scheme::Interpolation
                                    || matches!(c.quantity, Quantity::Velocity(_)));
                    }
                    _ => round.unresolved += 1,
                }
                split[c.stage] = true;
            }
            history.push(round);
            last = Some(Snapshot {
                nodes,
                fixed,
                grid,
                solution,
                checks,
            });
            let old = last.as_ref().unwrap();
            let extra = split.iter().filter(|&&x| x).count();
            if extra == 0 {
                break Termination::Proven;
            }
            if endpoint {
                break Termination::Precision;
            }
            if history.len() > limits.max_refinements {
                break Termination::RoundLimit;
            }
            if extra > limits.max_nodes - old.nodes.len() {
                break Termination::NodeLimit;
            }
            nodes = Vec::with_capacity(old.nodes.len() + extra);
            fixed = Vec::with_capacity(nodes.capacity());
            let mut seed = vec![];
            let x = &old.solution.x;
            for (i, &s) in old.nodes.iter().enumerate() {
                nodes.push(s);
                fixed.push(old.fixed[i]);
                seed.push(x[i]);
                if split.get(i) == Some(&true) {
                    let r = old.nodes[i + 1];
                    let m = s.midpoint(r);
                    if !(s < m && m < r) {
                        break;
                    }
                    nodes.push(m);
                    fixed.push(None);
                    seed.push(x[i] + (x[i + 1] - x[i]) * ((m - s) / (r - s)));
                }
            }
            if nodes.len() != old.nodes.len() + extra {
                break Termination::Precision;
            }
            warm = settings.warm.then_some(seed);
        };
        Ok(Report {
            termination,
            history,
            last,
        })
    }
}
