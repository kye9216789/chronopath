//! Adaptive forward solves. Differentiation is local to a frozen mesh.
use crate::{
    Error,
    barrier::{Failure, Options, Solution, Status},
    grid::{Endpoint, Grid, q},
    interior::number,
    physical::{self, Joint, Torque},
    validation::{Check, Method, Path, Verdict, eval},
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
    /// Last converged, checked solve. May precede a failed attempt.
    pub last: Option<Snapshot>,
}
impl Path {
    /// Evaluate the original global functions anew at both stage ends.
    pub fn grid(&self, nodes: &[f64], fixed: &[Option<f64>]) -> Result<Grid, Error> {
        self.validate()?;
        let mut g = Grid::new(nodes, fixed)?;
        for (i, &node) in nodes.iter().enumerate() {
            let s = q(node);
            let f = |p: &[f64]| number(&eval(p, &s)).map_err(|_| Error::Numerical);
            let mut joints = Vec::new();
            for a in &self.axes {
                joints.push(Joint {
                    tangent: f(&a.tangent)?,
                    curvature: number(&a.curvature(&s)).map_err(|_| Error::Numerical)?,
                    velocity: a.velocity,
                    acceleration: a.acceleration,
                });
            }
            let mut torques = Vec::new();
            for e in &self.efforts {
                torques.push(Torque {
                    inertia: f(&e.inertia)?,
                    quadratic: f(&e.quadratic)?,
                    bias: f(&e.bias)?,
                    limits: e.limits,
                });
            }
            for r in physical::node_rows(&joints, &torques, fixed[i] == Some(0.))? {
                if i > 0 {
                    g.add(i - 1, Endpoint::Right, r)?;
                }
                if i + 1 < nodes.len() {
                    g.add(i, Endpoint::Left, r)?;
                }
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
    ) -> Result<Report, Error> {
        self.validate()?;
        Grid::new(nodes, fixed)?;
        if limits.depth > 12 || limits.max_nodes < nodes.len() {
            return Err(Error::InvalidInput);
        }
        let mut history = Vec::new();
        let mut last = None;
        let mut nodes = nodes.to_vec();
        let mut fixed = fixed.to_vec();
        let termination = loop {
            let grid = match self.grid(&nodes, &fixed) {
                Ok(g) => g,
                Err(e) => break Termination::Model(e),
            };
            let solution = match grid.barrier(op) {
                Ok(p) => p,
                Err(e) => break Termination::Solver(e),
            };
            if solution.status != Status::Converged {
                break Termination::Nonconverged(solution.status);
            }
            let checks = self.check(&nodes, &solution.x, Method::Enclose(limits.depth))?;
            let mut split = vec![false; nodes.len() - 1];
            let mut round = Round {
                nodes: nodes.len(),
                iterations: solution.iterations,
                seconds: solution.seconds,
                violations: 0,
                unresolved: 0,
            };
            for c in &checks {
                match c.verdict {
                    Verdict::Proven => continue,
                    Verdict::Violated(_) => round.violations += 1,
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
            if history.len() > limits.max_refinements {
                break Termination::RoundLimit;
            }
            if extra > limits.max_nodes - old.nodes.len() {
                break Termination::NodeLimit;
            }
            nodes = Vec::with_capacity(old.nodes.len() + extra);
            fixed = Vec::with_capacity(nodes.capacity());
            for (i, &s) in old.nodes.iter().enumerate() {
                nodes.push(s);
                fixed.push(old.fixed[i]);
                if split.get(i) == Some(&true) {
                    let m = s.midpoint(old.nodes[i + 1]);
                    if !(s < m && m < old.nodes[i + 1]) {
                        break;
                    }
                    nodes.push(m);
                    fixed.push(None);
                }
            }
            if nodes.len() != old.nodes.len() + extra {
                break Termination::Precision;
            }
        };
        Ok(Report {
            termination,
            history,
            last,
        })
    }
}
