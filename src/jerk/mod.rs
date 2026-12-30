mod batch;
pub mod continuous;
mod implicit;
mod input;
mod rows;
mod solve;

use crate::pentadiag::Factor;
pub use batch::*;
pub use input::*;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    A,
    B,
    CThenB,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    InvalidInput,
    Infeasible,
    Unresolved,
    InsufficientAccuracy,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JerkError {
    InvalidInput(&'static str),
    Product(&'static str),
}
#[derive(Debug, Default)]
pub struct Diagnostics {
    pub iterations: usize,
    pub warm_iterations: usize,
    pub anchors: usize,
    pub inexact_anchors: usize,
    pub restoration_iterations: usize,
    pub shifts: usize,
    pub backtracks: usize,
    pub residual: f64,
    pub scaled_residual: f64,
    pub linear_residual: f64,
    pub min_slack: f64,
    pub min_pivot: f64,
    pub condition: f64,
    pub scaled_condition: f64,
    pub objective: f64,
    pub sensitivity_error: Option<&'static str>,
}
#[derive(Debug)]
pub struct Solution {
    pub status: Status,
    pub reason: &'static str,
    pub model: Model,
    pub mu: f64,
    pub diagnostics: Diagnostics,
    pub output: Vec<f64>,
}
impl Solution {
    pub fn feasible(&self) -> bool {
        self.status == Status::Ok
    }
    pub fn duration(&self) -> f64 {
        self.output[0]
    }
}
#[derive(Debug)]
pub struct Prepared {
    spec: Arc<Spec>,
    params: Vec<f64>,
    result: Solution,
    factor: Option<Factor>,
}
impl Prepared {
    pub fn resolved_indices(&self) -> &[Option<usize>] {
        self.spec.free_indices()
    }
    pub fn result(&self) -> &Solution {
        &self.result
    }
    pub fn has_sensitivities(&self) -> bool {
        self.factor.is_some()
    }
    pub fn x(&self) -> Option<&[f64]> {
        self.result
            .feasible()
            .then(|| &self.result.output[1..=self.spec.n()])
    }
}

pub const AUTO_DIAGNOSTICS: usize = 24;

#[derive(Debug)]
pub struct AutoSolution {
    pub status: Status,
    pub reason: &'static str,
    pub model: Model,
    pub output: Vec<f64>,
    pub diagnostics: [f64; AUTO_DIAGNOSTICS],
}
impl AutoSolution {
    pub fn feasible(&self) -> bool {
        self.status == Status::Ok
    }
    pub fn duration(&self) -> f64 {
        self.output[0]
    }
    pub fn mu_final(&self) -> f64 {
        self.diagnostics[16]
    }
    pub fn converged(&self) -> bool {
        self.diagnostics[22] == 1.
    }
}
