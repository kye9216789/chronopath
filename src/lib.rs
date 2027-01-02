#![doc = "Forward path timing in SI units. x = (ds/dt)^2, u = d²s/dt²."]
pub mod physical;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidInput,
    Infeasible,
    Numerical,
    #[doc = "Greedy trajectory has consecutive stops. Other trajectories may exist."]
    GreedyStop,
}

pub(crate) fn finite(x: f64) -> Result<f64, Error> {
    x.is_finite().then_some(x).ok_or(Error::Numerical)
}
pub mod barrier;
mod bernstein;
pub mod budget;
pub mod certificate;
pub mod cone;
pub mod cubic;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod cuda_limits;
pub mod duration;
pub mod dynamics;
pub mod grid;
pub mod interior;
pub mod jerk;
pub mod joint_candidate;
pub mod ldlt;
#[cfg(feature = "metal")]
pub mod metal;
mod pentadiag;
pub mod reachability;
pub mod refine;
pub mod smooth_v2;
pub mod tray;
pub mod validation;
