#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Error {
    Unavailable,
    Shape,
    Allocation,
    Dispatch,
    Unsupported,
    Numerical,
    IllConditioned,
    Stalled,
    PrecisionLimit,
    IterationLimit,
    Audit,
}
#[cfg(not(target_os = "linux"))]
pub struct Cuda;
#[cfg(not(target_os = "linux"))]
pub fn has_cuda() -> bool {
    false
}
#[cfg(not(target_os = "linux"))]
impl Cuda {
    pub fn new() -> Result<Self, Error> {
        Err(Error::Unavailable)
    }
}
#[cfg(target_os = "linux")]
mod native;
#[cfg(target_os = "linux")]
pub use native::*;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamsF64 {
    pub batch: u32,
    pub nodes: u32,
    pub stride: u32,
    pub width: u32,
}

use crate::cuda_limits::{Mode, Shape, Workspace};

fn checked_workspace(shape: Shape) -> Result<Workspace, Error> {
    match shape.checks().as_slice() {
        [] => Ok(shape.workspace()),
        ["workspace"] => Err(Error::Allocation),
        _ => Err(Error::Shape),
    }
}

impl ParamsF64 {
    fn sized(shape: Shape) -> Result<Self, Error> {
        let w = checked_workspace(shape)?;
        Ok(Self {
            batch: shape.batch as u32,
            nodes: shape.nodes as u32,
            stride: w.stride as u32,
            width: w.width as u32,
        })
    }

    pub fn forward(batch: usize, nodes: usize, rows: usize) -> Result<Self, Error> {
        Self::sized(Shape::host(batch, nodes, rows, Mode::Forward))
    }

    pub fn products(batch: usize, nodes: usize, rows: usize) -> Result<Self, Error> {
        Self::sized(Shape::host(batch, nodes, rows, Mode::Vjp))
    }

    pub fn dimensions(self) -> [u32; 4] {
        [self.batch, self.nodes, self.stride, self.width]
    }
}

#[cfg(target_os = "linux")]
pub mod smooth_v2;
