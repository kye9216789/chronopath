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

impl ParamsF64 {
    pub fn forward(batch: usize, nodes: usize, rows: usize) -> Result<Self, Error> {
        if !(1..=65536).contains(&batch) || !(2..=1024).contains(&nodes) || rows > 64 * (nodes - 1)
        {
            return Err(Error::Shape);
        }
        let stride = 2 + 18 * nodes + 11 * rows;
        let width = 4 + nodes;
        if batch > (1 << 25) / (stride + width) {
            return Err(Error::Allocation);
        }
        Ok(Self {
            batch: batch as u32,
            nodes: nodes as u32,
            stride: stride as u32,
            width: width as u32,
        })
    }

    pub fn products(batch: usize, nodes: usize, rows: usize) -> Result<Self, Error> {
        let mut dims = Self::forward(batch, nodes, rows)?;
        let width = 1 + 3 * nodes + 4 * rows;
        if batch > (1 << 25) / (dims.stride as usize + width) {
            return Err(Error::Allocation);
        }
        dims.width = width as u32;
        Ok(dims)
    }

    pub fn dimensions(self) -> [u32; 4] {
        [self.batch, self.nodes, self.stride, self.width]
    }
}

#[cfg(target_os = "linux")]
pub mod smooth_v2;
