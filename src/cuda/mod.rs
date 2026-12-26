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
