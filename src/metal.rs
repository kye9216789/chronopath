//! Optional native Metal backend. No CPU fallback.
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
#[cfg(not(target_os = "macos"))]
pub struct Metal;
#[cfg(not(target_os = "macos"))]
impl Metal {
    pub fn new() -> Result<Self, Error> {
        Err(Error::Unavailable)
    }
}
#[cfg(target_os = "macos")]
mod native;
#[cfg(target_os = "macos")]
pub use native::*;
