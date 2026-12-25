use super::Error;
use crate::{
    barrier::replay_gpu,
    grid::{Endpoint, Grid},
    interior::Problem,
};
use std::{
    ffi::{CStr, CString, c_char, c_void},
    mem::size_of_val,
    ptr::NonNull,
};

unsafe extern "C" {
    fn cp_open(
        src: *const c_char,
        name: *mut c_char,
        capacity: usize,
        limit: *mut u64,
    ) -> *mut c_void;
    fn cp_drop(p: *mut c_void);
    fn cp_state(p: *mut c_void, data: *const f32, bytes: usize) -> *mut c_void;
    fn cp_run(
        p: *mut c_void,
        state: *mut c_void,
        mode: u32,
        dims: *const u32,
        io: *mut f32,
        bytes: usize,
    ) -> f64;
}
struct Handle(NonNull<c_void>);
impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { cp_drop(self.0.as_ptr()) }
    }
}
pub struct Metal {
    ctx: Handle,
    pub name: String,
    pub recommended_bytes: u64,
}
#[derive(Debug)]
pub struct Forward {
    pub x: Vec<f64>,
    pub seconds: f64,
    pub iterations: usize,
    pub device_residual: f64,
    pub residual: f64,
}
#[derive(Debug)]
pub struct Timing {
    pub device_seconds: f64,
    pub upload: usize,
    pub readback: usize,
    pub buffer_bytes: usize,
}
pub struct Batch<'a> {
    _engine: &'a Metal,
    _state: Handle,
    results: Vec<Result<Forward, Error>>,
    pub timing: Timing,
}
impl Batch<'_> {
    pub fn results(&self) -> &[Result<Forward, Error>] {
        &self.results
    }
}
fn fp(v: f64) -> Result<f32, Error> {
    let y = v as f32;
    if v == 0. || y.is_normal() {
        Ok(y)
    } else {
        Err(Error::Unsupported)
    }
}
fn prepare(g: &Grid, mu: f64, s: &mut [f32]) -> Result<(), Error> {
    if mu <= 0. {
        return Err(Error::Unsupported);
    }
    let m = fp(mu)?;
    let model = Problem::new(g).map_err(|_| Error::Unsupported)?;
    let seed = model.seed().map_err(|_| Error::Unsupported)?;
    let left = model.ranges(0).map_err(|_| Error::Unsupported)?.0;
    let right = model.ranges(1).map_err(|_| Error::Unsupported)?.0;
    if left
        .iter()
        .zip(right)
        .any(|(a, b)| a.hi.is_none() && b.hi.is_none())
    {
        return Err(Error::Unsupported);
    }
    let n = g.fixed.len();
    let mut j = 2;
    for i in 0..n {
        s[j] = fp(seed.x[i])?;
        if g.fixed[i].is_some() && s[j] as f64 != seed.x[i] {
            return Err(Error::Unsupported);
        }
        s[j + 1] = if g.fixed[i].is_some() { 1. } else { 0. };
        if i + 1 < n {
            s[j + 2] = fp(g.spans[i])?;
        }
        j += 12;
    }
    let mut count = 0;
    for (i, rows) in g.stages.iter().enumerate() {
        if model.stages[i].len() != rows.len() {
            return Err(Error::Unsupported);
        }
        for r in rows {
            let (l, h) = r.coefficients().map_err(|_| Error::Unsupported)?;
            let b = r.bounds();
            let data = [
                i as f32,
                if matches!(r.at, Endpoint::Right) {
                    1.
                } else {
                    0.
                },
                fp(r.row.a)?,
                fp(r.row.b)?,
                fp(b.lower)?,
                fp(b.upper)?,
                fp(l)?,
                fp(h)?,
            ];
            if data[4] >= data[5] {
                return Err(Error::Unsupported);
            }
            s[j..j + 8].copy_from_slice(&data);
            j += 8;
            count += 1;
        }
    }
    s[1] = count as f32;
    s[0] = m;
    Ok(())
}
impl Metal {
    pub fn new() -> Result<Self, Error> {
        let src = CString::new(include_str!("solver.metal")).unwrap();
        let mut name = [0; 256];
        let mut limit = 0;
        let ctx = Handle(
            NonNull::new(unsafe {
                cp_open(src.as_ptr(), name.as_mut_ptr(), name.len(), &mut limit)
            })
            .ok_or(Error::Unavailable)?,
        );
        Ok(Self {
            ctx,
            name: unsafe { CStr::from_ptr(name.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
            recommended_bytes: limit,
        })
    }
    fn dispatch(
        &self,
        state: &Handle,
        mode: u32,
        dims: [u32; 4],
        io: &mut [f32],
    ) -> Result<f64, Error> {
        let t = unsafe {
            cp_run(
                self.ctx.0.as_ptr(),
                state.0.as_ptr(),
                mode,
                dims.as_ptr(),
                io.as_mut_ptr(),
                size_of_val(io),
            )
        };
        if t >= 0. && t.is_finite() {
            Ok(t)
        } else {
            Err(Error::Dispatch)
        }
    }
    /// Equal node counts, one positive barrier parameter per lane.
    pub fn solve<'a>(&'a self, grids: &[Grid], mus: &[f64]) -> Result<Batch<'a>, Error> {
        let batch = grids.len();
        let n = grids.first().ok_or(Error::Shape)?.fixed.len();
        if batch != mus.len()
            || batch > 65536
            || n > 1024
            || grids.iter().any(|g| g.fixed.len() != n)
        {
            return Err(Error::Shape);
        }
        let rows = grids
            .iter()
            .map(|g| g.stages.iter().map(Vec::len).sum::<usize>())
            .max()
            .unwrap();
        if rows > 8192 {
            return Err(Error::Shape);
        }
        let stride = 2 + 12 * n + 8 * rows;
        let width = 4 + n;
        if batch * (stride + width) > 1 << 26 {
            return Err(Error::Allocation);
        }
        let mut input = vec![0.; batch * stride];
        for ((g, &mu), s) in grids.iter().zip(mus).zip(input.chunks_exact_mut(stride)) {
            if prepare(g, mu, s).is_err() {
                s[0] = 0.;
            }
        }
        let upload = size_of_val(input.as_slice());
        let state = Handle(
            NonNull::new(unsafe { cp_state(self.ctx.0.as_ptr(), input.as_ptr(), upload) })
                .ok_or(Error::Allocation)?,
        );
        let mut io = vec![0.; batch * width];
        let device_seconds = self.dispatch(
            &state,
            0,
            [batch as u32, n as u32, stride as u32, width as u32],
            &mut io,
        )?;
        let results = io
            .chunks_exact(width)
            .enumerate()
            .map(|(i, y)| {
                match y[0] {
                    0. => {}
                    1. => return Err(Error::Unsupported),
                    3. => return Err(Error::Stalled),
                    4. => return Err(Error::IterationLimit),
                    _ => return Err(Error::Numerical),
                }
                let x: Vec<_> = y[4..].iter().map(|&x| x as f64).collect();
                let (t, residual) = replay_gpu(&grids[i], &x, mus[i]).ok_or(Error::Audit)?;
                let seconds = y[1] as f64;
                if residual > 1e-4
                    || !seconds.is_finite()
                    || (seconds - t).abs() > 2. * n as f64 * f32::EPSILON as f64 * t
                {
                    return Err(Error::Audit);
                }
                Ok(Forward {
                    x,
                    seconds,
                    iterations: y[3] as usize,
                    device_residual: y[2] as f64,
                    residual,
                })
            })
            .collect();
        let readback = size_of_val(io.as_slice());
        Ok(Batch {
            _engine: self,
            _state: state,
            results,
            timing: Timing {
                device_seconds,
                upload,
                readback,
                buffer_bytes: upload + readback,
            },
        })
    }
}
