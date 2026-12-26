use super::Error;
use crate::{
    barrier::replay_gpu,
    budget::Budget,
    grid::{Endpoint, Grid},
    interior::{PhaseFailure, Problem},
};
use std::{
    ffi::{CStr, c_char, c_void},
    mem::size_of_val,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

unsafe extern "C" {
    fn cpc_available(path: *const c_char) -> i32;
    fn cpc_capture_info(stream: *mut c_void, capturing: *mut i32, id: *mut u64) -> i32;
    fn cpc_copy(
        engine: *mut c_void,
        dst: usize,
        src: usize,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn cpc_launch(
        engine: *mut c_void,
        kernel: u32,
        batch: u32,
        stream: *mut c_void,
        args: *mut *mut c_void,
    ) -> i32;
    fn cpc_open_stream(
        src: *const c_char,
        name: *mut c_char,
        capacity: usize,
        limit: *mut u64,
        created: *mut i32,
        stream: *mut c_void,
        ordinal: i32,
        kernel_count: i32,
    ) -> *mut c_void;
    fn cpc_drop(p: *mut c_void);
    fn cpc_open_f64(src: *const c_char, limit: *mut u64, created: *mut i32) -> *mut c_void;
    fn cpc_phase_one_f64(
        state: *mut c_void,
        dims: *const u32,
        output: *mut f64,
        bytes: usize,
    ) -> i32;
    fn cpc_state(p: *mut c_void, data: *const c_void, bytes: usize) -> *mut c_void;
    fn cpc_run(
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
        unsafe { cpc_drop(self.0.as_ptr()) }
    }
}
unsafe impl Send for Handle {}

struct Context {
    device: NonNull<c_void>,
}
unsafe impl Sync for Context {}
unsafe impl Send for Context {}

#[repr(u32)]
#[derive(Clone, Copy)]
pub enum Kernel {
    Forward,
    Products,
    PackAndPhaseOne,
    PackSmall,
    PackSingle,
    UnpackForward,
    PackVjp,
    UnpackVjp,
    PackJvp,
    UnpackJvp,
}

pub fn has_cuda() -> bool {
    unsafe { cpc_available(std::ptr::null()) != 0 }
}
pub fn load_nvrtc(path: &CStr) -> bool {
    unsafe { cpc_available(path.as_ptr()) != 0 }
}
#[allow(clippy::missing_safety_doc)]
pub unsafe fn stream_capture_info(stream: *mut c_void) -> Result<(bool, u64), Error> {
    let mut capturing = 0;
    let mut id = 0;
    if unsafe { cpc_capture_info(stream, &mut capturing, &mut id) } == 0 {
        Ok((capturing != 0, id))
    } else {
        Err(Error::Dispatch)
    }
}

static INITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub fn initializations() -> usize {
    INITS.load(std::sync::atomic::Ordering::Relaxed)
}

#[derive(Clone)]
pub struct Cuda {
    ctx: Arc<Context>,
    pub name: String,
    pub recommended_bytes: u64,
}
#[derive(Debug)]
pub struct Forward {
    pub mu: f64,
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
pub type Batch<'a> = OwnedBatch;
pub struct OwnedBatch {
    engine: Cuda,
    n: usize,
    stride: usize,
    counts: Vec<usize>,
    inexact: Vec<Vec<(usize, f64)>>,
    state: Mutex<Handle>,
    results: Vec<Result<Forward, Error>>,
    limited: std::collections::BTreeMap<usize, Forward>,
    pub timing: Timing,
}
impl Forward {
    pub fn assess(&self, grid: &Grid, target: f64) -> Budget {
        grid.assess_export(&self.x, self.seconds, self.mu, None, target)
    }
}
impl OwnedBatch {
    pub fn profile(&self, lane: usize) -> Option<&Forward> {
        self.results
            .get(lane)?
            .as_ref()
            .ok()
            .or_else(|| self.limited.get(&lane))
    }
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

fn ordinary_seed(x: f32) -> bool {
    x == 0. || (115..139).contains(&((x.to_bits() >> 23) & 255))
}

fn prepare(g: &Grid, mu: f64, s: &mut [f32], inexact: &mut Vec<(usize, f64)>) -> Result<(), Error> {
    if mu <= 0. {
        return Err(Error::Unsupported);
    }
    let m = fp(mu)?;
    let seed = if let Some((seed, _)) = g.fast_phase_one() {
        seed
    } else {
        let model = Problem::new(g).map_err(|_| Error::Unsupported)?;
        model
            .bounded_seed()
            .map_err(|_| Error::Unsupported)?
            .ok_or(Error::Unsupported)?
    };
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
        for r in rows {
            let (mut l, mut h) = r.coefficients().map_err(|_| Error::Unsupported)?;
            let span = g.spans[i];
            let right = matches!(r.at, Endpoint::Right);

            if r.row.b != 0. {
                let selected = if right { &mut h } else { &mut l };
                *selected = r
                    .row
                    .b
                    .mul_add(span, if right { r.row.a } else { -r.row.a })
                    / span;
            }
            if span != f64::from(span as f32) {
                inexact.push((count, if right { span } else { -span }));
            }

            let b = r.bounds();
            let selected = if right { h } else { l };
            let lift = if selected != 0. && (selected as f32).abs() < f32::MIN_POSITIVE {
                let exponent = ((selected.to_bits() >> 52) & 2047) as i32 - 1023;
                let mut shift = -126 - exponent;
                if r.row.a == 0. {
                    shift = shift.max(-b.lower.abs().max(b.upper.abs()).log2().floor() as i32);
                }
                fp(2_f64.powi(shift))?
            } else {
                1.
            };
            if (g.fixed[i].is_some() || l == 0.) && (g.fixed[i + 1].is_some() || h == 0.) {
                let value = r
                    .value(seed.x[i], seed.x[i + 1])
                    .map_err(|_| Error::Unsupported)?;
                if !(b.lower < value && value < b.upper) {
                    return Err(Error::Unsupported);
                }
            }

            let mut data = [
                (2 * i + usize::from(right)) as f32,
                lift,
                fp(r.row.a)? * lift,
                fp(r.row.b * f64::from(lift))?,
                fp(b.lower)? * lift,
                fp(b.upper)? * lift,
                fp(l * f64::from(lift))?,
                fp(h * f64::from(lift))?,
            ];
            if data[4] >= data[5] || (lift != 1. && data.iter().any(|x| !x.is_finite())) {
                return Err(Error::Unsupported);
            }

            let largest = data[2..].iter().fold(0_f32, |m, x| m.max(x.abs()));

            let biased = largest.to_bits() >> 23;
            if biased != 127 && lift == 1. {
                let scale = f32::from_bits((254 - biased).max(1) << 23);
                if data[2..]
                    .iter()
                    .all(|&x| x == 0. || (x * scale).is_normal())
                {
                    data[1] = scale;
                    for x in &mut data[2..] {
                        *x *= scale;
                    }
                }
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
impl Cuda {
    pub fn new() -> Result<Self, Error> {
        Self::open(std::ptr::null_mut(), -1)
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn for_stream(stream: *mut c_void, ordinal: i32) -> Result<Self, Error> {
        if stream.is_null() || ordinal < 0 {
            return Err(Error::Shape);
        }
        Self::open(stream, ordinal)
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn copy_async(
        &self,
        dst: usize,
        src: usize,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        if unsafe { cpc_copy(self.ctx.device.as_ptr(), dst, src, bytes, stream) } == 0 {
            Ok(())
        } else {
            Err(Error::Dispatch)
        }
    }

    fn open(stream: *mut c_void, ordinal: i32) -> Result<Self, Error> {
        let src = concat!(
            include_str!("solver.cu"),
            r#"
extern "C" __global__ void pack_jvp(float *scratch,const float *seed,const bool *mask,
                                    const Layout& layout,Params p){
    uint lane=blockIdx.x*blockDim.x+threadIdx.x;
    if(lane>=p.batch)return;
    float *io=scratch+lane*p.width;
    io[0]=0;
    if(!mask[lane])return;
    const GridPoint *grid=(const GridPoint *)(&layout+1);
    const float *ends=(const float *)(grid+p.n);
    const float *data=seed+lane*uint(layout.inputs);
    bool ordinary=true;
    for(uint i=0;i<uint(layout.inputs);i++){
        if(!representable(data[i]))return;
        ordinary=ordinary && modest(data[i]);
    }
    for(uint i=0;i<p.n;i++)io[1+i]=grid[i].kind>0?data[uint(grid[i].kind)-1]:0;
    uint m=(p.stride-2-12*p.n)/8,corrected=0;
    float *dr=io+1+p.n,*pairs=dr+4*m;
    for(uint i=0;i<4*m;i++)dr[i]=data[uint(layout.fixed_count)+i];
    for(uint j=0;j<m;j++){
        uint endpoint=uint(ends[j]);
        const GridPoint& g=grid[endpoint>>1];
        float a=dr[4*j],b=dr[4*j+1];
        pairs[2*j+1]=0;
        if(g.tail && a && b){
            Wide d=selected_derivative(endpoint&1?a:-a,b,g);
            if(abs(rounded(d))<=abs(b)){
                pairs[2*j]=d.m;
                pairs[2*j+1]=float(d.e+512);
                corrected=j+1;
            }
        }
    }
    io[0]=corrected?-float(2+corrected):(ordinary?1:-1);
}
extern "C" __global__ void unpack_jvp(float *result,const float *scratch,Params p){
    uint lane=blockIdx.x*blockDim.x+threadIdx.x;
    if(lane>=p.batch)return;
    const float *io=scratch+lane*p.width,*y=io+p.width-2*p.n;
    bool ok=io[0]==1;
    for(uint i=0;i<2*p.n && ok;i++)ok=isfinite(y[i]);
    for(uint i=0;i<2*p.n;i++)result[lane*2*p.n+i]=ok?y[i]:NAN;
}
"#,
            "\0"
        );
        let mut created = 0;
        let mut name = [0; 256];
        let mut limit = 0;
        let ctx = NonNull::new(unsafe {
            cpc_open_stream(
                src.as_ptr().cast(),
                name.as_mut_ptr(),
                name.len(),
                &mut limit,
                &mut created,
                stream,
                ordinal,
                Kernel::UnpackJvp as i32 + 1,
            )
        })
        .ok_or(Error::Unavailable)?;
        INITS.fetch_add(created as usize, std::sync::atomic::Ordering::Relaxed);
        Ok(Self {
            ctx: Arc::new(Context { device: ctx }),
            name: unsafe { CStr::from_ptr(name.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
            recommended_bytes: limit,
        })
    }
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn launch(
        &self,
        kernel: Kernel,
        batch: u32,
        stream: *mut c_void,
        arguments: &mut [*mut c_void],
    ) -> Result<(), Error> {
        let count = match kernel {
            Kernel::Forward | Kernel::Products | Kernel::UnpackJvp => 3,
            Kernel::PackAndPhaseOne | Kernel::UnpackVjp | Kernel::PackJvp => 5,
            Kernel::PackSingle | Kernel::PackSmall | Kernel::PackVjp => 4,
            Kernel::UnpackForward => 7,
        };
        if arguments.len() != count
            || arguments.iter().any(|p| p.is_null())
            || !(1..=65536).contains(&batch)
        {
            return Err(Error::Shape);
        }
        if unsafe {
            cpc_launch(
                self.ctx.device.as_ptr(),
                kernel as u32,
                batch,
                stream,
                arguments.as_mut_ptr(),
            )
        } == 0
        {
            Ok(())
        } else {
            Err(Error::Dispatch)
        }
    }
    fn dispatch(
        &self,
        state: &Handle,
        mode: u32,
        dims: [u32; 4],
        io: &mut [f32],
    ) -> Result<f64, Error> {
        let t = unsafe {
            cpc_run(
                self.ctx.device.as_ptr(),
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
    pub fn solve_budget(
        &self,
        grids: &[Grid],
        target: f64,
    ) -> Result<(OwnedBatch, Vec<Budget>), Error> {
        if !target.is_normal() || target <= 0. {
            return Err(Error::Unsupported);
        }
        let mus: Vec<_> = grids
            .iter()
            .map(|g| g.budget_mu(target).unwrap_or(0.))
            .collect();
        let batch = self.solve(grids, &mus)?;
        let budgets = grids
            .iter()
            .enumerate()
            .map(|(i, g)| {
                batch
                    .profile(i)
                    .map_or(Budget::Unverified, |p| p.assess(g, target))
            })
            .collect();
        Ok((batch, budgets))
    }

    pub fn solve(&self, grids: &[Grid], mus: &[f64]) -> Result<OwnedBatch, Error> {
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
        let mut inexact = vec![Vec::new(); batch];
        for (((g, &mu), s), meta) in grids
            .iter()
            .zip(mus)
            .zip(input.chunks_exact_mut(stride))
            .zip(&mut inexact)
        {
            if prepare(g, mu, s, meta).is_err() {
                s[0] = 0.;
            }
        }
        let upload = size_of_val(input.as_slice());
        let state = Handle(
            NonNull::new(unsafe {
                cpc_state(self.ctx.device.as_ptr(), input.as_ptr().cast(), upload)
            })
            .ok_or(Error::Allocation)?,
        );
        let mut io = vec![0.; batch * width];
        let device_seconds = self.dispatch(
            &state,
            0,
            [batch as u32, n as u32, stride as u32, width as u32],
            &mut io,
        )?;
        let mut limited = std::collections::BTreeMap::new();
        let results = io
            .chunks_exact(width)
            .enumerate()
            .map(|(i, y)| {
                match y[0] {
                    0. | 5. => {}
                    1. => return Err(Error::Unsupported),
                    3. => return Err(Error::Stalled),
                    4. => return Err(Error::IterationLimit),
                    _ => return Err(Error::Numerical),
                }
                let x: Vec<_> = y[4..].iter().map(|&x| x as f64).collect();
                let (t, residual) = replay_gpu(&grids[i], &x, mus[i]).ok_or(Error::Audit)?;
                let seconds = y[1] as f64;
                if (y[0] == 0. && residual > 1e-4)
                    || !seconds.is_finite()
                    || (seconds - t).abs() > 2. * n as f64 * f32::EPSILON as f64 * t
                {
                    return Err(Error::Audit);
                }
                let profile = Forward {
                    mu: mus[i],
                    x,
                    seconds,
                    iterations: y[3] as usize,
                    device_residual: y[2] as f64,
                    residual,
                };
                if y[0] == 5. {
                    limited.insert(i, profile);
                    Err(Error::PrecisionLimit)
                } else {
                    Ok(profile)
                }
            })
            .collect();
        let readback = size_of_val(io.as_slice());
        Ok(OwnedBatch {
            engine: self.clone(),
            n,
            stride,
            inexact,
            counts: input.chunks_exact(stride).map(|s| s[1] as usize).collect(),
            state: Mutex::new(state),
            results,
            limited,
            timing: Timing {
                device_seconds,
                upload,
                readback,
                buffer_bytes: upload + readback,
            },
        })
    }
}

use crate::barrier::implicit::{Parameters, Profile};
pub struct Products<T> {
    pub results: Vec<Result<T, Error>>,
    pub timing: Timing,
}
impl OwnedBatch {
    fn products<T>(
        &self,
        count: usize,
        scratch: usize,
        pack: impl Fn(usize, usize, &mut [f32]) -> Result<f32, Error>,
        read: impl Fn(usize, &[f32]) -> T,
    ) -> Result<Products<T>, Error> {
        if count != self.results.len() {
            return Err(Error::Shape);
        }
        let n = self.n;
        let width = 1 + n + scratch.max(2 * n) + 4 * self.counts.iter().max().unwrap();
        if count * (width + self.stride) > 1 << 26 {
            return Err(Error::Allocation);
        }
        let mut io = vec![0.; count * width];
        let mut errors = Vec::new();
        for (i, lane) in io.chunks_exact_mut(width).enumerate() {
            let result = self.results[i]
                .as_ref()
                .map_err(|e| *e)
                .and_then(|_| pack(i, self.counts[i], lane));
            errors.push(result.map(|mode| lane[0] = mode));
        }
        let device_seconds = self.engine.dispatch(
            &*self.state.lock().map_err(|_| Error::Dispatch)?,
            1,
            [count as u32, n as u32, self.stride as u32, width as u32],
            &mut io,
        )?;
        let results = io
            .chunks_exact(width)
            .zip(errors)
            .enumerate()
            .map(|(i, (lane, status))| {
                status?;
                if lane[0] == -2. {
                    return Err(Error::IllConditioned);
                }
                if lane[0] != 1. || lane.iter().any(|x| !x.is_finite()) {
                    return Err(Error::Numerical);
                }
                Ok(read(i, lane))
            })
            .collect();
        let bytes = size_of_val(io.as_slice());
        Ok(Products {
            results,
            timing: Timing {
                device_seconds,
                upload: bytes,
                readback: bytes,
                buffer_bytes: count * self.stride * 4 + bytes,
            },
        })
    }
    pub fn jvp(&self, d: &[Parameters]) -> Result<Products<Profile>, Error> {
        let n = self.n;
        self.products(
            d.len(),
            self.inexact
                .iter()
                .filter_map(|rows| rows.last())
                .map(|&(j, _)| 2 * (j + 1))
                .max()
                .unwrap_or(0),
            |i, m, lane| {
                let v = &d[i];
                if v.fixed.len() != n || v.rows.len() != m {
                    return Err(Error::Shape);
                }
                let mut ordinary = true;
                for (out, &x) in lane[1..]
                    .iter_mut()
                    .zip(v.fixed.iter().chain(v.rows.iter().flatten()))
                {
                    *out = fp(x)?;
                    ordinary &= ordinary_seed(*out);
                }

                let (raw, corrections) = lane[1 + n..].split_at_mut(4 * m);
                let mut corrected = 0;
                for &(j, signed_span) in &self.inexact[i] {
                    let da = f64::from(raw[4 * j]);
                    let db = f64::from(raw[4 * j + 1]);
                    if da == 0. || db == 0. {
                        continue;
                    }
                    let dd = db.mul_add(signed_span, da) / signed_span;
                    if dd.abs() <= db.abs() {
                        let shift = ((dd.to_bits() >> 52) & 2047) as i32 - 1023;
                        let shift = if dd == 0. { 0 } else { shift };
                        corrections[2 * j] =
                            (dd * f64::from_bits(((1023 - shift) as u64) << 52)) as f32;
                        corrections[2 * j + 1] = (shift + 512) as f32;
                        corrected = j + 1;
                    }
                }

                Ok(if corrected != 0 {
                    -((2 + corrected) as f32)
                } else if ordinary {
                    1.
                } else {
                    -1.
                })
            },
            |_, lane| {
                let a = &lane[lane.len() - 2 * n..];
                Profile {
                    x: a[..n].iter().map(|&v| v as f64).collect(),
                    u: a[n..2 * n - 1].iter().map(|&v| v as f64).collect(),
                    seconds: a[2 * n - 1] as f64,
                }
            },
        )
    }
    pub fn vjp(&self, w: &[Profile]) -> Result<Products<Parameters>, Error> {
        let n = self.n;
        self.products(
            w.len(),
            0,
            |i, _, lane| {
                let v = &w[i];
                if v.x.len() != n || v.u.len() != n - 1 {
                    return Err(Error::Shape);
                }
                let start = lane.len() - 2 * n;
                let mut ordinary = true;
                for (out, &x) in lane[start..]
                    .iter_mut()
                    .zip(v.x.iter().chain(&v.u).chain([&v.seconds]))
                {
                    *out = fp(x)?;
                    ordinary &= ordinary_seed(*out);
                }
                Ok(if ordinary { 2. } else { -2. })
            },
            |i, lane| Parameters {
                fixed: lane[1..=n].iter().map(|&v| v as f64).collect(),
                rows: lane[n + 1..n + 1 + 4 * self.counts[i]]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|r| r.map(f64::from))
                    .collect(),
            },
        )
    }
}

pub struct CudaF64 {
    ctx: Context,
    limit: u64,
}

pub type PhaseOneResult = Result<Vec<f64>, PhaseFailure>;

struct PhaseBatch {
    state: Handle,
    dims: [u32; 4],
}

impl CudaF64 {
    pub fn new() -> Result<Self, Error> {
        let src = concat!(include_str!("solver_f64.cu"), "\0");
        let mut created = 0;
        let mut limit = 0;
        let device =
            NonNull::new(unsafe { cpc_open_f64(src.as_ptr().cast(), &mut limit, &mut created) })
                .ok_or(Error::Unavailable)?;
        INITS.fetch_add(created as usize, std::sync::atomic::Ordering::Relaxed);
        Ok(Self {
            ctx: Context { device },
            limit,
        })
    }

    pub fn phase_one(&self, grids: &[Grid]) -> Result<Vec<PhaseOneResult>, Error> {
        self.prepare(grids, 0.)?.run()
    }

    fn prepare(&self, grids: &[Grid], fill: f64) -> Result<PhaseBatch, Error> {
        let batch = grids.len();
        let n = grids.first().ok_or(Error::Shape)?.fixed.len();
        if batch > 65536 || n > 1024 || grids.iter().any(|g| g.fixed.len() != n) {
            return Err(Error::Shape);
        }
        let mut rows = 0;
        for grid in grids {
            let mut count = 0;
            for stage in &grid.stages {
                if stage.len() > 64 {
                    return Err(Error::Shape);
                }
                count += stage.len();
            }
            rows = rows.max(count);
        }
        if rows > 8192 {
            return Err(Error::Shape);
        }
        let stride = 5 * n + 11 * rows;
        let words = batch.checked_mul(stride + n + 1).ok_or(Error::Allocation)?;
        let bytes = words
            .checked_mul(size_of::<f64>())
            .ok_or(Error::Allocation)?;
        if bytes > 1 << 28 || bytes as u64 > self.limit {
            return Err(Error::Allocation);
        }
        let mut input = vec![fill; words];
        for (grid, lane) in grids
            .iter()
            .zip(input[batch * (n + 1)..].chunks_exact_mut(stride))
        {
            let (nodes, packed) = lane.split_at_mut(3 * n);
            let mut j = 0;
            for (i, fixed) in grid.fixed.iter().enumerate() {
                nodes[3 * i] = fixed.unwrap_or(-1.);
                nodes[3 * i + 2] = j as f64;
                if i + 1 == n {
                    break;
                }
                nodes[3 * i + 1] = grid.spans[i];
                for row in &grid.stages[i] {
                    packed[5 * j..5 * j + 5].copy_from_slice(&[
                        row.row.a,
                        row.row.b,
                        row.bounds().lower,
                        row.bounds().upper,
                        f64::from(matches!(row.at, Endpoint::Right)),
                    ]);
                    j += 1;
                }
            }
        }
        let state = Handle(
            NonNull::new(unsafe {
                cpc_state(self.ctx.device.as_ptr(), input.as_ptr().cast(), bytes)
            })
            .ok_or(Error::Allocation)?,
        );
        Ok(PhaseBatch {
            state,
            dims: [batch as u32, n as u32, stride as u32, rows as u32],
        })
    }
}

impl PhaseBatch {
    fn run(&mut self) -> Result<Vec<PhaseOneResult>, Error> {
        let width = self.dims[1] as usize + 1;
        let mut output = vec![0.; self.dims[0] as usize * width];
        if unsafe {
            cpc_phase_one_f64(
                self.state.0.as_ptr(),
                self.dims.as_ptr(),
                output.as_mut_ptr(),
                size_of_val(output.as_slice()),
            )
        } != 0
        {
            return Err(Error::Dispatch);
        }
        output
            .chunks_exact(width)
            .map(|lane| {
                Ok(match lane[0] {
                    1. => Ok(lane[1..].to_vec()),
                    2. => Err(PhaseFailure::Infeasible),
                    3. => Err(PhaseFailure::BoundaryOnly),
                    0. => Err(PhaseFailure::Unresolved),
                    _ => return Err(Error::Dispatch),
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physical::{Bounds, Row};

    #[test]
    fn strictly_interior_eliminated_rows_keep_their_slots() {
        let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
        for (i, b) in [(0, 0.), (1, 1.)] {
            g.add(
                i,
                Endpoint::Left,
                Row::new(1., b, Bounds::new(-1., 1.).unwrap()).unwrap(),
            )
            .unwrap();
        }
        let mut state = [0.; 128];
        prepare(&g, 0.02, &mut state, &mut vec![]).unwrap();
        assert_eq!(state[1], 2.);
    }

    #[test]
    fn equal_kernel_counts_do_not_alias_programs() {
        let double = CudaF64::new().unwrap();
        let mut name = [0; 256];
        let mut limit = 0;
        let mut created = 0;
        let single = unsafe {
            cpc_open_stream(
                concat!(include_str!("solver.cu"), "\0").as_ptr().cast(),
                name.as_mut_ptr(),
                name.len(),
                &mut limit,
                &mut created,
                std::ptr::null_mut(),
                -1,
                1,
            )
        };
        assert!(!single.is_null());
        assert_ne!(single, double.ctx.device.as_ptr());
        assert_eq!(double.ctx.device, CudaF64::new().unwrap().ctx.device);
    }

    #[test]
    fn phase_one_recycled_storage() {
        let gpu = CudaF64::new().unwrap();
        let grids = [(1., 3.), (-2., -1.), (1., 1.), (1., 1f64.next_up())].map(|(lo, hi)| {
            let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
            g.add(
                0,
                Endpoint::Right,
                Row::new(0., 1., Bounds::new(lo, hi).unwrap()).unwrap(),
            )
            .unwrap();
            g
        });
        let expected = vec![
            Ok(vec![0., 2., 0.]),
            Err(PhaseFailure::Infeasible),
            Err(PhaseFailure::BoundaryOnly),
            Err(PhaseFailure::Unresolved),
        ];
        for poison in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e-5,
            1e5,
            f64::from_bits(0xdeadbeefdeadbeef),
        ] {
            let mut batch = gpu.prepare(&grids, poison).unwrap();
            for _ in 0..3 {
                assert_eq!(batch.run().unwrap(), expected);
            }
        }
    }
}
