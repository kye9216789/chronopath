use super::{Context, Error, NonNull, c_char, c_void, cpc_launch};
use crate::jerk::{Layout, Model, Options};

unsafe extern "C" {
    fn cpc_open_jerk(
        src: *const c_char,
        fp32: i32,
        stream: *mut c_void,
        ordinal: i32,
    ) -> *mut c_void;
    fn cpc_jerk_attributes(engine: *mut c_void, kernel: i32, out: *mut i32) -> i32;
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct JerkLayout {
    batch: u32,
    n: u32,
    d: u32,
    model: u32,
    mu: f64,
    beta: f64,
    fraction: f64,
    tolerance: f64,
    flags: u32,
    padding: u32,
}
impl JerkLayout {
    pub fn new(batch: usize, n: usize, d: usize, o: Options) -> Result<Self, Error> {
        Self::with_layout(batch, n, d, o, Layout::default())
    }
    pub fn with_layout(
        batch: usize,
        n: usize,
        d: usize,
        o: Options,
        packing: Layout,
    ) -> Result<Self, Error> {
        if !(1..=65536).contains(&batch)
            || !(3..=1024).contains(&n)
            || !(1..=1 << 25).contains(&d)
            || !o.mu.is_finite()
            || o.mu <= 0.
            || !o.beta.is_finite()
            || o.beta <= 0.
            || !(0.0..=1.).contains(&o.fraction)
            || o.tolerance.is_some_and(|t| !(t > 0. && t < 1e-9))
        {
            return Err(Error::Shape);
        }
        let width = packing.packing(n, d).map_err(|_| Error::Shape)?.param_len();
        if width > ((1 << 25) / batch).saturating_sub(14 * n) / 2 {
            return Err(Error::Allocation);
        }
        let layout = Self {
            flags: packing.flags(),
            padding: 0,
            batch: batch as _,
            n: n as _,
            d: d as _,
            model: match o.model {
                Model::A => 0,
                Model::B => 1,
                Model::CThenB => 2,
            },
            mu: o.mu,
            beta: o.beta,
            fraction: o.fraction,
            tolerance: o.tolerance.unwrap_or(0.),
        };
        Ok(layout)
    }
    pub fn param_len(self) -> usize {
        Layout::from_flags(self.flags)
            .unwrap()
            .packing(self.n as usize, self.d as usize)
            .unwrap()
            .param_len()
    }
    pub fn output_len(self) -> usize {
        2 * self.n as usize + 1 + (self.n as usize - 2) * self.d as usize
    }
    pub fn state_len(self) -> usize {
        7 * self.n as usize + self.param_len() + 1
    }
    pub fn scratch_len(self) -> usize {
        14 * self.n as usize + 2 * self.param_len()
    }
    pub const AUTO_DIAGNOSTICS: usize = crate::jerk::AUTO_DIAGNOSTICS;
    pub const DIAGNOSTICS: usize = 16;
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct JerkForward {
    pub grid: *const f64,
    pub fixed: *const i32,
    pub params: *const c_void,
    pub output: *mut c_void,
    pub state: *mut f64,
    pub status: *mut i32,
    pub diagnostics: *mut f64,
    pub scratch: *mut f64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct JerkProduct {
    pub state: *const f64,
    pub status: *const i32,
    pub seed: *const c_void,
    pub output: *mut c_void,
    pub errors: *mut i32,
    pub residual: *mut f64,
    pub scratch: *mut f64,
}
#[derive(Clone, Copy)]
#[repr(i32)]
pub enum JerkMode {
    Jvp = 1,
    Vjp = 2,
    BatchReduce = 3,
}
pub struct JerkCuda {
    fp32: bool,
    ctx: Context,
    stream: *mut c_void,
}
#[allow(clippy::missing_safety_doc)]
impl JerkCuda {
    pub unsafe fn for_stream(fp32: bool, stream: *mut c_void, ordinal: i32) -> Result<Self, Error> {
        let src = if fp32 {
            concat!("using Real=float;\n", include_str!("../jerk.cu"), "\0")
        } else {
            concat!("using Real=double;\n", include_str!("../jerk.cu"), "\0")
        };
        let device =
            NonNull::new(unsafe { cpc_open_jerk(src.as_ptr().cast(), fp32 as _, stream, ordinal) })
                .ok_or(Error::Unavailable)?;
        Ok(Self {
            fp32,
            ctx: Context { device },
            stream,
        })
    }
    pub fn attributes(&self, kernel: i32) -> Result<[i32; 3], Error> {
        let mut a = [0; 3];
        if unsafe { cpc_jerk_attributes(self.ctx.device.as_ptr(), kernel, a.as_mut_ptr()) } != 0 {
            return Err(Error::Dispatch);
        }
        Ok(a)
    }
    fn validate(
        &self,
        layout: JerkLayout,
        spans: &[(usize, usize, usize)],
        inputs: usize,
    ) -> Result<(), Error> {
        if layout.flags & !31 != 0 || (self.fp32 && layout.flags != 0) {
            return Err(Error::Shape);
        }
        for (i, &(start, len, width)) in spans.iter().enumerate() {
            if start == 0 || start % width != 0 {
                return Err(Error::Shape);
            }
            let end = start
                .checked_add(len.checked_mul(width).ok_or(Error::Shape)?)
                .ok_or(Error::Shape)?;
            if i >= inputs
                && spans[..i]
                    .iter()
                    .any(|&(p, n, w)| start < p + n * w && p < end)
            {
                return Err(Error::Shape);
            }
        }
        Ok(())
    }
    fn validate_forward(&self, l: JerkLayout, f: JerkForward, diag: usize) -> Result<(), Error> {
        let b = l.batch as usize;
        let w = if self.fp32 { 4 } else { 8 };
        self.validate(
            l,
            &[
                (f.grid as usize, l.n as usize, 8),
                (f.fixed as usize, l.n as usize, 4),
                (f.params as usize, b * l.param_len(), w),
                (f.output as usize, b * l.output_len(), w),
                (f.state as usize, b * l.state_len(), 8),
                (f.status as usize, b, 4),
                (f.diagnostics as usize, b * diag, 8),
                (f.scratch as usize, b * l.scratch_len(), 8),
            ],
            3,
        )
    }
    unsafe fn launch<T>(
        &self,
        k: u32,
        mut layout: JerkLayout,
        mut buffers: T,
        mut mode: i32,
    ) -> Result<(), Error> {
        let mut args = [
            std::ptr::from_mut(&mut layout).cast(),
            std::ptr::from_mut(&mut buffers).cast(),
            std::ptr::from_mut(&mut mode).cast(),
        ];
        if unsafe {
            cpc_launch(
                self.ctx.device.as_ptr(),
                k,
                layout.batch,
                self.stream,
                args.as_mut_ptr(),
            )
        } != 0
        {
            return Err(Error::Dispatch);
        }
        Ok(())
    }
    pub unsafe fn forward(&self, layout: JerkLayout, buffers: JerkForward) -> Result<(), Error> {
        self.validate_forward(layout, buffers, JerkLayout::DIAGNOSTICS)?;
        unsafe { self.launch(0, layout, buffers, 0) }
    }
    pub unsafe fn forward_auto(
        &self,
        layout: JerkLayout,
        buffers: JerkForward,
    ) -> Result<(), Error> {
        if self.fp32 {
            return Err(Error::Shape);
        }
        self.validate_forward(layout, buffers, JerkLayout::AUTO_DIAGNOSTICS)?;
        unsafe { self.launch(0, layout, buffers, 4) }
    }
    pub unsafe fn products(
        &self,
        layout: JerkLayout,
        buffers: JerkProduct,
        mode: JerkMode,
    ) -> Result<(), Error> {
        let b = layout.batch as usize;
        let w = if self.fp32 { 4 } else { 8 };
        let p = layout.param_len();
        let y = layout.output_len();
        let (seed, out) = match mode {
            JerkMode::Jvp => (b * p, b * y),
            JerkMode::Vjp => (b * y, b * p),
            JerkMode::BatchReduce => (b * y, p),
        };
        self.validate(
            layout,
            &[
                (buffers.state as usize, b * layout.state_len(), 8),
                (buffers.status as usize, b, 4),
                (buffers.seed as usize, seed, w),
                (buffers.output as usize, out, w),
                (buffers.errors as usize, b, 4),
                (buffers.residual as usize, b, 8),
                (buffers.scratch as usize, b * layout.scratch_len(), 8),
            ],
            3,
        )?;
        unsafe {
            self.launch(1, layout, buffers, mode as _)?;
        }
        if matches!(mode, JerkMode::BatchReduce) {
            unsafe {
                self.launch(2, layout, buffers, mode as _)?;
            }
        }
        Ok(())
    }
}
