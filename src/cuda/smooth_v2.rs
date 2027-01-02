use super::Error;
pub use crate::smooth_v2::{Batch, Layout, Products};
use std::{
    ffi::{c_char, c_void},
    mem::size_of_val,
    ptr::{NonNull, null, null_mut},
};

type Handle = *mut c_void;
type Result<T> = std::result::Result<T, Error>;
const SOURCE: &str = concat!(include_str!("smooth_v2.cu"), "\0");

unsafe extern "C" {
    fn cpc_open_smooth(src: *const c_char, stream: Handle, ordinal: i32) -> Handle;
    fn cpc_smooth_launch(
        engine: Handle,
        stream: Handle,
        batch: u32,
        products: i32,
        args: *mut Args,
    ) -> i32;
    fn cpc_smooth_owned(
        engine: Handle,
        args: *mut Args,
        batch: u32,
        products: i32,
        slots: *mut u64,
        inputs: *const *const c_void,
        outputs: *const Handle,
        bytes: *const usize,
    ) -> i32;
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Buffers {
    pub h: u64,
    pub rows: u64,
    pub p: u64,
    pub out: u64,
    pub state: u64,
    pub status: u64,
    pub seed: u64,
    pub prior: u64,
    pub scratch: u64,
}

#[repr(C)]
struct Args {
    batch: i32,
    n: i32,
    m: i32,
    k: i32,
    d: i32,
    mode: i32,
    squared: i32,
    capacity: i32,
    iterations: u32,
    stride: u64,
    mu: f64,
    tol: f64,
    buffers: Buffers,
}
impl Args {
    fn launch_flags(&self) -> i32 {
        let spans = matches!(self.batch, 1 | 16)
            && matches!(self.mode, 0 | 2)
            && (self.n, self.m, self.k, self.d, self.capacity) == (129, 15232, 0, 60932, 30464)
            && self.squared == 0
            && self.iterations == 100
            && self.mu == 1e-5
            && self.tol == 1e-9;
        i32::from(self.mode != 0) | (i32::from(spans) << 1)
    }

    fn new(l: &Layout, batch: usize, mode: i32) -> Result<Self> {
        let n = l.spans().len() + 1;
        let m = l.linear_count();
        let k = l.descriptors().len() - m;
        let d = l.input_width();
        let terminal = l.descriptors()[..m]
            .iter()
            .rev()
            .take_while(|row| row[1] == 3)
            .count();
        let conic = l.descriptors()[m..].last().is_some_and(|row| row[1] == 3);
        let projected = if conic {
            2
        } else {
            terminal
                .checked_mul(terminal)
                .and_then(|v| v.checked_add(2 * terminal))
                .ok_or(Error::Shape)?
        };
        let capacity = projected.checked_add(2 * m + k).ok_or(Error::Shape)?;
        if batch == 0
            || batch > i32::MAX as usize
            || capacity > i32::MAX as usize / 8
            || d > i32::MAX as usize / 6
            || n > i32::MAX as usize / 5
            || !(0..=2).contains(&mode)
        {
            return Err(Error::Shape);
        }
        let nodes = n as u64;
        let faces = capacity as u64;
        let width = d as u64;
        let lists_and_windows = nodes * (16 + 2 * 16);
        let vectors_and_logs = 8 * (12 * nodes + 2 * (nodes + faces));
        let planes = 56 * (3 * faces + 2 * (width / 3) + 2);
        let partials = 32 * (6 * faces + 3 * width);
        let coefficients = 24 * 2 * (width / 3);
        let stride = 512
            + lists_and_windows
            + vectors_and_logs
            + planes
            + partials
            + coefficients
            + 128 * faces
            + 104 * k as u64;
        if stride > isize::MAX as u64 / batch as u64 {
            return Err(Error::Allocation);
        }
        let o = l.options();
        Ok(Self {
            batch: batch as _,
            n: n as _,
            m: m as _,
            k: k as _,
            d: d as _,
            mode,
            squared: l.squared_endpoints().into(),
            capacity: capacity as _,
            iterations: o.max_iterations as _,
            stride,
            mu: o.mu,
            tol: o.tolerance,
            buffers: Buffers::default(),
        })
    }
    fn bytes(&self) -> [usize; 9] {
        let b = self.batch as usize;
        let n = self.n as usize;
        let p = b * self.d as usize * 8;
        let y = b * n * 16;
        [
            (n - 1) * 8,
            (self.m + self.k) as usize * 16,
            p,
            if self.mode == 2 { p } else { y },
            b * (5 * n - 1) * 8,
            b * 4,
            match self.mode {
                1 => p,
                2 => y,
                _ => 0,
            },
            if self.mode == 0 { 0 } else { b * 4 },
            self.stride as usize * b,
        ]
    }
}

pub fn forward_scratch_bytes(layout: &Layout, batch: usize) -> Result<usize> {
    Ok(Args::new(layout, batch, 0)?.bytes()[8])
}
pub fn products_scratch_bytes(layout: &Layout, batch: usize) -> Result<usize> {
    forward_scratch_bytes(layout, batch)
}

pub struct Program(NonNull<c_void>);
impl Program {
    fn open(stream: Handle, ordinal: i32) -> Result<Self> {
        NonNull::new(unsafe { cpc_open_smooth(SOURCE.as_ptr().cast(), stream, ordinal) })
            .map(Self)
            .ok_or(Error::Unavailable)
    }
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn for_stream(stream: Handle, ordinal: i32) -> Result<Self> {
        if stream.is_null() || ordinal < 0 {
            return Err(Error::Shape);
        }
        Self::open(stream, ordinal)
    }
    fn launch(
        &self,
        stream: Handle,
        mut args: Args,
        b: Buffers,
        scratch_bytes: usize,
    ) -> Result<()> {
        let bytes = args.bytes();
        if stream.is_null() || scratch_bytes < bytes[8] {
            return Err(Error::Shape);
        }
        let spans = [
            (b.h, bytes[0], false),
            (b.rows, bytes[1], false),
            (b.p, bytes[2], false),
            (b.out, bytes[3], true),
            (b.state, bytes[4], args.mode == 0),
            (b.status, bytes[5], true),
            (b.seed, bytes[6], false),
            (b.prior, bytes[7], false),
            (b.scratch, bytes[8], true),
        ];
        for (i, &(start, len, writable)) in spans.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let alignment = match i {
                1 | 5 | 7 => 4,
                _ => 8,
            };
            if start == 0 || start % alignment != 0 {
                return Err(Error::Shape);
            }
            let end = start.checked_add(len as u64).ok_or(Error::Shape)?;
            for &(other, size, writes) in &spans[..i] {
                if size == 0 || !(writable || writes) {
                    continue;
                }
                let other_end = other.checked_add(size as u64).ok_or(Error::Shape)?;
                if start < other_end && other < end {
                    return Err(Error::Shape);
                }
            }
        }
        args.buffers = b;
        let rc = unsafe {
            cpc_smooth_launch(
                self.0.as_ptr(),
                stream,
                args.batch as _,
                args.launch_flags(),
                &mut args,
            )
        };
        if rc != 0 {
            return Err(Error::Dispatch);
        }
        Ok(())
    }
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn launch_forward_raw(
        &self,
        stream: Handle,
        l: &Layout,
        batch: usize,
        b: Buffers,
        scratch_bytes: usize,
    ) -> Result<()> {
        self.launch(stream, Args::new(l, batch, 0)?, b, scratch_bytes)
    }
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn launch_products_raw(
        &self,
        stream: Handle,
        l: &Layout,
        batch: usize,
        mode: i32,
        b: Buffers,
        scratch_bytes: usize,
    ) -> Result<()> {
        if !matches!(mode, 1 | 2) {
            return Err(Error::Shape);
        }
        self.launch(stream, Args::new(l, batch, mode)?, b, scratch_bytes)
    }
}
fn owned(mut args: Args, inputs: [*const c_void; 9], outputs: [Handle; 9]) -> Result<()> {
    let program = Program::open(null_mut(), -1)?;
    let bytes = args.bytes();
    let slots = std::ptr::addr_of_mut!(args.buffers).cast();
    let rc = unsafe {
        cpc_smooth_owned(
            program.0.as_ptr(),
            &raw mut args,
            args.batch as _,
            args.launch_flags(),
            slots,
            inputs.as_ptr(),
            outputs.as_ptr(),
            bytes.as_ptr(),
        )
    };
    if rc != 0 {
        return Err(Error::Dispatch);
    }
    Ok(())
}
pub fn solve_batch_cuda(l: &Layout, p: &[f64]) -> Result<Batch> {
    let batch = p.len() / l.input_width();
    let args = Args::new(l, batch, 0)?;
    if size_of_val(p) != args.bytes()[2] {
        return Err(Error::Shape);
    }
    let mut result = Batch {
        y: vec![0.; batch * l.output_width()],
        status: vec![0; batch],
        state: vec![0.; batch * l.state_width()],
    };
    let mut inputs = [null(); 9];
    inputs[0] = l.spans().as_ptr().cast();
    inputs[1] = l.descriptors().as_ptr().cast();
    inputs[2] = p.as_ptr().cast();
    let mut outputs = [null_mut(); 9];
    outputs[3] = result.y.as_mut_ptr().cast();
    outputs[4] = result.state.as_mut_ptr().cast();
    outputs[5] = result.status.as_mut_ptr().cast();
    owned(args, inputs, outputs)?;
    Ok(result)
}
pub fn products_batch_cuda(
    l: &Layout,
    p: &[f64],
    state: &[f64],
    status: &[i32],
    mode: i32,
    seed: &[f64],
) -> Result<Products> {
    let batch = p.len() / l.input_width();
    let args = Args::new(l, batch, mode)?;
    let bytes = args.bytes();
    if mode == 0
        || size_of_val(p) != bytes[2]
        || size_of_val(state) != bytes[4]
        || size_of_val(seed) != bytes[6]
        || status.len() != batch
        || status.iter().any(|v| !(0..=7).contains(v))
    {
        return Err(Error::Shape);
    }
    let mut result = Products {
        out: vec![0.; bytes[3] / 8],
        product_status: vec![0; batch],
    };
    let mut inputs = [null(); 9];
    inputs[0] = l.spans().as_ptr().cast();
    inputs[1] = l.descriptors().as_ptr().cast();
    inputs[2] = p.as_ptr().cast();
    inputs[4] = state.as_ptr().cast();
    inputs[6] = seed.as_ptr().cast();
    inputs[7] = status.as_ptr().cast();
    let mut outputs = [null_mut(); 9];
    outputs[3] = result.out.as_mut_ptr().cast();
    outputs[5] = result.product_status.as_mut_ptr().cast();
    owned(args, inputs, outputs)?;
    Ok(result)
}
