use super::*;
use chronopath::smooth_v2::{self as native, Layout};
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*};
const I32: i32 = 4;
const U8: i32 = 6;
type Settings = [i64; 7];
type Config = (f64, f64, usize);

pub(crate) unsafe extern "C" fn handler(frame: *const Frame) -> Ptr {
    unsafe { handle(frame, false, Target::Smooth) }
}
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub(crate) unsafe extern "C" fn cuda_handler(frame: *const Frame) -> Ptr {
    unsafe { handle(frame, true, Target::Smooth) }
}

struct Call {
    l: Layout,
    mode: i32,
    b: usize,
    shapes: Vec<(i32, Vec<usize>)>,
    args: usize,
}
impl Call {
    fn new(
        settings: Settings,
        (mu, tolerance, max_iterations): Config,
        h: &[f64],
        rows: &[i32],
    ) -> Checked<Self> {
        let [2, mode, b, n, m, k, r] = settings else {
            return Err("invalid smooth version");
        };
        if settings.iter().any(|&v| u32::try_from(v).is_err())
            || mode > 2
            || b == 0
            || n < 2
            || h.len() as i64 != n - 1
            || rows.len() as i64 != 4 * (m + k)
        {
            return Err("invalid smooth settings");
        }
        let rows = rows
            .chunks_exact(4)
            .map(|a| a.try_into().unwrap())
            .collect::<Vec<[i32; 4]>>();
        let l = Layout::new(
            h,
            m as usize,
            &rows,
            Options {
                mu,
                tolerance,
                max_iterations,
            },
        )
        .map_err(|_| "invalid smooth layout")?;
        let (b, n, d, y, s) = (
            b as usize,
            n as usize,
            l.input_width(),
            l.output_width(),
            l.state_width(),
        );
        if d as i64 != 4 + 4 * m + 3 * (k + r) || b > isize::MAX as usize / 8 / d.max(s) {
            return Err("invalid smooth width");
        }
        let mut shapes = vec![
            (F64, vec![n - 1]),
            (I32, vec![rows.len(), 4]),
            (F64, vec![b, d]),
        ];
        if mode != 0 {
            shapes.extend([
                (F64, vec![b, s]),
                (I32, vec![b]),
                (F64, vec![b, if mode == 1 { d } else { y }]),
            ]);
        }
        let args = shapes.len();
        shapes.extend([
            (F64, vec![b, if mode == 2 { d } else { y }]),
            (I32, vec![b]),
        ]);
        if mode == 0 {
            shapes.push((F64, vec![b, s]));
        }
        Ok(Self {
            l,
            mode: mode as i32,
            b,
            shapes,
            args,
        })
    }
    fn validate(&self, a: &[usize]) -> Checked<()> {
        let mut spans = Vec::new();
        for (&ptr, (ty, dims)) in a.iter().zip(&self.shapes) {
            let size = match *ty {
                U8 => 1,
                I32 => 4,
                _ => 8,
            };
            let len = dims.iter().product::<usize>() * size;
            if len == 0 {
                continue;
            }
            let end = ptr.checked_add(len).ok_or("invalid smooth buffer")?;
            if ptr == 0 || ptr % size != 0 || spans.iter().any(|&(lo, hi)| ptr < hi && lo < end) {
                return Err("invalid or overlapping smooth buffers");
            }
            spans.push((ptr, end));
        }
        Ok(())
    }
    fn run(&self, p: &[f64], state: &[f64], status: &[i32], seed: &[f64]) -> Checked<Output> {
        if self.mode == 0 {
            let v = native::solve_batch(&self.l, p).map_err(|_| "invalid smooth input")?;
            Ok((v.y, v.status, v.state))
        } else {
            let v = native::products_batch(&self.l, p, state, status, self.mode, seed)
                .map_err(|_| "invalid smooth product")?;
            Ok((v.out, v.product_status, vec![]))
        }
    }
}
type Output = (Vec<f64>, Vec<i32>, Vec<f64>);
fn read<T: pyo3::buffer::Element>(
    py: Python<'_>,
    t: &Bound<'_, PyAny>,
    shape: &[usize],
) -> PyResult<Vec<T>> {
    let buf = PyBuffer::<T>::get(t).map_err(|_| PyValueError::new_err("invalid smooth dtype"))?;
    if buf.shape() != shape || !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "expected contiguous smooth buffer with matching shape",
        ));
    }
    buf.to_vec(py)
}
#[pyfunction]
pub fn chronopath_smooth_v2(
    py: Python<'_>,
    settings: Settings,
    options: Config,
    inputs: Vec<Bound<'_, PyAny>>,
) -> PyResult<Output> {
    let [_, mode, _, n, m, k, _] = settings;
    if inputs.len() != if mode == 0 { 3 } else { 6 }
        || n < 2
        || settings.iter().any(|&v| u32::try_from(v).is_err())
    {
        return Err(PyValueError::new_err("invalid smooth arguments"));
    }
    let h = read(py, &inputs[0], &[n as usize - 1])?;
    let rows = read(py, &inputs[1], &[(m + k) as usize, 4])?;
    let c = Call::new(settings, options, &h, &rows).map_err(PyValueError::new_err)?;
    let addresses = inputs
        .iter()
        .zip(&c.shapes)
        .map(|(t, (dtype, _))| {
            if *dtype == I32 {
                Ok(PyBuffer::<i32>::get(t)?.buf_ptr() as usize)
            } else {
                Ok(PyBuffer::<f64>::get(t)?.buf_ptr() as usize)
            }
        })
        .collect::<PyResult<Vec<_>>>()
        .map_err(|_| PyValueError::new_err("invalid smooth dtype"))?;
    c.validate(&addresses).map_err(PyValueError::new_err)?;
    let p = read(py, &inputs[2], &c.shapes[2].1)?;
    let (state, status, seed) = if mode == 0 {
        (vec![], vec![], vec![])
    } else {
        (
            read(py, &inputs[3], &c.shapes[3].1)?,
            read(py, &inputs[4], &c.shapes[4].1)?,
            read(py, &inputs[5], &c.shapes[5].1)?,
        )
    };
    py.detach(|| c.run(&p, &state, &status, &seed))
        .map_err(PyValueError::new_err)
}

pub(super) fn execute(f: &FramePrefix, cuda: bool) -> Result<Ptr, String> {
    let h = f.attribute::<f64>(0, b"grid", F64, 4)?;
    let &[mu, tol, it] = f.attribute::<f64>(1, b"options", F64, 4)? else {
        return Err("invalid options".into());
    };
    if it.fract() != 0. {
        return Err("invalid iterations".into());
    }
    let rows = f.attribute::<i32>(2, b"rows", I32, 4)?;
    let settings = match f.attribute::<i64>(3, b"settings", 5, 4) {
        Ok(values) => values.try_into().map_err(|_| "invalid settings")?,
        Err(_) => <[u32; 7]>::try_from(f.attribute::<u32>(3, b"settings", 8, 4)?)
            .map_err(|_| "invalid settings")?
            .map(i64::from),
    };
    let c = Call::new(settings, (mu, tol, it as usize), h, rows)?;
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    let c = if cuda { c.device()? } else { c };
    if f.args.len != c.args as i64 || f.rets.len != (c.shapes.len() - c.args) as i64 {
        return Err("invalid smooth arity".into());
    }
    let mut a = vec![];
    for (i, (ty, shape)) in c.shapes.iter().enumerate() {
        let (buf, dims) = if i < c.args {
            f.buffer(&f.args, i, *ty)?
        } else {
            f.buffer(&f.rets, i - c.args, *ty)?
        };
        if !dims.iter().copied().eq(shape.iter().map(|&x| x as i64)) {
            return Err("invalid smooth buffer shape".into());
        }
        a.push(buf.data as usize);
    }
    c.validate(&a)?;
    if cuda {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        return device(f, &c, &a);
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        return Err("CUDA unavailable".into());
    }
    if f.slice(a[0] as *const f64, h.len())? != h
        || f.slice(a[1] as *const i32, rows.len())? != rows
    {
        return Err("inconsistent smooth layout".into());
    }
    let floats = |i: usize| f.slice(a[i] as *const f64, c.b * c.shapes[i].1[1]);
    let p = floats(2)?;
    let (out, status, state) = if c.mode == 0 {
        c.run(p, &[], &[], &[])?
    } else {
        c.run(p, floats(3)?, f.slice(a[4] as *const i32, c.b)?, floats(5)?)?
    };
    unsafe {
        std::ptr::copy_nonoverlapping(out.as_ptr(), a[c.args] as *mut _, out.len());
        std::ptr::copy_nonoverlapping(status.as_ptr(), a[c.args + 1] as *mut _, status.len());
        if c.mode == 0 {
            std::ptr::copy_nonoverlapping(state.as_ptr(), a[5] as *mut _, state.len());
        }
    }
    Ok(null_mut())
}
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub use gpu::*;
#[cfg(all(feature = "cuda", target_os = "linux"))]
mod gpu {
    use super::*;
    use chronopath::cuda::smooth_v2 as cu;
    impl Call {
        pub(super) fn device(mut self) -> Checked<Self> {
            let size = if self.mode == 0 {
                cu::forward_scratch_bytes
            } else {
                cu::products_scratch_bytes
            };
            let bytes = size(&self.l, self.b).map_err(|_| "invalid smooth scratch size")?;
            self.shapes.push((U8, vec![bytes]));
            Ok(self)
        }
        fn bytes(&self) -> usize {
            self.shapes.last().unwrap().1[0]
        }
    }
    fn launch(c: &Call, a: &[usize], stream: Ptr, ordinal: i32) -> Result<(), String> {
        let ptr = |i: usize| a[i] as u64;
        let product = c.mode != 0;
        let b = cu::Buffers {
            h: ptr(0),
            rows: ptr(1),
            p: ptr(2),
            state: ptr(if product { 3 } else { 5 }),
            prior: if product { ptr(4) } else { 0 },
            seed: if product { ptr(5) } else { 0 },
            out: ptr(c.args),
            status: ptr(c.args + 1),
            scratch: ptr(a.len() - 1),
        };
        unsafe {
            let program = cu::Program::for_stream(stream, ordinal).map_err(|e| format!("{e:?}"))?;
            if product {
                program.launch_products_raw(stream, &c.l, c.b, c.mode, b, c.bytes())
            } else {
                program.launch_forward_raw(stream, &c.l, c.b, b, c.bytes())
            }
        }
        .map_err(|e| format!("{e:?}"))
    }
    type Metadata = (Settings, Config, Vec<f64>, Vec<i32>);
    fn call((s, o, h, r): Metadata, product: bool) -> PyResult<Call> {
        if (s[1] != 0) != product {
            return Err(PyValueError::new_err("wrong smooth mode"));
        }
        Call::new(s, o, &h, &r)
            .and_then(Call::device)
            .map_err(PyValueError::new_err)
    }
    #[pyfunction]
    pub fn smooth_v2_forward_scratch_bytes(meta: Metadata) -> PyResult<usize> {
        Ok(call(meta, false)?.bytes())
    }
    #[pyfunction]
    pub fn smooth_v2_products_scratch_bytes(meta: Metadata) -> PyResult<usize> {
        Ok(call(meta, true)?.bytes())
    }
    #[pyfunction]
    pub fn smooth_v2_cuda_forward_raw(
        py: Python<'_>,
        meta: Metadata,
        tensors: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        raw(py, call(meta, false)?, tensors)
    }
    #[pyfunction]
    pub fn smooth_v2_cuda_products_raw(
        py: Python<'_>,
        meta: Metadata,
        tensors: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        raw(py, call(meta, true)?, tensors)
    }
    fn raw(py: Python<'_>, layout: Call, tensors: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        let shapes = &layout.shapes;
        if tensors.len() != shapes.len() {
            return Err(PyValueError::new_err("invalid smooth arity"));
        }
        let torch = py.import("torch")?;
        let ty = torch.getattr("Tensor")?;
        let cuda = torch.getattr("cuda")?;
        let ordinal = cuda.call_method0("current_device")?.extract::<i32>()?;
        let mut ptrs = Vec::new();
        for (t, (kind, dims)) in tensors.iter().zip(shapes) {
            let dtype = match *kind {
                U8 => "uint8",
                F64 => "float64",
                _ => "int32",
            };
            if !t.get_type().is(&ty)
                || !t.getattr("dtype")?.is(&torch.getattr(dtype)?)
                || !t.getattr("layout")?.is(&torch.getattr("strided")?)
                || !t.getattr("is_cuda")?.is_truthy()?
                || t.getattr("device")?.getattr("index")?.extract::<i32>()? != ordinal
                || !ty.call_method1("is_contiguous", (t,))?.is_truthy()?
                || ty.call_method1("is_neg", (t,))?.is_truthy()?
                || ty.call_method1("is_conj", (t,))?.is_truthy()?
                || t.getattr("shape")?.extract::<Vec<usize>>()? != *dims
            {
                return Err(PyValueError::new_err(
                    "expected contiguous CUDA tensor with matching device, dtype and size",
                ));
            }
            ptrs.push(ty.call_method1("data_ptr", (t,))?.extract()?);
        }
        layout.validate(&ptrs).map_err(PyValueError::new_err)?;
        let stream = cuda
            .call_method0("current_stream")?
            .getattr("cuda_stream")?
            .extract::<usize>()?;
        launch(&layout, &ptrs, stream.max(1) as _, ordinal).map_err(PyValueError::new_err)
    }
    pub(super) fn device(f: &FramePrefix, l: &Call, a: &[usize]) -> Result<Ptr, String> {
        if f.context.is_null() || !unsafe { sized(f.api, size_of::<Api>()) } {
            return Err("missing CUDA execution context".into());
        }
        let api = unsafe { &*f.api };
        let stream_get = api.stream_get.ok_or("missing Stream_Get")?;
        let ordinal_get = api.ordinal_get.ok_or("missing DeviceOrdinal_Get")?;
        let mut stream = StreamArgs {
            size: size_of::<StreamArgs>(),
            extension: null_mut(),
            context: f.context,
            stream: null_mut(),
        };
        let mut device = OrdinalArgs {
            size: offset_of!(OrdinalArgs, ordinal) + 4,
            extension: null_mut(),
            context: f.context,
            ordinal: -1,
        };
        let error = unsafe { stream_get(&mut stream) };
        if !error.is_null() {
            return Ok(error);
        }
        let error = unsafe { ordinal_get(&mut device) };
        if !error.is_null() {
            return Ok(error);
        }
        let stream = stream.stream;
        launch(l, a, stream, device.ordinal)?;
        Ok(null_mut())
    }
}
