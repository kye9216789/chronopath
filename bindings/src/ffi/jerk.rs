use super::*;
use crate::jerk::{diagnostics, options, prepare, prepare_auto};
use chronopath::jerk::{AUTO_DIAGNOSTICS, Batch, Spec};

pub(crate) unsafe extern "C" fn handler(frame: *const Frame) -> Ptr {
    unsafe { handle(frame, false, true) }
}
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub(crate) unsafe extern "C" fn cuda_handler(frame: *const Frame) -> Ptr {
    unsafe { handle(frame, true, true) }
}

const I32: i32 = 4;
struct Layout {
    mode: usize,
    b: usize,
    n: usize,
    d: usize,
    options: chronopath::jerk::Options,
    ty: i32,
}
impl Layout {
    fn shapes(&self, cuda: bool) -> (Vec<(i32, usize, usize)>, usize) {
        let Self {
            mode, b, n, d, ty, ..
        } = *self;
        let p = 3 * d * (n + 1) + 2;
        let y = 2 * n + 1 + (n - 2) * d;
        let state = if cuda { p + 7 * n + 1 } else { p };
        let mut slots = vec![(ty, b, if mode == 2 { y } else { p })];
        if matches!(mode, 0 | 4) {
            if cuda {
                slots.extend([(F64, 1, n), (I32, 1, n)])
            }
        } else {
            slots.extend([(F64, b, state), (I32, b, 1)])
        }
        let args = slots.len();
        slots.push((ty, b, if mode == 2 { p } else { y }));
        if matches!(mode, 0 | 4) {
            slots.push((F64, b, state))
        }
        slots.extend([
            (I32, b, 1),
            (
                F64,
                b,
                match mode {
                    0 => 16,
                    4 => AUTO_DIAGNOSTICS,
                    _ => 1,
                },
            ),
        ]);
        if cuda {
            slots.push((F64, b, 14 * n + 2 * p))
        }
        (slots, args)
    }
}

fn validate(ptrs: &[usize], shapes: &[(i32, usize, usize)]) -> Checked<()> {
    let mut spans = Vec::new();
    for (&ptr, &(ty, b, w)) in ptrs.iter().zip(shapes) {
        let align = if ty == F64 { 8 } else { 4 };
        let end = b
            .checked_mul(w)
            .and_then(|x| x.checked_mul(align))
            .filter(|&x| x <= isize::MAX as usize)
            .and_then(|x| ptr.checked_add(x))
            .ok_or("oversized jerk buffer")?;
        if ptr == 0 || ptr % align != 0 || spans.iter().any(|&(lo, hi)| ptr < hi && lo < end) {
            return Err("invalid or overlapping jerk buffers");
        }
        spans.push((ptr, end));
    }
    Ok(())
}

type Cached = (Vec<u64>, Arc<Batch>);
static BATCHES: Mutex<VecDeque<Cached>> = Mutex::new(VecDeque::new());

pub(super) fn execute(f: &FramePrefix, cuda: bool) -> Result<Ptr, String> {
    let attr = f.attribute::<f64>(0, b"config", F64, 1)?;
    let &[mode, n, d, model, mu, fraction, beta, ref extra @ ..] = attr else {
        return Err("invalid jerk config".into());
    };
    if [mode, n, d, model]
        .iter()
        .any(|&x| x < 0. || x.fract() != 0.)
        || (cuda && !extra.is_empty())
    {
        return Err("invalid jerk settings".into());
    }
    let (mode, n, d) = (mode as usize, n as usize, d as usize);
    let (seed, dims) = f
        .buffer(&f.args, 0, F64)
        .or_else(|_| f.buffer(&f.args, 0, F32))?;
    let &[b, _] = dims else {
        return Err("expected jerk matrix".into());
    };
    if !(1..=65536).contains(&b)
        || !(3..=1 << 24).contains(&n)
        || !(1..=1 << 24).contains(&d)
        || !matches!(mode, 0..=2 | 4)
        || ((!cuda || mode == 4) && seed.dtype != F64)
    {
        return Err("invalid jerk dimensions".into());
    }
    let b = b as usize;
    let layout = Layout {
        mode,
        b,
        n,
        d,
        options: options(model as usize, mu, fraction, beta)?,
        ty: seed.dtype,
    };
    let (shapes, args) = layout.shapes(cuda);
    if f.args.len != args as i64 || f.rets.len != (shapes.len() - args) as i64 {
        return Err("invalid jerk arity".into());
    }
    let mut a = Vec::new();
    for (i, &(ty, rows, cols)) in shapes.iter().enumerate() {
        let (buf, dims) = if i < args {
            f.buffer(&f.args, i, ty)?
        } else {
            f.buffer(&f.rets, i - args, ty)?
        };
        if dims != [rows as i64, cols as i64] {
            return Err("invalid jerk buffer shape".into());
        }
        a.push(buf.data as usize);
    }
    validate(&a, &shapes)?;
    if cuda {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        return device(f, &layout, &a);
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        return Err("CUDA unavailable".into());
    }
    if extra.len() < n || extra[n..].iter().any(|x| x.fract() != 0.) {
        return Err("missing jerk grid".into());
    }
    let stops = extra[n..].iter().map(|&v| v as usize).collect::<Vec<_>>();
    let spec = Spec::new(&extra[..n], d, &stops, layout.options).map_err(|e| format!("{e:?}"))?;
    let params = f.slice(
        a[usize::from(matches!(mode, 1 | 2))] as *const f64,
        b * spec.param_len(),
    )?;
    if mode == 4 {
        let lanes = prepare_auto(&spec, params, true, [0.; 2])?;
        unsafe {
            std::ptr::write_bytes(a[2] as *mut f64, 0, params.len());
            for (i, lane) in lanes.iter().enumerate() {
                let y = (a[1] as *mut f64).add(i * spec.output_len());
                if lane.feasible() {
                    std::ptr::copy_nonoverlapping(lane.output.as_ptr(), y, spec.output_len())
                } else {
                    std::ptr::write_bytes(y, 0, spec.output_len())
                }
                (a[3] as *mut i32).add(i).write(lane.status as i32);
                std::ptr::copy_nonoverlapping(
                    lane.diagnostics.as_ptr(),
                    (a[4] as *mut f64).add(i * AUTO_DIAGNOSTICS),
                    AUTO_DIAGNOSTICS,
                );
            }
        }
        return Ok(null_mut());
    }
    let key = attr[1..]
        .iter()
        .chain(params)
        .map(|x| x.to_bits())
        .collect::<Vec<_>>();
    let hit = if mode != 0 {
        BATCHES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(k, _)| k == &key)
            .map(|(_, v)| v.clone())
    } else {
        None
    };
    let batch = if let Some(v) = hit {
        v
    } else {
        let v = Arc::new(prepare(&spec, params, true, [0.; 2])?);
        let mut cache = BATCHES.lock().unwrap_or_else(|e| e.into_inner());
        cache.push_front((key, v.clone()));
        cache.truncate(8);
        v
    };
    let write = |i: usize, values: &[f64]| {
        assert_eq!(values.len(), shapes[i].1 * shapes[i].2);
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), a[i] as *mut f64, values.len()) }
    };
    if mode == 0 {
        write(2, params);
        let mut y = vec![0.; b * spec.output_len()];
        for (i, lane) in batch.lanes().iter().enumerate() {
            let r = lane.result();
            if r.feasible() {
                y[i * spec.output_len()..(i + 1) * spec.output_len()].copy_from_slice(&r.output)
            }
            unsafe {
                (a[3] as *mut i32).add(i).write(r.status as i32);
                std::ptr::copy_nonoverlapping(
                    diagnostics(lane).as_ptr(),
                    (a[4] as *mut f64).add(16 * i),
                    16,
                )
            }
        }
        write(1, &y)
    } else {
        let seed = f.slice(a[0] as *const f64, b * shapes[0].2)?;
        let result = if mode == 1 {
            batch.jvp(seed)
        } else {
            batch.vjp(seed)
        }
        .map_err(|e| format!("{e:?}"))?;
        write(3, &result);
        unsafe {
            std::ptr::write_bytes(a[4] as *mut i32, 0, b);
            std::ptr::write_bytes(a[5] as *mut f64, 0, b)
        }
    }
    Ok(null_mut())
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
use pyo3::{exceptions::PyValueError, prelude::*};

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn launch(l: &Layout, a: &[usize], stream: Ptr, ordinal: i32) -> Result<(), String> {
    use chronopath::cuda::{JerkCuda, JerkForward, JerkLayout, JerkMode, JerkProduct};
    let err = |e| format!("CUDA jerk: {e:?}");
    let layout = JerkLayout::new(l.b, l.n, l.d, l.options).map_err(err)?;
    let engine = unsafe { JerkCuda::for_stream(l.ty == F32, stream, ordinal) }.map_err(err)?;
    unsafe {
        if matches!(l.mode, 0 | 4) {
            let buffers = JerkForward {
                grid: a[1] as _,
                fixed: a[2] as _,
                params: a[0] as _,
                output: a[3] as _,
                state: a[4] as _,
                status: a[5] as _,
                diagnostics: a[6] as _,
                scratch: a[7] as _,
            };
            if l.mode == 4 {
                engine.forward_auto(layout, buffers)
            } else {
                engine.forward(layout, buffers)
            }
        } else {
            engine.products(
                layout,
                JerkProduct {
                    state: a[1] as _,
                    status: a[2] as _,
                    seed: a[0] as _,
                    output: a[3] as _,
                    errors: a[4] as _,
                    residual: a[5] as _,
                    scratch: a[6] as _,
                },
                if l.mode == 1 {
                    JerkMode::Jvp
                } else {
                    JerkMode::Vjp
                },
            )
        }
    }
    .map_err(err)?;
    crate::jerk::CUDA.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn device(f: &FramePrefix, l: &Layout, a: &[usize]) -> Result<Ptr, String> {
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

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[pyfunction]
pub fn jerk_cuda_launch(
    py: Python<'_>,
    dims: (usize, usize, usize),
    settings: (usize, usize, f64, f64, f64),
    fp32: bool,
    tensors: Vec<Bound<'_, PyAny>>,
) -> PyResult<()> {
    let (mode, b, n) = dims;
    let (d, model, mu, fraction, beta) = settings;
    let options = options(model, mu, fraction, beta).map_err(PyValueError::new_err)?;
    chronopath::cuda::JerkLayout::new(b, n, d, options)
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    let layout = Layout {
        mode,
        b,
        n,
        d,
        options,
        ty: if fp32 { F32 } else { F64 },
    };
    let (shapes, _) = layout.shapes(true);
    if !matches!(mode, 0..=2 | 4) || (mode == 4 && fp32) || tensors.len() != shapes.len() {
        return Err(PyValueError::new_err("invalid jerk launch"));
    }
    let torch = py.import("torch")?;
    let ty = torch.getattr("Tensor")?;
    let cuda = torch.getattr("cuda")?;
    let ordinal = cuda.call_method0("current_device")?.extract::<i32>()?;
    let mut ptrs = Vec::new();
    for (t, &(kind, rows, cols)) in tensors.iter().zip(&shapes) {
        let dtype = match kind {
            F32 => "float32",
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
            || ty.call_method1("numel", (t,))?.extract::<usize>()? != rows * cols
        {
            return Err(PyValueError::new_err(
                "expected contiguous CUDA tensor with matching device, dtype and size",
            ));
        }
        ptrs.push(ty.call_method1("data_ptr", (t,))?.extract()?);
    }
    validate(&ptrs, &shapes).map_err(PyValueError::new_err)?;
    let stream = cuda
        .call_method0("current_stream")?
        .getattr("cuda_stream")?
        .extract::<usize>()?;
    launch(&layout, &ptrs, stream as _, ordinal).map_err(PyValueError::new_err)
}
