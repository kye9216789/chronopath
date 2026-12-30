pub(crate) mod jerk;
pub(crate) mod smooth;
use super::{Lane, Layout, Options, Prepared};
use std::{
    collections::VecDeque,
    ffi::{CString, c_char, c_void},
    mem::{offset_of, size_of},
    ptr::null_mut,
    sync::{Arc, Mutex, OnceLock},
};

type Ptr = *mut c_void;
type CreateError = unsafe extern "C" fn(*mut ErrorArgs) -> Ptr;
type Checked<T> = Result<T, &'static str>;

macro_rules! abi {
    ($name:ident, $size:literal, {$($field:ident: $ty:ty => $offset:literal),+ $(,)?}) => {
        #[repr(C)]
        pub(super) struct $name { $($field: $ty),+ }
        const _: () = {
            assert!(size_of::<$name>() == $size);
            $(assert!(offset_of!($name, $field) == $offset);)+
        };
    };
}

abi!(Version, 24, {size: usize => 0, extension: Ptr => 8, major: i32 => 16, minor: i32 => 20});
abi!(Metadata, 48, {size: usize => 0, version: Version => 8, traits: u32 => 32, state: i64 => 40});
abi!(Extension, 32, {size: usize => 0, kind: i32 => 8, next: Ptr => 16, metadata: *mut Metadata => 24});
abi!(StreamArgs, 32, {size: usize => 0, extension: Ptr => 8, context: Ptr => 16, stream: Ptr => 24});
abi!(OrdinalArgs, 32, {size: usize => 0, extension: Ptr => 8, context: Ptr => 16, ordinal: i32 => 24});
abi!(Api, 192, {
    size: usize => 0, extension: Ptr => 8, version: Version => 16, internal: Ptr => 40,
    create: Option<CreateError> => 48, rest: [Ptr; 3] => 56,
    stream_get: Option<unsafe extern "C" fn(*mut StreamArgs)->Ptr> => 80,
    middle: [Ptr; 12] => 88, ordinal_get: Option<unsafe extern "C" fn(*mut OrdinalArgs)->Ptr> => 184
});
abi!(ErrorArgs, 32, {size: usize => 0, extension: Ptr => 8, message: *const c_char => 16, code: i32 => 24});
abi!(Array, 24, {dtype: i32 => 0, len: usize => 8, data: Ptr => 16});
abi!(Name, 16, {data: *const u8 => 0, len: usize => 8});
abi!(Attrs, 48, {
    size: usize => 0, extension: Ptr => 8, len: i64 => 16, types: *const i32 => 24,
    names: *const *const Name => 32, values: *const *const Array => 40
});
abi!(Buffer, 48, {
    size: usize => 0, extension: Ptr => 8, dtype: i32 => 16, data: Ptr => 24,
    rank: i64 => 32, dims: *const i64 => 40
});
abi!(Buffers, 40, {
    size: usize => 0, extension: Ptr => 8, len: i64 => 16, types: *const i32 => 24,
    values: *const *const Buffer => 32
});
abi!(FramePrefix, 168, {
    size: usize => 0, extension: *const Extension => 8, api: *const Api => 16, context: Ptr => 24,
    stage: i32 => 32, args: Buffers => 40, rets: Buffers => 80, attrs: Attrs => 120
});

abi!(Frame, 176, {prefix: FramePrefix => 0, future: Ptr => 168});

const F32: i32 = 11;
const F64: i32 = 12;
const ARRAY: i32 = 1;
const BUFFER: i32 = 1;
const EXECUTE: i32 = 3;
const METADATA: i32 = 1;

fn valid<T>(p: *const T, len: usize) -> bool {
    !p.is_null()
        && p.is_aligned()
        && len <= isize::MAX as usize / size_of::<T>()
        && (p as usize).checked_add(len * size_of::<T>()).is_some()
}

unsafe fn sized<T>(p: *const T, minimum: usize) -> bool {
    valid(p, 1) && unsafe { p.cast::<usize>().read() >= minimum }
}

impl FramePrefix {
    fn slice<T>(&self, p: *const T, len: usize) -> Checked<&[T]> {
        if len == 0 {
            return Ok(&[]);
        }
        if !valid(p, len) {
            return Err("invalid XLA FFI pointer or length");
        }
        Ok(unsafe { std::slice::from_raw_parts(p, len) })
    }

    fn attribute<T>(&self, index: usize, name: &[u8], dtype: i32, count: usize) -> Checked<&[T]> {
        let a = &self.attrs;
        if a.size < size_of::<Attrs>()
            || a.len != count as i64
            || index >= count
            || self.slice(a.types, count)?[index] != ARRAY
        {
            return Err("invalid XLA array attributes");
        }
        let key = &self.slice(self.slice(a.names, count)?[index], 1)?[0];
        if key.len != name.len() || self.slice(key.data, key.len)? != name {
            return Err("unexpected XLA attribute name");
        }
        let value = &self.slice(self.slice(a.values, count)?[index], 1)?[0];
        if value.dtype != dtype {
            return Err("unexpected XLA attribute dtype");
        }
        self.slice(value.data.cast(), value.len)
    }

    fn buffer(&self, list: &Buffers, index: usize, dtype: i32) -> Checked<(&Buffer, &[i64])> {
        if list.size < size_of::<Buffers>()
            || !(1..=6).contains(&list.len)
            || index >= list.len as usize
            || self.slice(list.types, list.len as usize)?[index] != BUFFER
        {
            return Err("invalid XLA buffer list");
        }
        let p = self.slice(list.values, list.len as usize)?[index];
        if !unsafe { sized(p, size_of::<Buffer>()) } {
            return Err("invalid XLA buffer");
        }
        let b = unsafe { &*p };
        if b.dtype != dtype || b.rank < 1 {
            return Err("unexpected buffer dtype or rank");
        }
        Ok((b, self.slice(b.dims, b.rank as usize)?))
    }
}

#[derive(PartialEq)]
struct Key {
    nodes: Vec<u64>,
    kinds: Vec<u8>,
    rows: Vec<i64>,
    mu: u64,
    tolerance: u64,
    iterations: usize,
    metal: bool,
    dtype: i32,
    shape: Vec<i64>,
    params: Vec<u8>,
}

type Entry = Arc<OnceLock<Result<(Vec<Lane>, Prepared), String>>>;
const CAPACITY: usize = 16;
static CACHE: Mutex<VecDeque<(Key, Entry)>> = Mutex::new(VecDeque::new());

pub(super) fn clear_cache() {
    let entries = std::mem::take(&mut *CACHE.lock().unwrap_or_else(|e| e.into_inner()));
    drop(entries);
}

fn cached(key: Key) -> Entry {
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let entry = cache
        .iter()
        .position(|(k, _)| *k == key)
        .and_then(|i| cache.remove(i))
        .map(|(_, v)| v)
        .unwrap_or_default();
    cache.push_front((key, entry.clone()));
    let evicted = if cache.len() > CAPACITY {
        cache.pop_back()
    } else {
        None
    };
    drop(cache);
    drop(evicted);
    entry
}

fn unpack(bytes: &[u8], count: usize, metal: bool) -> Vec<Vec<f64>> {
    if bytes.is_empty() {
        return vec![Vec::new(); count];
    }
    bytes
        .chunks_exact(bytes.len() / count)
        .map(|lane| {
            if metal {
                lane.chunks_exact(4)
                    .map(|v| f32::from_ne_bytes(v.try_into().unwrap()) as f64)
                    .collect()
            } else {
                lane.chunks_exact(8)
                    .map(|v| f64::from_ne_bytes(v.try_into().unwrap()))
                    .collect()
            }
        })
        .collect()
}

fn write_result(out: &Buffer, lanes: &[Lane], width: usize, product: bool) {
    let expected = if product { "Ok" } else { "Converged" };
    let max = if out.dtype == F32 {
        f32::MAX as f64
    } else {
        f64::MAX
    };
    for (i, (status, values, _, _)) in lanes.iter().enumerate() {
        let ok =
            status == expected && values.len() == width && values.iter().all(|v| v.abs() <= max);
        let values = if ok { values.as_slice() } else { &[] };
        for (j, value) in values
            .iter()
            .copied()
            .chain(std::iter::repeat(f64::NAN))
            .take(width)
            .enumerate()
        {
            let index = i * width + j;
            unsafe {
                if out.dtype == F32 {
                    out.data.cast::<f32>().add(index).write(value as f32);
                } else {
                    out.data.cast::<f64>().add(index).write(value);
                }
            }
        }
    }
}

impl FramePrefix {
    fn execute(&self) -> Result<(), String> {
        let kinds = self.attribute::<u8>(0, b"kinds", 6, 5)?;
        let nodes = self.attribute::<f64>(1, b"nodes", F64, 5)?;
        let [mu, tolerance] = *self.attribute::<f64>(2, b"options", F64, 5)? else {
            return Err("expected mu and tolerance".into());
        };
        let rows = self.attribute::<i64>(3, b"rows", 5, 5)?;
        let [mode, backend, iterations] = *self.attribute::<u64>(4, b"settings", 9, 5)? else {
            return Err("invalid settings".into());
        };
        if mode > 3
            || backend > 3
            || rows.len() % 2 != 0
            || !mu.is_finite()
            || mu <= 0.
            || !(0.0 < tolerance && tolerance < 1.0)
            || (backend == 1 && (tolerance != 1e-9 || iterations != 100))
            || nodes.iter().any(|x| !x.is_finite())
            || nodes.windows(2).any(|w| w[0] >= w[1])
        {
            return Err("invalid problem settings".into());
        }
        let stages = rows
            .chunks_exact(2)
            .map(|r| match r {
                [stage, right @ (0 | 1)] if *stage >= 0 => Ok((*stage as usize, *right == 1)),
                _ => Err("invalid row"),
            })
            .collect::<Checked<Vec<_>>>()?;
        let mut layout = Layout::new(nodes.to_vec(), kinds.to_vec(), stages)?;
        layout.quadratic = backend >= 2;
        let product = matches!(mode, 1 | 2);
        if self.args.len != 1 + i64::from(product) || self.rets.len != 1 {
            return Err("invalid arity".into());
        }
        let metal = backend == 1;
        let single = metal || backend == 3;
        let dtype = if single { F32 } else { F64 };
        let (params, shape) = self.buffer(&self.args, 0, dtype)?;
        let (out, output_shape) = self.buffer(&self.rets, 0, dtype)?;
        let batch = &shape[..shape.len() - 1];
        let count = batch
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
            .filter(|&n| n > 0)
            .ok_or("invalid batch")?;
        let inputs = layout.inputs();
        let outputs = 2 * nodes.len();
        let width = if mode == 2 { inputs } else { outputs };
        let bytes = |dims: &[i64], w: usize| {
            if dims.split_last() != Some((&(w as i64), batch)) {
                return Err("invalid buffer shape");
            }
            count
                .checked_mul(w)
                .and_then(|n| n.checked_mul(if single { 4 } else { 8 }))
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or("buffer size overflow")
        };
        let out_bytes = bytes(output_shape, width)?;
        if out_bytes != 0
            && !(if single {
                valid(out.data.cast::<f32>(), out_bytes / 4)
            } else {
                valid(out.data.cast::<f64>(), out_bytes / 8)
            })
        {
            return Err("invalid output buffer".into());
        }
        let params = self.slice::<u8>(params.data.cast(), bytes(shape, inputs)?)?;
        let seed = if product {
            let (seed, dims) = self.buffer(&self.args, 1, dtype)?;
            Some(self.slice::<u8>(
                seed.data.cast(),
                bytes(dims, if mode == 1 { inputs } else { outputs })?,
            )?)
        } else {
            None
        };
        let iterations = iterations as usize;
        let entry = if mode == 0 {
            Entry::default()
        } else {
            cached(Key {
                nodes: nodes.iter().map(|x| x.to_bits()).collect(),
                kinds: kinds.to_vec(),
                rows: rows.to_vec(),
                mu: mu.to_bits(),
                tolerance: tolerance.to_bits(),
                iterations,
                metal,
                dtype,
                shape: shape.to_vec(),
                params: params.to_vec(),
            })
        };
        let options = Options {
            mu,
            tolerance,
            max_iterations: iterations,
        };
        let (forward, state) = entry
            .get_or_init(|| {
                Prepared::compute(
                    layout,
                    &unpack(params, count, single),
                    options,
                    u8::from(metal),
                    None,
                    false,
                )
            })
            .as_ref()
            .map_err(Clone::clone)?;
        let mut products;
        let lanes = if let Some(seed) = seed {
            let directions = unpack(seed, count, single);
            products = state.products(mode as u8, &directions)?;
            if mode == 2 {
                for ((lane, primal), seed) in products.iter_mut().zip(forward).zip(&directions) {
                    if primal.0 != "Converged" && seed.iter().all(|v| *v == 0.) {
                        *lane = (
                            "Ok".into(),
                            vec![0.; inputs],
                            Default::default(),
                            "Unrequested".into(),
                        );
                    }
                }
            }
            &products
        } else {
            forward
        };
        if lanes.len() != count {
            return Err("invalid result count".into());
        }
        write_result(out, lanes, width, product);
        Ok(())
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
impl FramePrefix {
    fn execute_cuda(&self) -> Result<Ptr, String> {
        use super::{Engine, gpu};
        let [mode, n, m, fixed, k] = *self.attribute::<u32>(0, b"settings", 8, 1)? else {
            return Err("invalid CUDA settings".into());
        };
        let quadratic = k & super::QUADRATIC_LAYOUT != 0;
        let k = k & !super::QUADRATIC_LAYOUT;
        let (seed, dims) = self
            .buffer(&self.args, 0, F32)
            .or_else(|_| self.buffer(&self.args, 0, F64))?;
        let dtype = seed.dtype;
        let double = dtype == F64;
        let packed = double && mode == 1;
        if mode > 2
            || !(2..=1024).contains(&n)
            || m > 8192
            || fixed > n
            || fixed + 4 * m == 0
            || k > m
            || k * (n - 1) < m
            || self.args.len != if mode == 0 { 2 } else { 4 }
            || self.rets.len
                != if mode == 0 {
                    4
                } else if packed {
                    2
                } else {
                    3
                }
        {
            return Err("invalid CUDA dimensions or arity".into());
        }

        let &[batch, _] = dims else {
            return Err("expected a CUDA matrix".into());
        };
        if !(1..=65536).contains(&batch) {
            return Err("invalid CUDA batch".into());
        }
        let [stride, width, layout_size] =
            super::cuda_sizes(double, mode, batch as u32, n, m, k, quadratic)?;
        let ptr = |list: &Buffers, i, dtype, shape: &[i64]| -> Checked<usize> {
            let (b, dims) = self.buffer(list, i, dtype)?;
            if dims != shape
                || b.data.is_null()
                || (dtype == F32 && !b.data.cast::<f32>().is_aligned())
                || (dtype == F64 && !b.data.cast::<f64>().is_aligned())
            {
                return Err("invalid CUDA buffer shape or pointer");
            }
            Ok(b.data as usize)
        };
        let inputs = i64::from(fixed + 4 * m + if quadratic { 1 + 5 * (n - 1) } else { 0 });
        let outputs = i64::from(2 * n);
        let (input, output) = if mode == 2 {
            (outputs, inputs)
        } else {
            (inputs, outputs)
        };
        let src = ptr(
            &self.args,
            0,
            dtype,
            &[batch, if packed { i64::from(width) } else { input }],
        )?;
        let layout = ptr(&self.args, 1, dtype, &[i64::from(layout_size)])?;
        let dst = if packed {
            0
        } else {
            ptr(&self.rets, 0, dtype, &[batch, output])?
        };
        let state_shape = [batch, i64::from(stride)];
        let offset = usize::from(!packed);
        let state = ptr(&self.rets, offset, dtype, &state_shape)?;
        let io = ptr(&self.rets, offset + 1, dtype, &[batch, i64::from(width)])?;
        let mask = ptr(
            if mode == 0 { &self.rets } else { &self.args },
            3,
            1,
            &[batch],
        )?;
        let residual = if mode != 0 {
            Some(ptr(&self.args, 2, dtype, &state_shape)?)
        } else {
            None
        };
        if self.context.is_null() || !unsafe { sized(self.api, size_of::<Api>()) } {
            return Err("missing CUDA execution context".into());
        }
        let api = unsafe { &*self.api };
        let stream_get = api.stream_get.ok_or("missing Stream_Get")?;
        let ordinal_get = api.ordinal_get.ok_or("missing DeviceOrdinal_Get")?;
        let mut stream = StreamArgs {
            size: size_of::<StreamArgs>(),
            extension: null_mut(),
            context: self.context,
            stream: null_mut(),
        };
        let mut device = OrdinalArgs {
            size: offset_of!(OrdinalArgs, ordinal) + 4,
            extension: null_mut(),
            context: self.context,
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
        let engine = unsafe {
            if double {
                gpu::CudaF64::for_stream(stream, device.ordinal).map(Engine::Double)
            } else {
                gpu::Cuda::for_stream(stream, device.ordinal).map(Engine::Single)
            }
        }
        .map_err(super::device_error)?;
        if packed && io == src {
            return Err("aliased CUDA tangent".into());
        }
        if let Some(saved) = residual {
            if saved == state {
                return Err("aliased CUDA residual".into());
            }
            unsafe { engine.copy(state, saved, batch as usize * stride as usize, stream) }
                .map_err(super::device_error)?;
        }
        if packed {
            unsafe { engine.copy(io, src, batch as usize * width as usize, stream) }
                .map_err(super::device_error)?;
        }
        let (p, y) = if mode == 2 { (dst, src) } else { (src, dst) };
        super::launch_device(
            &engine,
            stream,
            mode,
            [batch as u32, n, stride, width],
            k,
            [state, io, p, y, mask, layout],
        )
        .map_err(super::device_error)?;
        Ok(null_mut())
    }
}

enum Target {
    Original,
    Jerk,
    Smooth,
}
unsafe fn dispatch(frame: *const Frame, cuda: bool, target: Target) -> Result<Ptr, String> {
    let api = unsafe { (*frame).prefix.api };
    let (major, minor) = unsafe { ((*api).version.major, (*api).version.minor) };
    if major != 0 || !matches!(minor, 5 | 6) {
        return Err("unsupported XLA FFI API".into());
    }
    if !unsafe { sized(frame, offset_of!(Frame, future)) }
        || unsafe { (*frame).prefix.stage } != EXECUTE
    {
        return Err("invalid XLA FFI call frame".into());
    }
    let ext = unsafe { (*frame).prefix.extension };
    if !ext.is_null() {
        if !unsafe { sized(ext, size_of::<Extension>()) } || unsafe { (*ext).kind } != METADATA {
            return Err("invalid extension".into());
        }
        let meta = unsafe { (*ext).metadata };
        if !unsafe { sized(meta, offset_of!(Metadata, traits) + 4) }
            || unsafe { (*meta).version.size } < size_of::<Version>()
        {
            return Err("invalid metadata".into());
        }
        unsafe {
            (*meta).version.major = major;
            (*meta).version.minor = minor;
            (*meta).traits = 0;
        }
        return Ok(null_mut());
    }
    let prefix = unsafe { &(*frame).prefix };
    if matches!(target, Target::Smooth) {
        return smooth::execute(prefix, cuda);
    }
    if matches!(target, Target::Jerk) {
        return jerk::execute(prefix, cuda);
    }
    if cuda {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        return prefix.execute_cuda();
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        return Err("CUDA unavailable".into());
    }
    prefix.execute().map(|()| null_mut())
}

pub(super) unsafe extern "C" fn handler(frame: *const Frame) -> Ptr {
    unsafe { handle(frame, false, Target::Original) }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub(super) unsafe extern "C" fn cuda_handler(frame: *const Frame) -> Ptr {
    unsafe { handle(frame, true, Target::Original) }
}

unsafe fn handle(frame: *const Frame, cuda: bool, target: Target) -> Ptr {
    if !unsafe { sized(frame, offset_of!(FramePrefix, context)) } {
        return null_mut();
    }
    let api = unsafe { (*frame).prefix.api };
    if !unsafe { sized(api, offset_of!(Api, rest)) } {
        return null_mut();
    }
    let Some(create) = (unsafe { (*api).create }) else {
        return null_mut();
    };
    let (code, message) =
        match std::panic::catch_unwind(|| unsafe { dispatch(frame, cuda, target) }) {
            Ok(Ok(error)) => return error,
            Ok(Err(e)) => (3, e),
            Err(_) => (13, "ChronoPath native handler panicked".into()),
        };
    let message = CString::new(message).unwrap_or_default();
    let mut args = ErrorArgs {
        size: offset_of!(ErrorArgs, code) + 4,
        extension: null_mut(),
        message: message.as_ptr(),
        code,
    };
    unsafe { create(&mut args) }
}
