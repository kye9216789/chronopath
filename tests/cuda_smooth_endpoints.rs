#![cfg(all(feature = "cuda", target_os = "linux"))]
use chronopath::{
    barrier::Options,
    cuda::{Error, has_cuda, smooth_v2::*},
    smooth_v2::{products_batch, solve_batch},
};
use std::{
    ffi::{c_char, c_void},
    ptr::null_mut,
};
const INF: f64 = f64::INFINITY;
fn layout(h: &[f64], m: usize, rows: &[[i32; 4]]) -> Layout {
    Layout::new(
        h,
        m,
        rows,
        Options {
            mu: 0.04,
            tolerance: 2e-15,
            max_iterations: 160,
        },
    )
    .unwrap()
}
fn compare(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let mut peak = 0f64;
    for (&u, &v) in x.iter().zip(y) {
        if u.is_nan() {
            assert!(v.is_nan());
            continue;
        }
        let error = (u - v).abs();
        assert!(error <= 1e-11, "{u} {v} {error}");
        peak = peak.max(error);
    }
    peak
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn audit(l: &Layout, p: &[f64], expected: i32, ad: i32) {
    let cpu = solve_batch(l, p).unwrap();
    let gpu = solve_batch_cuda(l, p).unwrap();
    assert_eq!(cpu.status, [expected], "{p:?}");
    assert_eq!(gpu.status, cpu.status, "{p:?}");
    let y = compare(&cpu.y, &gpu.y);
    let state = compare(&cpu.state, &gpu.state);
    let v: Vec<_> = (0..p.len()).map(|i| (i as f64 + 1.).sin()).collect();
    let w: Vec<_> = (0..cpu.y.len()).map(|i| (i as f64 + 1.).cos()).collect();
    let apply = |mode, seed: &[f64]| {
        let a = products_batch(l, p, &cpu.state, &cpu.status, mode, seed).unwrap();
        let b = products_batch_cuda(l, p, &gpu.state, &gpu.status, mode, seed).unwrap();
        assert_eq!(a.product_status, [ad], "{p:?}");
        assert_eq!(a.product_status, b.product_status, "{p:?}");
        if ad != 0 {
            assert!(b.out.iter().all(|x| x.to_bits() == 0));
        }
        (compare(&a.out, &b.out), b.out)
    };
    let (jvp, j) = apply(1, &v);
    let (vjp, b) = apply(2, &w);
    let adj = (dot(&j, &w) - dot(&v, &b)).abs();
    assert!(adj <= 1e-12, "{p:?} {adj}");
    println!("parity {y:e} {state:e} {jvp:e} {vjp:e} {adj:e}");
}
#[test]
fn mixed_stages() {
    for family in 0..3 {
        let mut rows = vec![];
        let mut tail = vec![];
        if family != 1 {
            rows.extend([[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [2, 2, 0, 0]]);
            tail.extend([
                0.7, 0.2, -1.5, 1.5, 0., 1., -INF, 1.6, 0.7, 0.2, -1.5, 1.5, 0., 1., -INF, 1.25,
            ]);
        }
        let m = rows.len();
        if family != 0 {
            rows.extend([[0, 1, 0, 4], [1, 0, 4, 1], [2, 2, 5, 1]]);
            tail.extend([
                0.12, 0.4, 1.2, -0.1, 0.2, 1.8, 0., 0.5, 1.3, 0.02, 0.3, 0.1, 0.01, 0.4, 0., 0.1,
                -0.08, 0.04, 0.13, 0., -0.1, 0.03, 0.1, 0.12, 0., 0.2, 0.05,
            ]);
        }
        let l = layout(&[1., 1.2], m, &rows);
        for start in [[0.7, 0.7], [0.2, 1.1]] {
            for end in [[0.65, 0.65], [0.3, 1.05]] {
                let p = [&start[..], &end[..], &tail].concat();
                audit(&l, &p, 0, 0);
            }
        }
    }
}
#[test]
fn linear_opposition_by_span() {
    let rows = [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [2, 0, 0, 0],
        [2, 0, 0, 0],
    ];
    let l = layout(&[1., 1., 1.], rows.len(), &rows);
    for (lower, status) in [(-2., 0), (0., 3)] {
        let mut p = vec![0.5, 0.5, 0.5, 0.5];
        for (span, bound) in [-2., lower, -2.].into_iter().enumerate() {
            let sign = if span == 1 { -1. } else { 1. };
            p.extend([1., 0., bound, 2., sign, 0., bound, 2.]);
        }
        audit(&l, &p, status, status);
    }
}
#[test]
fn sizes_and_windows() {
    for n in [2, 3, 5, 17, 65] {
        let h: Vec<_> = (1..n).map(|i| 0.7 + 0.1 * (i % 7) as f64).collect();
        let mut rows: Vec<_> = (0..n - 1).map(|i| [i, 0, 0, 0]).collect();
        rows.push([n - 1, 2, 0, 0]);
        let mut data = [0., 1., -INF, 1.6].repeat(n as usize);
        for i in 0..n - 1 {
            rows.push([i, 1, 0, 0]);
            data.extend([0.12, 0.3, 1.5]);
        }
        let l = layout(&h, n as usize, &rows);
        for start in [[0., 0.], [0.6, 0.6], [0., INF], [0.3, INF], [0., 1.2]] {
            for end in [[0.7, 0.7], [0., 1.], [0.1, INF], [0., INF]] {
                audit(&l, &[&start[..], &end, &data].concat(), 0, 0);
            }
        }
    }
    audit(
        &layout(&[1.], 1, &[[0, 0, 0, 0]]),
        &[0., INF, 0., INF, 1., 2., 0., 2.],
        0,
        0,
    );
    audit(
        &layout(&[1.], 1, &[[0, 0, 0, 0]]),
        &[0.5, 0.5, 0., 1., 0., 1., -INF, 1.],
        0,
        0,
    );
}
#[test]
fn terminal() {
    let l = layout(&[1.], 2, &[[1, 3, 0, 0]; 2]);
    for (p, ad) in [
        ([0.5, 0.5, 0., INF, 1., 0., 1., 1., 0., 1., -INF, 1.], 0),
        (
            [0.5, 0.5, 0., 1., 1., -0.25, 0., INF, 1., -0.25, -INF, 1.],
            0,
        ),
        ([0.5, 0.5, 0., INF, 1., 0., -1., 2., 0., 1., -INF, 1.], 7),
        (
            [0.2, 1.2, 0.3, INF, 1., -0.3, 0.1, INF, -1., -0.7, -1.5, INF],
            0,
        ),
    ] {
        audit(&l, &p, 0, ad);
    }
    let l = layout(&[1.], 0, &[[1, 3, 0, 2]]);
    for r in [0.131, 0.17, 0.23] {
        audit(
            &l,
            &[0.5, 0.5, 0., INF, 0., 0., r, 1., 0.3, -0.13, 0., 1., -r],
            0,
            0,
        );
    }
    for (tilt, s) in [(0.01, 0), (-0.01, 4), (0., 4)] {
        audit(
            &l,
            &[0.5, 0.5, 0., INF, -1., 0., 1., 1., 0., -1., tilt, 1.5, 0.],
            s,
            s,
        );
    }
    audit(
        &l,
        &[0.5, 0.5, 0., INF, 0., 0., 1., 1., 0., 0., 0., 1., -1.],
        0,
        0,
    );
    audit(
        &l,
        &[0.5, 0.5, 0., INF, 0., 0., 1., 1., 0., 0., 0., 1., 1.],
        3,
        3,
    );
    audit(
        &layout(&[1.], 1, &[[1, 3, 0, 0], [1, 3, 0, 1]]),
        &[0.5, 0.5, 0., INF, 1., 0., -1., 2., 0., 1., 1.5, 0., 0., 0.5],
        0,
        7,
    );
    let l = layout(&[1.], 1, &[[1, 3, 0, 0], [1, 3, 0, 2]]);
    for tilt in [0., 1e-5, -1e-5, 0.01] {
        audit(
            &l,
            &[
                0.5, 0.5, 0., INF, 1., -2., -INF, 3., -1., 0., 1., 1., 0., -1., tilt, 2., 0.,
            ],
            0,
            0,
        );
    }
}
#[test]
fn failures() {
    let l = layout(&[1.], 0, &[]);
    assert!(forward_scratch_bytes(&l, usize::MAX).is_err());
    assert!(products_scratch_bytes(&l, 0).is_err());
    let valid = [0., 1., 0., 1.];
    let p = [valid, [0.; 4], [0., INF, 0., INF], [1., 0., 0., 1.], valid].concat();
    let cpu = solve_batch(&l, &p).unwrap();
    let b = solve_batch_cuda(&l, &p).unwrap();
    assert_eq!(cpu.status, [0, 2, 4, 1, 0]);
    assert_eq!(cpu.status, b.status);
    compare(&cpu.y, &b.y);
    compare(&cpu.state, &b.state);
    let single = solve_batch_cuda(&l, &valid).unwrap();
    for i in [0, 4] {
        assert_eq!(single.y, &b.y[4 * i..4 * i + 4]);
        assert_eq!(single.state, &b.state[9 * i..9 * i + 9]);
    }
    for mode in [1, 2] {
        let mut seed = [[1.; 4], [f64::NAN; 4], [INF; 4], [-INF; 4], [1.; 4]].concat();
        let mut state = b.state.clone();
        for expected in [[0, 2, 4, 1, 0], [7, 2, 4, 1, 7]] {
            let o = products_batch_cuda(&l, &p, &state, &b.status, mode, &seed).unwrap();
            assert_eq!(o.product_status, expected);
            assert_eq!(&o.out[..4], &o.out[16..]);
            assert!(o.out[4..16].iter().all(|v| v.to_bits() == 0));
            if expected[0] == 7 {
                assert!(o.out.iter().all(|v| v.to_bits() == 0));
            }
            seed[0] = INF;
            state[38] = 0.;
        }
    }
    audit(
        &layout(&[3.], 2, &[[0, 0, 0, 0]; 2]),
        &[
            0.,
            1.,
            0.,
            1.,
            1.,
            2.,
            1.,
            INF,
            1.,
            2.,
            -INF,
            1f64.next_up(),
        ],
        5,
        5,
    );
    audit(
        &Layout::new(
            &[1.],
            0,
            &[],
            Options {
                max_iterations: 1,
                ..l.options()
            },
        )
        .unwrap(),
        &valid,
        6,
        6,
    );
    audit(&layout(&[1.], 0, &[]), &[1e-155, 1e-155, 1., 1.], 7, 7);
}
type Ptr = *mut c_void;
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> Ptr;
    fn dlsym(lib: Ptr, name: *const c_char) -> Ptr;
}
macro_rules! invoke {
    ($lib:expr, $name:literal, $ty:ty, $($arg:expr),*) => {{
        let f = unsafe {
            let sym = dlsym($lib, concat!($name, "\0").as_ptr().cast());
            assert!(!sym.is_null());
            std::mem::transmute::<Ptr, $ty>(sym)
        };
        assert_eq!(f($($arg),*), 0, $name);
    }};
}
macro_rules! driver {
    ($name:literal, $ty:ty, $($arg:expr),*) => {{
        static LIB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let lib = *LIB.get_or_init(|| unsafe { dlopen(c"libcuda.so.1".as_ptr(), 2) as usize }) as Ptr;
        invoke!(lib, $name, $ty, $($arg),*);
    }};
}
struct Device {
    stream: Ptr,
    alloc: Vec<Ptr>,
}
impl Device {
    fn new() -> Self {
        assert!(has_cuda());
        let mut ctx = null_mut();
        driver!(
            "cuDevicePrimaryCtxRetain",
            extern "C" fn(&mut Ptr, i32) -> i32,
            &mut ctx,
            0
        );
        driver!("cuCtxPushCurrent_v2", extern "C" fn(Ptr) -> i32, ctx);
        let mut stream = null_mut();
        driver!(
            "cuStreamCreate",
            extern "C" fn(&mut Ptr, u32) -> i32,
            &mut stream,
            1
        );

        Self {
            stream,
            alloc: vec![],
        }
    }
    fn alloc<T>(&mut self, n: usize) -> *mut T {
        let mut p = null_mut();
        driver!(
            "cuMemAlloc_v2",
            extern "C" fn(&mut Ptr, usize) -> i32,
            &mut p,
            n * size_of::<T>()
        );
        self.alloc.push(p);
        p.cast()
    }
    fn put<T>(&mut self, x: &[T]) -> *mut T {
        let p = self.alloc(x.len());
        self.upload(p, x);
        self.sync();
        p
    }
    fn sync(&self) {
        driver!(
            "cuStreamSynchronize",
            extern "C" fn(Ptr) -> i32,
            self.stream
        );
    }
    fn upload<T>(&self, p: *mut T, x: &[T]) {
        driver!(
            "cuMemcpyHtoDAsync_v2",
            extern "C" fn(Ptr, *const c_void, usize, Ptr) -> i32,
            p.cast(),
            x.as_ptr().cast(),
            size_of_val(x),
            self.stream
        );
    }
    fn get<T: Default + Copy>(&self, p: *const T, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        driver!(
            "cuMemcpyDtoHAsync_v2",
            extern "C" fn(Ptr, *const c_void, usize, Ptr) -> i32,
            v.as_mut_ptr().cast(),
            p.cast(),
            n * size_of::<T>(),
            self.stream
        );
        self.sync();
        v
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        self.sync();
        for &p in &self.alloc {
            driver!("cuMemFree_v2", extern "C" fn(Ptr) -> i32, p);
        }
        driver!("cuStreamDestroy_v2", extern "C" fn(Ptr) -> i32, self.stream);
        let mut ctx = null_mut();
        driver!(
            "cuCtxPopCurrent_v2",
            extern "C" fn(&mut Ptr) -> i32,
            &mut ctx
        );
        driver!("cuDevicePrimaryCtxRelease_v2", extern "C" fn(i32) -> i32, 0);
    }
}
fn compile(source: &str, arch: i32) -> (Vec<u8>, String) {
    use std::ffi::CString;
    let lib = std::env::var("CHRONOPATH_NVRTC_PATH")
        .into_iter()
        .chain(["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"].map(String::from))
        .find_map(|path| {
            let name = CString::new(path).unwrap();
            let p = unsafe { dlopen(name.as_ptr(), 2) };
            (!p.is_null()).then_some(p)
        })
        .unwrap();
    let mut program = null_mut();
    let source = CString::new(source).unwrap();
    invoke!(
        lib,
        "nvrtcCreateProgram",
        extern "C" fn(&mut Ptr, *const c_char, *const c_char, i32, Ptr, Ptr) -> i32,
        &mut program,
        source.as_ptr(),
        c"smooth_v2.cu".as_ptr(),
        0,
        null_mut(),
        null_mut()
    );
    let flag = CString::new(format!("--gpu-architecture=sm_{arch}")).unwrap();
    let opts = [
        flag.as_c_str(),
        c"--std=c++17",
        c"--fmad=false",
        c"--ftz=false",
        c"--prec-div=true",
        c"--prec-sqrt=true",
        c"--ptxas-options=-v",
    ]
    .map(|s| s.as_ptr());
    invoke!(
        lib,
        "nvrtcCompileProgram",
        extern "C" fn(Ptr, i32, *const *const c_char) -> i32,
        program,
        opts.len() as i32,
        opts.as_ptr()
    );
    let mut size = 0usize;
    invoke!(
        lib,
        "nvrtcGetProgramLogSize",
        extern "C" fn(Ptr, &mut usize) -> i32,
        program,
        &mut size
    );
    let mut log = vec![0u8; size];
    invoke!(
        lib,
        "nvrtcGetProgramLog",
        extern "C" fn(Ptr, *mut u8) -> i32,
        program,
        log.as_mut_ptr()
    );
    invoke!(
        lib,
        "nvrtcGetCUBINSize",
        extern "C" fn(Ptr, &mut usize) -> i32,
        program,
        &mut size
    );
    let mut cubin = vec![0u8; size];
    invoke!(
        lib,
        "nvrtcGetCUBIN",
        extern "C" fn(Ptr, *mut u8) -> i32,
        program,
        cubin.as_mut_ptr()
    );
    invoke!(
        lib,
        "nvrtcDestroyProgram",
        extern "C" fn(&mut Ptr) -> i32,
        &mut program
    );
    (cubin, String::from_utf8(log).unwrap())
}
fn device_arch() -> i32 {
    let mut major = 0;
    let mut minor = 0;
    driver!(
        "cuDeviceGetAttribute",
        extern "C" fn(&mut i32, i32, i32) -> i32,
        &mut major,
        75,
        0
    );
    driver!(
        "cuDeviceGetAttribute",
        extern "C" fn(&mut i32, i32, i32) -> i32,
        &mut minor,
        76,
        0
    );
    major * 10 + minor
}
#[test]
fn sm89_resources() {
    if std::env::var("CUDA_CACHE_DISABLE").as_deref() != Ok("1") {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "sm89_resources", "--nocapture"])
            .env("CUDA_CACHE_DISABLE", "1")
            .status()
            .unwrap();
        assert!(result.success());
        return;
    }
    let (cubin, log) = compile(include_str!("../src/cuda/smooth_v2.cu"), 89);
    assert!(!cubin.is_empty());
    let mut functions = 0;
    for line in log.lines().filter(|line| line.contains("spill stores")) {
        assert!(
            line.contains(", 0 bytes spill stores, 0 bytes spill loads"),
            "{line}"
        );
        functions += 1;
    }
    assert!(functions >= 5);
    let _device = Device::new();
    let mut module = null_mut();
    if device_arch() == 89 {
        driver!(
            "cuModuleLoadData",
            extern "C" fn(&mut Ptr, *const u8) -> i32,
            &mut module,
            cubin.as_ptr()
        );
    }
    for name in [
        "smooth_prepare",
        "smooth_phase",
        "smooth_newton",
        "smooth_pack",
        "smooth_product",
    ] {
        assert!(log.contains(&format!("entry function '{name}'")), "{log}");
        if !module.is_null() {
            let symbol = std::ffi::CString::new(name).unwrap();
            let mut function = null_mut();
            driver!(
                "cuModuleGetFunction",
                extern "C" fn(&mut Ptr, Ptr, *const c_char) -> i32,
                &mut function,
                module,
                symbol.as_ptr()
            );
            let mut local = 0;
            let mut regs = 0;
            driver!(
                "cuFuncGetAttribute",
                extern "C" fn(&mut i32, i32, Ptr) -> i32,
                &mut local,
                3,
                function
            );
            driver!(
                "cuFuncGetAttribute",
                extern "C" fn(&mut i32, i32, Ptr) -> i32,
                &mut regs,
                4,
                function
            );
            println!("resources {name} {regs} {local}");
        }
    }
    if !module.is_null() {
        driver!("cuModuleUnload", extern "C" fn(Ptr) -> i32, module);
    }
    println!("{log}");
}
#[test]
fn raw_buffer_overlap() {
    let mut dev = Device::new();
    let stream = dev.stream;
    let program = unsafe { Program::for_stream(stream, 0).unwrap() };
    let l = layout(&[1.25], 0, &[]);
    let bytes = forward_scratch_bytes(&l, 1).unwrap();
    let p = dev.put(&[0.5f64, 0.5, 0.75, 0.75, 0., 0., 0., 0.]);
    let out = p.wrapping_add(4);
    let state = dev.alloc::<f64>(l.state_width());
    let status = dev.alloc::<i32>(1);
    let b = Buffers {
        h: dev.put(l.spans()) as _,
        rows: out.wrapping_add(1) as _,
        p: p as _,
        out: out as _,
        state: state as _,
        status: status as _,
        scratch: dev.alloc::<u8>(bytes) as _,
        ..Default::default()
    };
    let forward = |buffers| unsafe { program.launch_forward_raw(stream, &l, 1, buffers, bytes) };
    forward(b).unwrap();
    assert_eq!(dev.get(status, 1), [0]);
    let seed = dev.put(&[1f64, 1., 0., 0.]);
    let product_status = dev.alloc::<i32>(1);
    let state_bits = || dev.get(state.cast::<u64>(), l.state_width());
    let saved = state_bits();
    let push = Buffers {
        prior: b.status,
        status: product_status as _,
        seed: seed as _,
        ..b
    };
    let products =
        |mode, buffers| unsafe { program.launch_products_raw(stream, &l, 1, mode, buffers, bytes) };
    products(1, push).unwrap();
    assert_eq!(dev.get(product_status, 1), [0]);
    compare(&dev.get(out, 4), &[1., 0., -0.8, -0.8]);
    for mode in [1, 2] {
        products(mode, Buffers { seed: b.p, ..push }).unwrap();
        assert_eq!(dev.get(product_status, 1), [0]);
        for buffers in [
            Buffers {
                out: push.seed,
                ..push
            },
            Buffers {
                out: b.state + 8,
                ..push
            },
            Buffers {
                status: push.prior,
                ..push
            },
            Buffers {
                seed: b.scratch,
                ..push
            },
        ] {
            assert_eq!(products(mode, buffers), Err(Error::Shape));
            assert_eq!(state_bits(), saved);
        }
    }
    for buffers in [
        Buffers { out: b.p, ..b },
        Buffers { h: b.state, ..b },
        Buffers {
            out: b.out - 8,
            ..b
        },
        Buffers {
            state: b.scratch,
            ..b
        },
        Buffers { status: b.out, ..b },
        Buffers {
            status: b.out + 28,
            ..b
        },
    ] {
        assert_eq!(forward(buffers), Err(Error::Shape));
        assert_eq!(state_bits(), saved);
    }
}

#[test]
fn raw_stream_reuse() {
    let mut dev = Device::new();
    let stream = dev.stream;
    let program = unsafe { Program::for_stream(stream, 0).unwrap() };
    let l = layout(&[0.9, 1.2], 2, &[[0, 1, 0, 0], [2, 3, 0, 0], [1, 0, 0, 1]]);
    let bytes = forward_scratch_bytes(&l, 1)
        .unwrap()
        .max(products_scratch_bytes(&l, 1).unwrap());
    let d = l.input_width();
    let y = l.output_width();
    let p = dev.alloc::<f64>(d);
    let out = dev.alloc::<f64>(y);
    let status = dev.alloc::<i32>(1);
    let state = dev.alloc::<f64>(l.state_width());
    let b = Buffers {
        p: p as _,
        h: dev.put(l.spans()) as _,
        rows: dev.put(l.descriptors()) as _,
        state: state as _,
        out: out as _,
        status: status as _,
        scratch: dev.alloc::<u8>(bytes) as _,
        ..Default::default()
    };
    let v = dev.put(&vec![0.3f64; d]);
    let w = dev.put(&vec![0.7f64; y]);
    let jvp = dev.alloc::<f64>(y);
    let vjp = dev.alloc::<f64>(d);
    let error = dev.alloc::<f64>(1);
    let push = Buffers {
        prior: b.status,
        status: dev.alloc::<i32>(1) as _,
        out: jvp as _,
        seed: v as _,
        ..b
    };
    let pull = Buffers {
        out: vjp as _,
        seed: w as _,
        status: dev.alloc::<i32>(1) as _,
        ..push
    };
    let (cubin, _) = compile(
        r#"extern "C" __global__ void adjoint(double *err,const double *v,const double *w,const double *j,const double *b,int d,int n){
 double x=0,y=0;
 for(int i=0;i<n;i++)x+=w[i]*j[i];
 for(int i=0;i<d;i++)y+=v[i]*b[i];
 *err=fabs(x-y);
 }"#,
        device_arch(),
    );
    let mut module = null_mut();
    let mut function = null_mut();
    driver!(
        "cuModuleLoadData",
        extern "C" fn(&mut Ptr, *const u8) -> i32,
        &mut module,
        cubin.as_ptr()
    );
    driver!(
        "cuModuleGetFunction",
        extern "C" fn(&mut Ptr, Ptr, *const c_char) -> i32,
        &mut function,
        module,
        c"adjoint".as_ptr()
    );
    let args = [
        error as u64,
        v as _,
        w as _,
        jvp as _,
        vjp as _,
        d as _,
        y as _,
    ];
    let mut ptrs = args
        .each_ref()
        .map(|x| std::ptr::from_ref(x).cast_mut().cast::<c_void>());
    assert!(unsafe { program.launch_forward_raw(stream, &l, 1, b, bytes - 1) }.is_err());
    let overlapping_rows = Buffers { rows: b.out, ..b };
    assert_eq!(
        unsafe { program.launch_forward_raw(stream, &l, 1, overlapping_rows, bytes) },
        Err(Error::Shape)
    );
    let mut graph = null_mut();
    let mut exec = null_mut();
    driver!(
        "cuStreamBeginCapture_v2",
        extern "C" fn(Ptr, i32) -> i32,
        stream,
        2
    );
    unsafe {
        program.launch_forward_raw(stream, &l, 1, b, bytes).unwrap();
        program
            .launch_products_raw(stream, &l, 1, 1, push, bytes)
            .unwrap();
        program
            .launch_products_raw(stream, &l, 1, 2, pull, bytes)
            .unwrap();
    }
    driver!(
        "cuStreamEndCapture",
        extern "C" fn(Ptr, &mut Ptr) -> i32,
        stream,
        &mut graph
    );
    let mut nodes = [null_mut(); 16];
    let mut count = nodes.len();
    driver!(
        "cuGraphGetNodes",
        extern "C" fn(Ptr, *mut Ptr, &mut usize) -> i32,
        graph,
        nodes.as_mut_ptr(),
        &mut count
    );
    assert_eq!(count, 8);
    for node in &nodes[..count] {
        let mut kind = -1;
        driver!(
            "cuGraphNodeGetType",
            extern "C" fn(Ptr, &mut i32) -> i32,
            *node,
            &mut kind
        );
        assert_eq!(kind, 0);
    }
    driver!(
        "cuGraphInstantiateWithFlags",
        extern "C" fn(&mut Ptr, Ptr, u64) -> i32,
        &mut exec,
        graph,
        0
    );
    for speed in [0., 0.25, 0.8, 0.4] {
        let input = [
            speed, speed, 0.1, INF, 0., 1., -INF, 1.5, 0., 1., -INF, 1.4, 0.2, 0.3, 1.8, 0.1, 0.3,
            0.1,
        ];
        let cpu = solve_batch(&l, &input).unwrap();
        assert_eq!(cpu.status, [0]);
        dev.upload(p, &input);
        driver!(
            "cuGraphLaunch",
            extern "C" fn(Ptr, Ptr) -> i32,
            exec,
            stream
        );
        driver!(
            "cuLaunchKernel",
            extern "C" fn(Ptr, u32, u32, u32, u32, u32, u32, u32, Ptr, *mut Ptr, Ptr) -> i32,
            function,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            stream,
            ptrs.as_mut_ptr(),
            null_mut()
        );
        let adj = dev.get(error, 1)[0];
        println!("device adjoint {adj:e}");
        assert!(adj <= 1e-12);
        for s in [b.status, push.status, pull.status] {
            assert_eq!(dev.get(s as *const i32, 1), [0]);
        }
        compare(&cpu.y, &dev.get(out, y));
        compare(&cpu.state, &dev.get(state, l.state_width()));
        for (mode, seed, result, width) in [(1, vec![0.3; d], jvp, y), (2, vec![0.7; y], vjp, d)] {
            let expected =
                products_batch(&l, &input, &cpu.state, &cpu.status, mode, &seed).unwrap();
            assert_eq!(expected.product_status, [0]);
            compare(&expected.out, &dev.get(result, width));
        }
    }
    driver!("cuGraphExecDestroy", extern "C" fn(Ptr) -> i32, exec);
    driver!("cuGraphDestroy", extern "C" fn(Ptr) -> i32, graph);
    driver!("cuModuleUnload", extern "C" fn(Ptr) -> i32, module);
}

#[test]
fn conic_neighbors_across_blocks() {
    let l = layout(&[1.], 0, &[[1, 3, 0, 5]]);
    let valid = [
        0.5, 0.5, 0., INF, 0., 0., 1., 1., 0., 0., 0., 1., -1., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
    ];
    let mut p = valid.repeat(131);
    for (i, lane) in p.chunks_exact_mut(valid.len()).enumerate() {
        match i % 5 {
            1 => lane[0] = f64::NAN,
            2 => lane[12] = 1.,
            3 => lane[12] = 2.,
            4 => lane[3] = 1e200,
            _ => {}
        }
    }
    let cpu = solve_batch(&l, &p).unwrap();
    let b = solve_batch_cuda(&l, &p).unwrap();
    assert_eq!(cpu.status, b.status);
    assert_eq!(&b.status[..5], &[0, 1, 3, 2, 1]);
    compare(&cpu.y, &b.y);
    compare(&cpu.state, &b.state);
    for mode in [1, 2] {
        let (input, width) = if mode == 1 {
            (l.input_width(), l.output_width())
        } else {
            (l.output_width(), l.input_width())
        };
        let mut seeds = vec![0.3; input * b.status.len()];
        for (i, seed) in seeds.chunks_exact_mut(input).enumerate() {
            if b.status[i] != 0 {
                seed.fill([f64::NAN, INF, -INF][i % 3]);
            }
        }
        let q = products_batch_cuda(&l, &p, &b.state, &b.status, mode, &seeds).unwrap();
        let reference = products_batch(&l, &p, &cpu.state, &cpu.status, mode, &seeds).unwrap();
        assert_eq!(q.product_status, b.status);
        compare(&reference.out, &q.out);
        for (i, lane) in q.out.chunks_exact(width).enumerate() {
            if b.status[i] != 0 {
                assert!(lane.iter().all(|v| v.to_bits() == 0));
            } else {
                assert!(
                    lane.iter()
                        .zip(&q.out)
                        .all(|(v, w)| v.to_bits() == w.to_bits())
                );
            }
        }
    }
}

#[test]
fn tilted_parabola_batch() {
    let l = layout(&[1.], 0, &[[1, 3, 0, 2]]);
    let mut p = vec![];
    let mut add =
        |tilt, slope| p.extend([0.5, 0.5, 0., 1., -1., 0., 1., 1., 0., -1., tilt, slope, 0.]);
    for slope in [0.3, 0.7, 1.5, 2., 2.3, 3., 5.] {
        for i in 1..=100 {
            add(i as f64 / 1000., slope);
        }
    }
    let mut state = 112u64;
    let mut rand = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..3000 {
        add(0.001 + 0.099 * rand(), 0.1 + rand());
    }
    let cpu = solve_batch(&l, &p).unwrap();
    let gpu = solve_batch_cuda(&l, &p).unwrap();
    for (i, lane) in p.chunks_exact(l.input_width()).enumerate() {
        assert_eq!(cpu.status[i], 0);
        assert_eq!(gpu.status[i], 0, "{i} {lane:?}");
    }
    let y = compare(&cpu.y, &gpu.y);
    let state = compare(&cpu.state, &gpu.state);
    println!("tilted {y:e} {state:e}");
    for mode in [1, 2] {
        let seed = vec![0.25; if mode == 1 { p.len() } else { cpu.y.len() }];
        let a = products_batch(&l, &p, &cpu.state, &cpu.status, mode, &seed).unwrap();
        let b = products_batch_cuda(&l, &p, &gpu.state, &gpu.status, mode, &seed).unwrap();
        for (i, (&x, &z)) in a.product_status.iter().zip(&b.product_status).enumerate() {
            assert_eq!(x, z, "{i} {:?}", &p[i * 13..i * 13 + 13]);
        }
        let error = compare(&a.out, &b.out);
        println!(
            "tilted mode {mode} error {error:e} regular {}",
            a.product_status.iter().filter(|&&s| s == 0).count()
        );
    }
}
