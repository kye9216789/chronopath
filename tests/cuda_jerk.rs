#![cfg(all(feature = "cuda", target_os = "linux"))]
use chronopath::{cuda::*, jerk::*};
use std::{
    ffi::{c_char, c_void},
    ptr::null_mut,
    time::Instant,
};
type Ptr = *mut c_void;
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> Ptr;
    fn dlsym(lib: Ptr, name: *const c_char) -> Ptr;
}
macro_rules! driver {
($name:literal,$ty:ty,$($arg:expr),*)=>{{
unsafe{
static LIB:std::sync::OnceLock<usize>=std::sync::OnceLock::new();
let lib=*LIB.get_or_init(||dlopen(c"libcuda.so.1".as_ptr(),2) as usize) as Ptr;
let sym=dlsym(lib,concat!($name,"\0").as_ptr().cast());
assert!(!sym.is_null());
let f=std::mem::transmute::<Ptr,$ty>(sym);
assert_eq!(f($($arg),*),0,$name);
}
}}
}
struct Device {
    stream: Ptr,
    alloc: Vec<Ptr>,
    gpu: JerkCuda,
}
impl Device {
    fn new(fp32: bool) -> Self {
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
        let gpu = unsafe { JerkCuda::for_stream(fp32, stream, 0).unwrap() };
        Self {
            stream,
            alloc: vec![],
            gpu,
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
        self.sync();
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
struct Run<T> {
    dev: Device,
    c: JerkLayout,
    b: usize,
    f: JerkForward,
    g: JerkProduct,
    input: *mut T,
}
impl<T: Copy + Default> Run<T> {
    fn new(s: &[f64], d: usize, stops: &[usize], o: Options, p: &[T]) -> Self {
        Self::with_layout(s, d, stops, o, p, Layout::default())
    }
    fn with_layout(
        s: &[f64],
        d: usize,
        stops: &[usize],
        o: Options,
        p: &[T],
        layout: Layout,
    ) -> Self {
        let n = s.len();
        let b = p.len() / layout.packing(n, d).unwrap().param_len();
        let c = JerkLayout::with_layout(b, n, d, o, layout).unwrap();
        assert_eq!(b * c.param_len(), p.len());
        let mut dev = Device::new(size_of::<T>() == 4);
        let mut fixed = vec![0; n];
        fixed[0] = 1;
        fixed[n - 1] = 1;
        for &i in stops {
            fixed[i] = 1;
        }
        let input = dev.put(p);
        let f = JerkForward {
            grid: dev.put(s),
            fixed: dev.put(&fixed),
            params: input.cast(),
            output: dev.alloc::<T>(b * c.output_len()).cast(),
            state: dev.alloc(b * c.state_len()),
            status: dev.alloc(b),
            diagnostics: dev.alloc(b * 16),
            scratch: dev.alloc(b * c.scratch_len()),
        };
        let g = JerkProduct {
            state: f.state,
            status: f.status,
            seed: dev.alloc::<T>(b * c.param_len()).cast(),
            output: dev.alloc::<T>(b * c.param_len()).cast(),
            errors: dev.alloc(b),
            residual: dev.alloc(b),
            scratch: f.scratch,
        };
        let run = Self {
            dev,
            c,
            b,
            f,
            g,
            input,
        };
        run.launch();
        run.dev.sync();
        run
    }
    fn launch(&self) {
        unsafe { self.dev.gpu.forward(self.c, self.f).unwrap() }
    }
    fn status(&self) -> Vec<i32> {
        self.dev.get(self.f.status, self.b)
    }
    fn diag(&self) -> Vec<f64> {
        self.dev.get(self.f.diagnostics, self.b * 16)
    }
    fn out(&self) -> Vec<T> {
        self.dev
            .get(self.f.output.cast(), self.b * self.c.output_len())
    }
    fn product(&self, mode: JerkMode, x: &[T]) -> Vec<T> {
        assert_eq!(
            x.len(),
            self.b
                * if matches!(mode, JerkMode::Jvp) {
                    self.c.param_len()
                } else {
                    self.c.output_len()
                }
        );
        self.dev.upload(self.g.seed.cast_mut().cast(), x);
        unsafe {
            self.dev.gpu.products(self.c, self.g, mode).unwrap();
        }
        self.dev.get(
            self.g.output.cast(),
            match mode {
                JerkMode::Jvp => self.b * self.c.output_len(),
                JerkMode::Vjp => self.b * self.c.param_len(),
                JerkMode::BatchReduce => self.c.param_len(),
            },
        )
    }
    fn errors(&self) -> Vec<i32> {
        self.dev.get(self.g.errors, self.b)
    }
}
const MODELS: [Model; 3] = [Model::A, Model::B, Model::CThenB];
fn grid(n: usize, power: f64) -> Vec<f64> {
    (0..n)
        .map(|i| (i as f64 / (n - 1) as f64).powf(power))
        .collect()
}
fn data(s: &[f64], d: usize, ends: [f64; 2]) -> Vec<f64> {
    let mut p = vec![2.; d];
    p.extend(vec![3.; d]);
    p.extend(vec![20.; d]);
    p.extend(ends);
    for order in 0..3 {
        for &t in s {
            for j in 0..d {
                let jet = if j == 0 {
                    [1., 0., 0.]
                } else if d <= 3 {
                    if j == 1 {
                        [2. * t, 2., 0.]
                    } else {
                        [3. * t * t, 6. * t, 6.]
                    }
                } else {
                    let mut a = [0.3 + 0.08 * j as f64, 0., 0.];
                    for knot in [0., 0.31, 0.64] {
                        if t >= knot {
                            let k = 0.04 * (j as f64 + 3. * knot).sin();
                            let z = t - knot;
                            a[0] += 3. * k * z * z;
                            a[1] += 6. * k * z;
                            a[2] += 6. * k;
                        }
                    }
                    a
                };
                p.push(jet[order]);
            }
        }
    }
    p
}

fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn gap(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs() / (1. + b.abs())
        })
        .fold(0., f64::max)
}
fn draw(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i + seed) as f64 * 1.31).sin() * 0.1)
        .collect()
}
fn case(n: usize, d: usize, power: f64, moving: bool) -> (Vec<f64>, Vec<f64>) {
    let s = grid(n, power);
    let mut p = data(&s, d, if moving { [0.1, 0.17] } else { [0.; 2] });
    for j in 0..d {
        p[j] += 0.13 * j as f64;
        p[d + j] += 0.3 * j as f64;
        p[2 * d + j] += 0.7 * j as f64;
        if n >= 193 {
            p[d + j] *= n as f64;
            p[2 * d + j] *= (n as f64).powi(2);
        }
    }
    (s, p)
}
fn compare(s: &[f64], d: usize, stops: &[usize], o: Options, p: &[f64]) -> Run<f64> {
    compare_layout(s, d, stops, o, p, Layout::default())
}
fn compare_layout(
    s: &[f64],
    d: usize,
    stops: &[usize],
    o: Options,
    p: &[f64],
    layout: Layout,
) -> Run<f64> {
    let spec = Spec::with_layout(s, d, stops, o, layout).unwrap();
    let cpu = spec.solve(Inputs::new(p, true)).unwrap();
    let r = Run::with_layout(s, d, stops, o, p, layout);
    let state = r.dev.get(r.f.state, r.c.state_len());
    let n = s.len();
    assert_eq!(&state[..p.len()], p);
    let saved = &state[p.len()..];
    assert_eq!(&saved[..n], s);
    for (i, idx) in cpu.resolved_indices().iter().enumerate() {
        assert_eq!(saved[n + i], f64::from(idx.is_none()));
    }
    assert_eq!(&saved[2 * n..3 * n], &r.out()[1..=n]);
    assert_eq!(saved[7 * n], r.diag()[15]);
    let diag = r.diag();
    assert_eq!(
        r.status(),
        [cpu.result().status as i32],
        "{o:?} n={} d={d} gpu={diag:?} cpu={:?}",
        s.len(),
        cpu.result().diagnostics
    );
    assert!(
        cpu.result().feasible(),
        "{o:?} n={} d={d} {diag:?}",
        s.len()
    );
    assert_eq!(cpu.has_sensitivities(), diag[15] == 0.);
    let forward = gap(&r.out(), &cpu.result().output);
    let mut a = vec![0.; spec.output_len()];
    let mut b = vec![0.; p.len()];
    let dir = draw(b.len(), 103);
    let w = draw(a.len(), 104);
    cpu.jvp(&dir, &mut a).unwrap();
    cpu.vjp(&w, &mut b).unwrap();
    let j = gap(&r.product(JerkMode::Jvp, &dir), &a);
    assert_eq!(r.errors(), [0]);
    let v = gap(&r.product(JerkMode::Vjp, &w), &b);
    assert_eq!(r.errors(), [0]);
    println!(
        "parity {:?} n={} d={d} s1={:.4e} stops={stops:?} forward={forward:e} jvp={j:e} vjp={v:e} residual={:e} condition={:e} iterations={}/{}/{} shifts={}",
        o.model,
        s.len(),
        s[1],
        diag[7],
        diag[12],
        diag[0],
        diag[1],
        diag[4],
        diag[5]
    );
    assert!(forward < 1e-10 && j < 1e-10 && v < 1e-10);
    assert_eq!(state, r.dev.get(r.f.state, r.c.state_len()));
    r
}
#[test]
fn parity() {
    for model in MODELS {
        for (n, d) in [
            (3, 1),
            (13, 2),
            (49, 3),
            (193, 7),
            (256, 1),
            (257, 2),
            (512, 3),
            (1024, 1),
        ] {
            for power in [1., 1.6] {
                let (s, p) = case(n, d, power, power > 1.);
                let stops = if n == 13 || n == 193 {
                    vec![n / 2]
                } else {
                    vec![]
                };
                compare(
                    &s,
                    d,
                    &stops,
                    Options {
                        model,
                        ..Default::default()
                    },
                    &p,
                );
            }
        }
    }
}
#[test]
fn differential() {
    for model in MODELS {
        let (s, p) = case(13, 3, 1.6, true);
        let o = Options {
            model,
            ..Default::default()
        };
        let r = compare(&s, 3, &[6], o, &p);
        r.dev.upload(r.input, &vec![f64::NAN; p.len()]);
        for seed in 103..109 {
            let d = draw(p.len(), seed);
            let w = draw(r.c.output_len(), 2 * seed);
            let a = r.product(JerkMode::Jvp, &d);
            let b = r.product(JerkMode::Vjp, &w);
            assert_eq!(r.errors(), [0]);
            let dot = (inner(&a, &w) - inner(&b, &d)).abs();
            let eval = |h: f64| {
                let x: Vec<_> = p.iter().zip(&d).map(|(a, b)| a + h * b).collect();
                let q = Run::new(&s, 3, &[6], o, &x);
                assert_eq!(q.status(), [0]);
                q.out()
            };
            let h = 1e-5;
            let fd: Vec<_> = eval(h)
                .iter()
                .zip(eval(-h))
                .map(|(a, b)| (a - b) / (2. * h))
                .collect();
            let err = gap(&a, &fd);
            let weighted = (inner(&fd, &w) - inner(&b, &d)).abs();
            println!("FD {model:?} seed={seed} jvp={err:e} vjp={weighted:e} dot={dot:e}");
            assert!(dot < 1e-12 && err < 2e-7 && weighted < 2e-7);
        }
    }
}
#[test]
fn fifth_condition_iteration() {
    let p: [f64; 56] = [
        2.0,
        83.25449821247456,
        1493.1747746439107,
        0.0,
        0.0,
        0.9128055024391288,
        0.8116948412204067,
        0.4906949494849461,
        1.0673064012696438,
        0.7331346460860765,
        1.0369474451874887,
        0.4726992448894023,
        1.0874601714630114,
        0.8015486175455527,
        0.6335307454705988,
        0.5016263854807769,
        0.4366896761799589,
        1.0517184319053499,
        0.35299172576974536,
        0.7156177289196894,
        0.3199218390797207,
        0.320473269951397,
        -4.254464620729415,
        1.850659628762389,
        6.532730114280963,
        0.4464183484274876,
        3.6523061481203505,
        -4.415764898142287,
        7.445628742966967,
        2.8201670441234787,
        3.113762058300142,
        5.721303520975958,
        -7.77764621044277,
        0.8764146530287478,
        -2.7275107525550792,
        -4.678024070880943,
        5.903576863555346,
        1.259526597806918,
        -7.6839315182790155,
        -83.70079217257506,
        -32.11275982932541,
        23.130363324297463,
        137.37957800585934,
        74.77199694519487,
        -67.58124721403689,
        -83.64567755675523,
        95.92056181740654,
        18.76927109065265,
        67.34583963950256,
        111.33437521592407,
        49.833321156389395,
        107.47719354106003,
        140.33772969357588,
        -117.32535353786207,
        121.65794327701475,
        -128.77363658387586,
    ];
    let r = Run::new(&grid(17, 1.), 1, &[], Options::default(), &p);
    assert_eq!(r.status(), [0]);
    let diag = r.diag();
    assert_eq!(diag[7], 1.6845249153907282e-15);
    assert_eq!(diag[12], 12.599091625319014);
    assert_eq!(diag[13], 6.52929401993426);
}

#[test]
fn failed_forward_cleanup() {
    let s = grid(3, 1.);
    let r = Run::new(&s, 1, &[], Options::default(), &data(&s, 1, [0.; 2]));
    assert_eq!(r.status(), [0]);
    for (speed, expected) in [(-1., 2), (2., 3), (f64::MAX, 4)] {
        let mut p = data(&s, 1, [speed, 0.]);
        if speed == f64::MAX {
            p[5] = 0.;
        }
        r.dev.upload(r.input, &p);
        r.dev.upload(r.f.state, &[1.; 36]);
        r.dev.upload(r.f.output.cast::<f64>(), &[1.; 8]);
        r.launch();
        assert_eq!(r.status(), [expected]);
        assert_eq!(r.out(), [0.; 8]);
        assert_eq!(r.dev.get(r.f.state, r.c.state_len()), [0.; 36]);
    }
}

#[test]
fn scalar() {
    let s = grid(3, 1.);
    for model in MODELS {
        let mut p = data(&s, 1, [0.; 2]);
        let o = Options {
            model,
            ..Default::default()
        };
        p[5..8].fill(0.);
        let r = Run::new(&s, 1, &[], o, &p);
        assert_ne!(r.status(), [0]);
        assert_eq!(r.out(), [0.; 8]);
        p[5..8].fill(1.);
        p[3] = 1.;
        p[6] = 3.;
        assert!(compare(&s, 1, &[], o, &p).diag()[4] > 0.);
        if model == Model::A {
            continue;
        }
        p[3] = 0.;
        p[5..8].fill(1e-10);
        p[2] = 1e6;
        let r = Run::new(&s, 1, &[], o, &p);
        assert_eq!(r.status(), [0]);
        let mut dir = [0.; 14];
        dir[2] = 1.;
        let mut w = [0.; 8];
        w[2] = 1.;
        let a = r.product(JerkMode::Jvp, &dir)[2];
        let b = r.product(JerkMode::Vjp, &w)[2];
        println!("small {model:?} x={} jvp={a} vjp={b}", r.out()[2]);
        assert!((r.out()[2] / 8_420_730_130.647_243 - 1.).abs() < 1e-8);
        for v in [a, b] {
            assert!((v / 2_325.722_15 - 1.).abs() < 1e-5);
        }
        for ends in [[0., 1.], [1., 0.]] {
            let mut p = data(&s, 1, ends);
            p[2] = 0.25;
            let r = compare(&s, 1, &[], o, &p);
            assert!((r.out()[2] - 0.5750297677216659).abs() < 1e-10);
            p[1] = 1.;
            p[3] *= 1.8;
            p[4] *= 1.8;
            assert_eq!(Run::new(&s, 1, &[], o, &p).status(), [2]);
        }
    }
    let s = grid(4, 1.);
    let mut p = data(&s, 1, [0.; 2]);
    let t = 0.3 * s[2] * (1. - s[2]);
    p[15] = -0.5;
    p[2] = 1.0001 * t.sqrt() * (0.3 + 0.5 * t);
    let r = compare(
        &s,
        1,
        &[],
        Options {
            model: Model::B,
            beta: 0.3,
            ..Default::default()
        },
        &p,
    );
    assert!(r.diag()[5] > 0.);
    let res = r.dev.get(r.g.residual, 1)[0];
    println!("shifted backward {res:e}");
    assert!(res <= 128. * f64::EPSILON);
}

#[test]
fn mixed() {
    let s = grid(3, 1.);
    let o = Options::default();
    let mut p = data(&s, 2, [0.; 2]);
    p[11] = 0.7;
    let valid = Run::new(&s, 2, &[], o, &p);
    let w = draw(valid.c.output_len(), 103);
    let grad = valid.product(JerkMode::Vjp, &w);
    for b in [1, 3, 32, 256, 1024] {
        let mut x = p.repeat(b);
        let mut weights = w.repeat(b);
        let mut expected = vec![];
        for (i, lane) in x.chunks_exact_mut(p.len()).enumerate() {
            let status = match i % 4 {
                0 => 0,
                1 => {
                    lane[6] = -1.;
                    2
                }
                2 => {
                    lane[6] = 2.;
                    3
                }
                _ => {
                    lane[0] = f64::NAN;
                    1
                }
            };
            expected.push(status);
            if status != 0 {
                weights[i * w.len()..(i + 1) * w.len()].fill(if i % 3 == 1 {
                    f64::NAN
                } else {
                    7.
                });
            }
        }
        let r = Run::new(&s, 2, &[], o, &x);
        assert_eq!(r.status(), expected);
        let g = r.product(JerkMode::Vjp, &weights);
        let y = r.out();
        for (i, &status) in expected.iter().enumerate() {
            let col = &g[i * p.len()..(i + 1) * p.len()];
            if status == 0 {
                assert_eq!(col, grad)
            } else {
                assert!(
                    col.iter()
                        .chain(&y[i * w.len()..(i + 1) * w.len()])
                        .all(|&v| v == 0.)
                );
            }
        }
        let out = r.product(JerkMode::BatchReduce, &weights);
        let total: Vec<_> = grad.iter().map(|a| a * b.div_ceil(4) as f64).collect();
        assert!(gap(&out, &total) < 1e-13);
        assert_eq!(r.errors(), vec![0; b]);
        weights[0] = f64::NAN;
        r.product(JerkMode::BatchReduce, &weights);
        assert_eq!(r.errors()[0], 2);
        for lane in x.chunks_exact_mut(p.len()) {
            lane[6] = -1.;
        }
        let failed = Run::new(&s, 2, &[], o, &x);
        assert_eq!(
            failed.product(JerkMode::BatchReduce, &weights),
            vec![0.; p.len()]
        );
        assert_eq!(failed.errors(), vec![0; b]);
        println!("masked batch={b} ok");
    }
    let mut x = p.repeat(3);
    x[p.len() + 11] = 1.;
    let r = Run::new(&s, 2, &[], o, &x);
    assert_eq!(r.status(), [0; 3]);
    assert_eq!(r.diag()[31], 2.);
    r.product(JerkMode::Vjp, &w.repeat(3));
    assert_eq!(r.errors(), [0, 1, 0]);
}
#[test]
fn shapes_and_streams() {
    let o = Options::default();
    for (b, n, d) in [
        (65537, 3, 1),
        (1, 1025, 2),
        (1, 3, usize::MAX),
        (65536, 1024, 7),
    ] {
        assert!(JerkLayout::new(b, n, d, o).is_err());
    }
    let (s, p) = case(13, 2, 1., false);
    let a = Run::new(&s, 2, &[], o, &p);
    let mut q = p.clone();
    q[0] = 1.5;
    let b = Run::new(&s, 2, &[], o, &q);
    assert_ne!(a.dev.stream, b.dev.stream);
    let first = a.out();
    let second = b.out();
    assert_ne!(first, second);
    for _ in 0..3 {
        a.launch();
        b.launch();
    }
    b.dev.sync();
    a.dev.sync();
    assert_eq!(a.out(), first);
    assert_eq!(b.out(), second);
}
#[test]
fn quantized() {
    for model in MODELS {
        let o = Options {
            model,
            ..Default::default()
        };
        for n in [3, 13, 49, 257] {
            let (s, p) = case(n, 2, 1., true);
            let round = |v: &[f64]| v.iter().map(|&a| a as f32).collect::<Vec<_>>();
            let widen = |v: &[f32]| v.iter().map(|&a| a as f64).collect::<Vec<_>>();
            let x = round(&p);
            let a = Run::new(&s, 2, &[], o, &x);
            let b = Run::new(&s, 2, &[], o, &widen(&x));
            assert_eq!(a.status(), b.status());
            assert_eq!(b.status(), [0]);
            assert_eq!(a.out(), round(&b.out()));
            for mode in [JerkMode::Jvp, JerkMode::Vjp] {
                let dir = round(&draw(
                    if matches!(mode, JerkMode::Jvp) {
                        p.len()
                    } else {
                        a.c.output_len()
                    },
                    103,
                ));
                let y = a.product(mode, &dir);
                let z = b.product(mode, &widen(&dir));
                assert_eq!(a.errors(), [0]);
                assert_eq!(b.errors(), [0]);
                assert_eq!(y, round(&z));
            }
            println!("rounded {model:?} n={n} exact f32 casts");
        }
    }
}
#[test]
fn timings() {
    for n in [13, 49, 256] {
        let (s, p) = case(n, 1, 1., false);
        for b in [1, 32, 256, 1024] {
            let r = Run::new(&s, 1, &[], Options::default(), &p.repeat(b));
            if b == 1 && n == 13 {
                for k in 0..3 {
                    println!(
                        "kernel={k} regs static_shared local {:?}",
                        r.dev.gpu.attributes(k).unwrap()
                    );
                }
            }
            assert_eq!(r.status(), vec![0; b]);
            let seed = draw(p.len(), 103).repeat(b);
            r.dev.upload(r.g.seed.cast_mut().cast(), &seed);
            let mut times = [0.; 3];
            for (k, t) in times.iter_mut().enumerate() {
                let launch = || {
                    if k == 0 {
                        r.launch()
                    } else {
                        unsafe {
                            r.dev
                                .gpu
                                .products(
                                    r.c,
                                    r.g,
                                    if k == 1 { JerkMode::Jvp } else { JerkMode::Vjp },
                                )
                                .unwrap()
                        }
                    }
                };
                launch();
                r.dev.sync();
                let start = Instant::now();
                for _ in 0..5 {
                    launch();
                }
                r.dev.sync();
                *t = start.elapsed().as_secs_f64() * 2e5;
                if k != 0 {
                    assert_eq!(r.errors(), vec![0; b]);
                }
            }
            println!(
                "timing n={n} B={b} scratch={} dynamic_shared={} us {times:?}",
                r.c.scratch_len() * b * 8,
                n * 32
            );
        }
    }
}

#[test]
fn stationary_and_reversing() {
    let s = grid(13, 1.);
    for model in MODELS {
        let o = Options {
            model,
            ..Default::default()
        };
        for reverse in [false, true] {
            let mut p = data(&s, 2, [0.; 2]);
            for (i, &t) in s.iter().enumerate() {
                p[9 + 2 * i] = if reverse { 2. * t - 1. } else { 0. };
                p[9 + 2 * i + 2 * s.len()] = if reverse { 2. } else { 0. };
            }
            compare(&s, 2, &[], o, &p);
        }
    }
}
#[test]
fn precision_and_mask() {
    let s = grid(3, 1.);
    let p = data(&s, 1, [1e-25, 0.]);
    let x = p.iter().map(|&v| v as f32).collect::<Vec<_>>();
    let a = Run::new(&s, 1, &[], Options::default(), &x);
    assert_eq!(a.status(), [4]);
    assert!(a.diag()[12] > 0.);
    assert_eq!(a.dev.get(a.f.state, a.c.state_len()), [0.; 36]);
    assert_eq!(a.out(), [0.; 8]);
    assert_eq!(a.product(JerkMode::Jvp, &[f32::NAN; 14]), [0.; 8]);
    assert_eq!(a.errors(), [0]);
    let b = Run::new(&s, 1, &[], Options::default(), &p);
    assert_eq!(b.status(), [0]);
    let mut seed = [0.; 14];
    seed[6] = f64::INFINITY;
    b.product(JerkMode::Jvp, &seed);
    assert_eq!(b.errors(), [2]);
    let stops = Run::new(&s, 1, &[1], Options::default(), &p);
    assert_eq!(stops.status(), [3]);
    let mut invalid = s.clone();
    invalid[1] = 1.;
    assert_eq!(
        Run::new(&invalid, 1, &[], Options::default(), &p).status(),
        [1]
    );
}
#[test]
fn quantized_differences() {
    let (s, p) = case(13, 2, 1., true);
    let x = p.iter().map(|&v| v as f32).collect::<Vec<_>>();
    let dir = draw(p.len(), 103)
        .iter()
        .map(|&v| v as f32)
        .collect::<Vec<_>>();
    for model in MODELS {
        let o = Options {
            model,
            ..Default::default()
        };
        let r = Run::new(&s, 2, &[], o, &x);
        assert_eq!(r.status(), [0]);
        let j = r.product(JerkMode::Jvp, &dir);
        let eval = |h: f32| {
            let p = x
                .iter()
                .zip(&dir)
                .map(|(a, b)| a + h * b)
                .collect::<Vec<_>>();
            let q = Run::new(&s, 2, &[], o, &p);
            assert_eq!(q.status(), [0]);
            q.out()
        };
        for h in [0.0025, 0.005, 0.01] {
            let fd = eval(h)
                .into_iter()
                .zip(eval(-h))
                .map(|(a, b)| (a - b) / (2. * h));
            let e = fd
                .zip(&j)
                .map(|(a, b)| (a - b).abs() / (1. + b.abs()))
                .fold(0f32, f32::max);
            println!("f32 FD {model:?} h={h} max={e:e}");
            assert!(e < 0.003);
        }
    }
}

impl Run<f64> {
    fn auto(&mut self) {
        self.f.diagnostics = self.dev.alloc(self.b * JerkLayout::AUTO_DIAGNOSTICS);
        unsafe { self.dev.gpu.forward_auto(self.c, self.f).unwrap() }
        self.dev.sync();
    }
}

#[test]
fn auto_parity() {
    for model in [Model::A, Model::B, Model::CThenB] {
        let o = Options {
            model,
            ..Options::default()
        };
        for (n, d, b) in [
            (3, 1, 256),
            (13, 2, 32),
            (49, 2, 1),
            (193, 7, 1),
            (256, 1, 1),
            (257, 1, 1),
            (1024, 1, 1),
        ] {
            let s = grid(n, if n == 13 { 1.2 } else { 1. });
            let stops: &[usize] = if n == 49 { &[24] } else { &[] };
            let p = data(&s, d, if n == 13 { [0.1, 0.2] } else { [0.; 2] });
            let spec = Spec::new(&s, d, stops, o).unwrap();
            let cpu = spec.solve_auto(Inputs::new(&p, true)).unwrap();
            assert!(cpu.converged());
            let mut r = Run::new(&s, d, stops, o, &p.repeat(b));
            r.auto();
            let diag = r.dev.get(r.f.diagnostics, b * AUTO_DIAGNOSTICS);
            let output = r.out();
            assert_eq!(r.status(), vec![0; b], "{model:?} {n} {:?}", &diag[..24]);
            let mut error = 0_f64;
            for (a, y) in diag
                .chunks_exact(24)
                .zip(output.chunks_exact(r.c.output_len()))
            {
                assert_eq!(a[23], cpu.diagnostics[23], "{model:?} {n} {a:?}");
                assert_eq!(a[15], 1.);
                assert!(a[21] > 0. && a[22] == 1. && a.iter().all(|v| v.is_finite()));
                error = error.max(gap(y, &cpu.output));
            }
            eprintln!("{model:?} n={n} d={d} b={b} error={error:e}");
            assert!(error <= 1e-8);
            r.product(JerkMode::Jvp, &vec![1.; p.len() * b]);
            assert_eq!(r.errors(), vec![1; b]);
        }
    }
}
#[test]
fn auto_scaled_dense_parity() {
    let s = grid(1024, 1.);
    for model in MODELS {
        let o = Options {
            model,
            ..Options::default()
        };
        let spec = Spec::new(&s, 1, &[], o).unwrap();
        for (scale, h) in [(100., 1_f64), (1., 0.01)] {
            let mut p = data(&s, 1, [0.; 2]);
            for v in &mut p {
                *v *= scale;
            }
            for (i, limit) in p[..3].iter_mut().enumerate() {
                *limit /= h.powi(i as i32 + 1);
            }
            let cpu = spec.solve_auto(Inputs::new(&p, true)).unwrap();
            assert!(cpu.converged());
            let mut r = Run::new(&s, 1, &[], o, &p);
            r.auto();
            assert_eq!(r.status(), vec![0]);
            let diag = r.dev.get(r.f.diagnostics, AUTO_DIAGNOSTICS);
            assert_eq!(diag[22], 1.);
            let error = gap(&r.out(), &cpu.output);
            eprintln!("{model:?} scale={scale} h={h} error={error:e}");
            assert!(error <= 1e-8);
        }
    }
}
#[test]
fn auto_precision_and_lanes() {
    let s = grid(13, 1.);
    let p = data(&s, 1, [0.; 2]);
    let o = Options::default();
    let single = Run::new(
        &s,
        1,
        &[],
        o,
        &p.iter().map(|v| *v as f32).collect::<Vec<_>>(),
    );
    assert!(unsafe { single.dev.gpu.forward_auto(single.c, single.f) }.is_err());
    let mut inputs = p.repeat(3);
    inputs[p.len() + 5..p.len() + 18].fill(0.);
    inputs[2 * p.len()] = 0.5;
    let mut r = Run::new(&s, 1, &[], o, &inputs);
    r.auto();
    assert_eq!(r.status(), [0, 4, 0]);
    let diag = r.dev.get(r.f.diagnostics, 72);
    assert_eq!(diag[47], 7.);
    assert!(diag.iter().all(|x| x.is_finite()));
    let out = r.out();
    let y = r.c.output_len();
    assert_eq!(out[y..2 * y], vec![0.; y]);
    assert!(out[2 * y] > out[0]);
    let state = r.dev.get(r.f.state, r.c.state_len() * 3);
    assert!(
        state[r.c.state_len()..2 * r.c.state_len()]
            .iter()
            .all(|x| *x == 0.)
    );
}
#[test]
fn auto_timings() {
    let s = grid(49, 1.);
    for jerk in [4., 32.] {
        let mut p = data(&s, 1, [0.; 2]);
        p[2] = jerk;
        let mut r = Run::new(&s, 1, &[], Options::default(), &p.repeat(32));
        r.auto();
        eprintln!("attributes {:?}", r.dev.gpu.attributes(0).unwrap());
        for automatic in [false, true] {
            let mut times = Vec::new();
            for i in 0..23 {
                let start = Instant::now();
                if automatic {
                    unsafe { r.dev.gpu.forward_auto(r.c, r.f).unwrap() }
                } else {
                    r.launch()
                }
                r.dev.sync();
                if i >= 3 {
                    times.push(start.elapsed().as_secs_f64() * 1e3)
                }
            }
            assert_eq!(r.status(), vec![0; 32]);
            times.sort_by(f64::total_cmp);
            eprintln!(
                "J={jerk} auto={automatic} median={} p95={} ms",
                times[9], times[18]
            );
        }
    }
}

#[test]
fn auto_graph_and_streams() {
    let s = grid(49, 1.);
    let mut p = data(&s, 1, [0.; 2]);
    let mut paths = Vec::new();
    for limits in [[3., 5., 4.], [2., 1., 4.], [0.5, 1., 4.], [0.25, 3., 4.]] {
        p[..3].copy_from_slice(&limits);
        for h in [0.01_f64, 1., 100.] {
            let mut lane = p.clone();
            for (i, v) in lane[..3].iter_mut().enumerate() {
                *v /= h.powi(i as i32 + 1)
            }
            paths.extend(lane);
        }
    }
    let mut runs = Vec::new();
    for model in MODELS {
        let o = Options {
            model,
            ..Options::default()
        };
        let mut r = Run::new(&s, 1, &[], o, &paths);
        r.auto();
        let spec = Spec::new(&s, 1, &[], o).unwrap();
        let inputs = paths
            .chunks_exact(p.len())
            .map(|x| Inputs::new(x, true))
            .collect::<Vec<_>>();
        let cpu = spec.prepare_auto_batch(&inputs).unwrap();
        let diag = r.dev.get(r.f.diagnostics, r.b * AUTO_DIAGNOSTICS);
        let output = r.out();
        assert_eq!(r.status(), vec![0; r.b]);
        for (i, a) in cpu.iter().enumerate() {
            assert!(a.converged());
            assert_eq!(diag[i * 24 + 23], a.diagnostics[23]);
            let y = r.c.output_len();
            let error = gap(&output[i * y..(i + 1) * y], &a.output);
            eprintln!("{model:?} lane={i} error={error:e}");
            assert!(error <= 1e-8);
        }
        runs.push((r, output));
    }
    for (r, _) in &runs {
        unsafe { r.dev.gpu.forward_auto(r.c, r.f).unwrap() }
    }
    for (r, output) in &runs {
        assert_eq!(r.out(), *output)
    }
    let (r, output) = &runs[0];
    with_graph(
        r,
        || unsafe { r.dev.gpu.forward_auto(r.c, r.f).unwrap() },
        |launch| {
            r.launch();
            launch();
            assert_eq!(r.out(), *output);
        },
    );
}
fn with_graph(r: &Run<f64>, capture: impl FnOnce(), check: impl FnOnce(&dyn Fn())) {
    let mut graph = null_mut();
    let mut executable = null_mut();
    let mut nodes = 0;
    driver!(
        "cuStreamBeginCapture_v2",
        extern "C" fn(Ptr, i32) -> i32,
        r.dev.stream,
        1
    );
    capture();
    driver!(
        "cuStreamEndCapture",
        extern "C" fn(Ptr, &mut Ptr) -> i32,
        r.dev.stream,
        &mut graph
    );
    driver!(
        "cuGraphGetNodes",
        extern "C" fn(Ptr, Ptr, &mut usize) -> i32,
        graph,
        null_mut(),
        &mut nodes
    );
    assert_eq!(nodes, 1);
    driver!(
        "cuGraphInstantiateWithFlags",
        extern "C" fn(&mut Ptr, Ptr, u64) -> i32,
        &mut executable,
        graph,
        0
    );
    check(&|| {
        driver!(
            "cuGraphLaunch",
            extern "C" fn(Ptr, Ptr) -> i32,
            executable,
            r.dev.stream
        )
    });
    driver!("cuGraphExecDestroy", extern "C" fn(Ptr) -> i32, executable);
    driver!("cuGraphDestroy", extern "C" fn(Ptr) -> i32, graph);
}

fn six_axis(grid: &[f64], payload: &[f64], dip: f64) -> Vec<f64> {
    let mut p = vec![];
    for &t in grid {
        p.push(1.48 - dip * (-((t - 0.5) / 0.112).powi(2)).exp());
        p.extend([1.6; 5]);
    }
    for base in [4., 40.] {
        p.extend((0..6).map(|j| base + j as f64))
    }
    p.extend(payload);
    for k in 0..3 {
        for &t in grid {
            for [a, b, c] in [
                [0.86, 0.19, -0.27],
                [0.22, -0.74, 1.13],
                [-0.12, 0.14, 0.36],
                [0.24, -0.27, 0.18],
                [-0.16, 0.25, -0.22],
                [0.11, 0.13, -0.38],
            ] {
                p.push([a + b * t + c * t * t / 2., b + c * t, c][k]);
            }
        }
    }
    p
}
fn check_auto(r: &mut Run<f64>, spec: &Spec, p: &[f64]) {
    let cpu = spec.solve_auto(Inputs::new(p, true)).unwrap();
    r.auto();
    let diag = r.dev.get(r.f.diagnostics, AUTO_DIAGNOSTICS);
    assert_eq!(r.status(), [cpu.status as i32], "{diag:?} {cpu:?}");
    let error = gap(&r.out(), &cpu.output);
    let checkpoint = gap(&diag[15..], &cpu.diagnostics[15..]);
    println!(
        "bounds auto n={} {:?} error={error:e} checkpoint={checkpoint:e}",
        spec.n(),
        cpu.model
    );
    assert!(
        error < 1e-8 && checkpoint < 1e-8,
        "{diag:?} {:?}",
        cpu.diagnostics
    );
    assert_eq!(&diag[22..], &cpu.diagnostics[22..]);
    assert_eq!(diag[16], cpu.mu_final());
}
#[test]
fn bounds_six_axis() {
    use EndpointKind::*;
    let s = grid(25, 1.);
    let cases: &[([EndpointKind; 2], &[f64])] = &[
        ([Fixed, Free], &[0.6]),
        ([Fixed, Box], &[0.6, 0.28, 1.18]),
        ([Box, Box], &[0., 1.3, 0.27, 1.17]),
        ([Free, Free], &[]),
        ([Box, Fixed], &[0.12, 1.2, 0.6]),
        ([Box, Free], &[0.25, 1.24]),
        ([Fixed, Free], &[0.]),
        ([Box, Fixed], &[0.12, 1.2, 0.]),
        ([Lower, Box], &[0.1, 0.55, 0.55]),
        ([Box, Lower], &[0., 0., 0.2]),
    ];
    for model in MODELS {
        let o = Options {
            model,
            mu: 0.002,
            beta: 0.04,
            tolerance: Some(2e-13),
            ..Default::default()
        };
        for &(endpoints, payload) in cases {
            let layout = Layout {
                endpoints,
                velocity: VelocityLayout::Node,
            };
            let p = six_axis(&s, payload, 0.78);
            let mut r = compare_layout(&s, 6, &[], o, &p, layout);
            let spec = Spec::with_layout(&s, 6, &[], o, layout).unwrap();
            check_auto(&mut r, &spec, &p);
        }
    }
}
fn line(n: usize, layout: Layout, payload: &[f64]) -> Vec<f64> {
    let mut p = vec![
        2.;
        if layout.velocity == VelocityLayout::Node {
            n
        } else {
            1
        }
    ];
    p.extend([3., 20.]);
    p.extend(payload);
    p.extend(vec![1.; n]);
    p.extend(vec![0.; 2 * n]);
    p
}
#[test]
fn bounds_storage() {
    use EndpointKind::*;
    for model in MODELS {
        let o = Options {
            model,
            ..Default::default()
        };
        for n in [3, 31, 32, 33, 255, 256, 257, 1024] {
            let s = grid(n, if n == 3 { 1.3 } else { 1. });
            let layout = Layout {
                endpoints: [Box, Lower],
                velocity: if n % 2 == 0 || n == 3 {
                    VelocityLayout::Node
                } else {
                    VelocityLayout::Constant
                },
            };
            let mut p = line(n, layout, &[0.1, 1.35, 0.2]);
            let pack = layout.packing(n, 1).unwrap();
            if n >= 193 {
                p[pack.acceleration(0)] *= n as f64;
                p[pack.jerk(0)] *= (n as f64).powi(2);
            }
            let mut r = compare_layout(&s, 1, &[], o, &p, layout);
            let spec = Spec::with_layout(&s, 1, &[], o, layout).unwrap();
            if n == 1024 {
                for v in &mut p[..pack.endpoints()[0]] {
                    *v *= 100.;
                }
                for v in &mut p[pack.jet(0, 0)[0]..] {
                    *v *= 100.;
                }
                r.dev.upload(r.input, &p);
            }
            check_auto(&mut r, &spec, &p);
        }
    }
}
#[test]
fn bounds_auto_screens() {
    use EndpointKind::*;
    let s = [0., 0.5, 1.];
    let o = Options {
        mu: 0.002,
        beta: 0.04,
        tolerance: Some(2e-13),
        ..Default::default()
    };
    let layout = Layout {
        endpoints: [Free, Lower],
        velocity: VelocityLayout::Constant,
    };
    let mut p = line(3, layout, &[0.3]);
    let mut r = compare_layout(&s, 1, &[1], o, &p, layout);
    let spec = Spec::with_layout(&s, 1, &[1], o, layout).unwrap();
    check_auto(&mut r, &spec, &p);
    p[4..6].fill(0.);
    r.dev.upload(r.input, &p);
    check_auto(&mut r, &spec, &p);
    assert_eq!(r.status(), [Status::InsufficientAccuracy as i32]);
    let layout = Layout {
        endpoints: [Box, Free],
        ..layout
    };
    let p = line(3, layout, &[0., 1. / 64.]);
    let mut r = Run::with_layout(&s, 1, &[1], o, &p, layout);
    let spec = Spec::with_layout(&s, 1, &[1], o, layout).unwrap();
    check_auto(&mut r, &spec, &p);
    let diag = r.dev.get(r.f.diagnostics, AUTO_DIAGNOSTICS);
    assert_eq!(diag[17..19], [2., 4.]);
    assert_eq!(diag[23], 1.);
}

#[test]
fn bounds_status_priority() {
    use EndpointKind::*;
    use Status::{Infeasible, InsufficientAccuracy, Unresolved};
    let s = [0., 0.5, 1.];
    let o = Options::default();
    let thin = f64::from_bits(1f64.to_bits() + 1);
    for (d, velocity) in [(1, VelocityLayout::Constant), (2, VelocityLayout::Node)] {
        let check = |endpoints, cases: &[(&[f64], Status)]| {
            let layout = Layout {
                endpoints,
                velocity,
            };
            let spec = Spec::with_layout(&s, d, &[], o, layout).unwrap();
            let pack = layout.packing(s.len(), d).unwrap();
            let mut batch = Vec::new();
            let mut expected = Vec::new();
            for &(ends, status) in cases {
                let mut p = vec![1.6; pack.acceleration(0)];
                p.extend(vec![5.; d]);
                p.extend(vec![40.; d]);
                p.extend(ends);
                p.extend(vec![1.; s.len() * d]);
                p.extend(vec![0.; 2 * s.len() * d]);
                let input = Inputs::new(&p, true);
                assert_eq!(
                    spec.solve(input).unwrap().result().status,
                    status,
                    "{ends:?}"
                );
                assert_eq!(spec.solve_auto(input).unwrap().status, status, "{ends:?}");
                batch.extend(p);
                expected.push(status as i32);
            }
            let mut run = Run::with_layout(&s, d, &[], o, &batch, layout);
            assert_eq!(run.status(), expected, "fixed {layout:?}");
            run.auto();
            assert_eq!(run.status(), expected, "auto {layout:?}");
        };
        check(
            [Fixed, Free],
            &[
                (&[-1e-200], Infeasible),
                (&[0.4], Status::Ok),
                (&[-1e200], Infeasible),
                (&[-0.01], Infeasible),
                (&[1e200], InsufficientAccuracy),
            ],
        );
        check(
            [Box, Box],
            &[
                (&[1.9, 2., 1., thin], Infeasible),
                (&[1.9, 2., 1., 1.1], Infeasible),
                (&[1., thin, 1.9, 2.], InsufficientAccuracy),
                (&[1.6, 1.6, 2., 2.], Infeasible),
                (&[1.6, 1.6, 1., thin], Unresolved),
                (&[2., 2., 1e200, 1e200], Infeasible),
                (&[1e200, 1e200, 2., 2.], InsufficientAccuracy),
            ],
        );
    }
}

#[test]
fn bounds_graph_and_batch() {
    use EndpointKind::*;
    let layout = Layout {
        endpoints: [Box, Box],
        velocity: VelocityLayout::Node,
    };
    let s = grid(3, 1.);
    let o = Options::default();
    let spec = Spec::with_layout(&s, 1, &[], o, layout).unwrap();
    let tied = line(3, layout, &[0., 0., 0.4, 0.4]);
    let open = line(3, layout, &[0.1, 1.2, 0.2, 1.1]);
    let mut lanes = [
        tied,
        open,
        line(3, layout, &[1., 0., 0., 1.]),
        line(3, layout, &[0., 1., 2.1, 2.2]),
        line(3, layout, &[1., f64::from_bits(1f64.to_bits() + 1), 0., 1.]),
    ];
    let r = Run::with_layout(&s, 1, &[], o, &lanes.concat(), layout);
    let w = draw(spec.output_len(), 137);
    let seed = w.repeat(r.b);
    with_graph(
        &r,
        || r.launch(),
        |launch| {
            for _ in 0..2 {
                lanes.swap(0, 1);
                r.dev.upload(r.input, &lanes.concat());
                launch();
                assert_eq!(r.status(), [0, 0, 1, 2, 4]);
                let state = r.dev.get(r.f.state, r.b * r.c.state_len());
                let out = r.out();
                r.dev
                    .upload(r.input, &vec![f64::NAN; r.b * r.c.param_len()]);
                let grad = r.product(JerkMode::Vjp, &seed);
                assert_eq!(r.errors(), [0; 5]);
                let mut total = vec![0.; spec.param_len()];
                for (i, p) in lanes.iter().enumerate() {
                    let saved = &state[i * r.c.state_len()..(i + 1) * r.c.state_len()];
                    let y = &out[i * spec.output_len()..(i + 1) * spec.output_len()];
                    let g = &grad[i * spec.param_len()..(i + 1) * spec.param_len()];
                    if i >= 2 {
                        assert!(saved.iter().chain(y).chain(g).all(|&a| a == 0.));
                        continue;
                    }
                    let cpu = spec.solve(Inputs::new(p, true)).unwrap();
                    assert!(gap(y, &cpu.result().output) < 1e-10);
                    let mut v = vec![0.; p.len()];
                    cpu.vjp(&w, &mut v).unwrap();
                    assert!(gap(g, &v) < 1e-10);
                    for (a, b) in total.iter_mut().zip(v) {
                        *a += b;
                    }
                    for k in [0, 2] {
                        assert_eq!(
                            saved[p.len() + 3 + k],
                            f64::from(cpu.resolved_indices()[k].is_none())
                        );
                    }
                }
                assert!(gap(&r.product(JerkMode::BatchReduce, &seed), &total) < 1e-10);
                assert_eq!(r.errors(), [0; 5]);
            }
        },
    );
    r.dev.upload(r.input, &lanes.concat());
    for mask in [[0, 0, 1], [1, 2, 1], [1, 0, -1]] {
        r.dev.upload(r.f.fixed.cast_mut(), &mask);
        r.launch();
        assert_eq!(r.status(), [1; 5]);
        assert!(
            r.dev
                .get(r.f.state, r.b * r.c.state_len())
                .iter()
                .all(|&a| a == 0.)
        );
    }
}
#[test]
fn bounds_layout_and_buffers() {
    let o = Options::default();
    for flags in 0..32 {
        let l = Layout::from_flags(flags).unwrap();
        let c = JerkLayout::with_layout(32, 25, 6, o, l).unwrap();
        let p = l.packing(25, 6).unwrap();
        assert_eq!(c.param_len(), p.param_len());
        assert_eq!(c.output_len(), p.output_len());
        assert_eq!(c.state_len(), p.param_len() + 176);
        assert_eq!(c.scratch_len(), 350 + 2 * p.param_len());
    }
    let s = grid(3, 1.);
    let p = data(&s, 1, [0., 0.]);
    let r = Run::new(&s, 1, &[], o, &p);
    let mut f = r.f;
    f.output = unsafe { f.state.add(r.c.state_len() - 1) }.cast();
    assert!(unsafe { r.dev.gpu.forward(r.c, f) }.is_err());
    let mut g = r.g;
    g.output = g.seed.cast_mut();
    assert!(unsafe { r.dev.gpu.products(r.c, g, JerkMode::Vjp) }.is_err());
    let a = Run::new(
        &s,
        1,
        &[],
        o,
        &p.iter().map(|&v| v as f32).collect::<Vec<_>>(),
    );
    let c = JerkLayout::with_layout(1, 3, 1, o, Layout::from_flags(2).unwrap()).unwrap();
    assert!(unsafe { a.dev.gpu.forward(c, a.f) }.is_err());
    assert!(unsafe { a.dev.gpu.products(c, a.g, JerkMode::Jvp) }.is_err());
    for dev in [&a.dev, &r.dev] {
        for k in 0..3 {
            println!(
                "kernel={k} regs static_shared local {:?}",
                dev.gpu.attributes(k).unwrap()
            );
        }
    }
}
