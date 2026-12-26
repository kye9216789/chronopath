mod ffi;

use chronopath::{
    barrier::{
        Options,
        implicit::{self, OwnedLinearization, Parameters, Profile, Solved},
    },
    budget::Budget,
    grid::{Endpoint, Grid},
    physical::{Bounds, Row},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use std::{
    collections::BTreeMap,
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
};

#[cfg(all(feature = "cuda", target_os = "linux"))]
use chronopath::cuda as gpu;
#[cfg(all(feature = "metal", target_os = "macos"))]
use chronopath::metal as gpu;
static CUDA_SOLVES: AtomicUsize = AtomicUsize::new(0);
static CUDA_PRODUCTS: AtomicUsize = AtomicUsize::new(0);
#[cfg(all(feature = "cuda", target_os = "linux"))]
use {CUDA_PRODUCTS as GPU_PRODUCTS, CUDA_SOLVES as GPU_SOLVES};
#[cfg(all(feature = "metal", target_os = "macos"))]
use {METAL_PRODUCTS as GPU_PRODUCTS, METAL_SOLVES as GPU_SOLVES};

fn cuda_inits() -> usize {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        gpu::initializations()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        0
    }
}
static LIVE: AtomicUsize = AtomicUsize::new(0);
static CPU_SOLVES: AtomicUsize = AtomicUsize::new(0);
static CPU_LINEARIZATIONS: AtomicUsize = AtomicUsize::new(0);
static METAL_INITS: AtomicUsize = AtomicUsize::new(0);
static METAL_SOLVES: AtomicUsize = AtomicUsize::new(0);
static METAL_PRODUCTS: AtomicUsize = AtomicUsize::new(0);

type Lane = (String, Vec<f64>, BTreeMap<String, f64>, String);
fn failed(e: impl std::fmt::Debug) -> Lane {
    (
        format!("{e:?}"),
        vec![],
        BTreeMap::new(),
        "Unverified".into(),
    )
}

fn budget_info(diag: &mut BTreeMap<String, f64>, budget: Option<Budget>) -> &'static str {
    if let Some(Budget::Met(gap) | Budget::BoundExceeded(gap)) = budget {
        for (key, value) in [
            ("barrier", gap.barrier),
            ("finite_iteration", gap.finite_iteration),
            ("roundoff", gap.roundoff),
            ("total", gap.total),
        ] {
            diag.insert(key.into(), value);
        }
    }
    match budget {
        Some(Budget::Met(_)) => "Met",
        Some(Budget::BoundExceeded(_)) => "BoundExceeded",
        Some(Budget::Unverified) => "Unverified",
        None => "Unrequested",
    }
}

struct Layout {
    nodes: Vec<f64>,
    kinds: Vec<u8>,
    rows: Vec<(usize, bool)>,
    moving: Vec<usize>,
}
impl Layout {
    fn new(
        nodes: Vec<f64>,
        kinds: Vec<u8>,
        rows: Vec<(usize, bool)>,
    ) -> Result<Self, &'static str> {
        let moving: Vec<_> = kinds
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| (k == 2).then_some(i))
            .collect();
        let n = nodes.len();
        if n < 2
            || kinds.len() != n
            || kinds.iter().any(|&k| k > 2)
            || rows.iter().any(|r| r.0 >= n - 1)
            || rows.windows(2).any(|w| w[0].0 > w[1].0)
        {
            return Err("invalid batch layout");
        }
        Ok(Self {
            nodes,
            kinds,
            rows,
            moving,
        })
    }
    fn inputs(&self) -> usize {
        self.moving.len() + 4 * self.rows.len()
    }

    fn build(&self, p: &[f64]) -> Result<Grid, chronopath::Error> {
        let mut fixed: Vec<_> = self
            .kinds
            .iter()
            .map(|&k| if k == 0 { None } else { Some(0.) })
            .collect();
        for (&i, &x) in self.moving.iter().zip(p) {
            if x <= 0. {
                return Err(chronopath::Error::InvalidInput);
            }
            fixed[i] = Some(x);
        }
        let mut g = Grid::new(&self.nodes, &fixed)?;
        for (&(i, right), r) in self.rows.iter().zip(p[self.moving.len()..].chunks_exact(4)) {
            g.add(
                i,
                if right {
                    Endpoint::Right
                } else {
                    Endpoint::Left
                },
                Row::new(r[0], r[1], Bounds::new(r[2], r[3])?)?,
            )?;
        }
        Ok(g)
    }
    fn forward(&self, x: &[f64], seconds: f64) -> Vec<f64> {
        let mut v = x.to_vec();
        v.extend(
            x.windows(2)
                .zip(self.nodes.windows(2))
                .map(|(w, s)| (w[1] - w[0]) / (2. * (s[1] - s[0]))),
        );
        v.push(seconds);
        v
    }
    fn tangent(&self, d: &[f64]) -> Parameters {
        let mut fixed = vec![0.; self.nodes.len()];
        for (&i, &x) in self.moving.iter().zip(d) {
            fixed[i] = x
        }
        let rows = d[self.moving.len()..]
            .chunks_exact(4)
            .map(|r| [r[0], r[1], r[2], r[3]])
            .collect();
        Parameters { fixed, rows }
    }
    fn loss(&self, w: &[f64]) -> Profile {
        let n = self.nodes.len();
        Profile {
            x: w[..n].to_vec(),
            u: w[n..2 * n - 1].to_vec(),
            seconds: w[2 * n - 1],
        }
    }
    fn pull(&self, p: Parameters) -> Vec<f64> {
        self.moving
            .iter()
            .map(|&i| p.fixed[i])
            .chain(p.rows.into_iter().flatten())
            .collect()
    }
    fn cpu_forward(&self, p: &chronopath::barrier::Solution, audit: Option<Budget>) -> Lane {
        let mut diag = BTreeMap::new();
        for (key, val) in [
            ("iterations", p.iterations as f64),
            ("scaled_residual", p.scaled_residual),
            ("residual_inf", p.residual_inf),
            ("max_condition", p.max_condition),
            ("max_linear_residual", p.max_linear_residual),
            ("inequalities", p.inequalities as f64),
            ("backtracks", p.backtracks as f64),
        ] {
            diag.insert(key.into(), val);
        }
        if let Some(v) = p.min_slack {
            diag.insert("min_slack".into(), v);
        }
        diag.insert("mu_used".into(), p.mu);
        let budget = budget_info(&mut diag, audit);
        (
            format!("{:?}", p.status),
            self.forward(&p.x, p.seconds),
            diag,
            budget.into(),
        )
    }

    fn product(&self, state: &CpuLane, mode: u8, arg: &[f64]) -> Lane {
        let mut diag = BTreeMap::new();
        let l = match state.linear.get_or_init(|| {
            CPU_LINEARIZATIONS.fetch_add(1, Relaxed);
            state.solved.linearize()
        }) {
            Ok(l) => l,
            Err(e) => return failed(e),
        };
        diag.insert("condition".into(), l.condition());
        let out = if mode == 1 {
            l.jvp(&self.tangent(arg)).map(flat)
        } else {
            l.vjp(&self.loss(arg)).map(|p| self.pull(p))
        };
        match out {
            Ok(v) => ("Ok".into(), v, diag, "Unrequested".into()),
            Err(e) => failed(e),
        }
    }
}
fn flat(y: Profile) -> Vec<f64> {
    y.x.into_iter().chain(y.u).chain([y.seconds]).collect()
}

struct CpuLane {
    solved: Solved,
    linear: OnceLock<Result<OwnedLinearization, implicit::Error>>,
}

enum State {
    Cpu(Vec<Result<CpuLane, Lane>>),
    #[cfg(any(
        all(feature = "metal", target_os = "macos"),
        all(feature = "cuda", target_os = "linux")
    ))]
    Device(Box<DeviceBatch>),
}

#[pyclass(frozen)]
struct Prepared {
    layout: Layout,
    count: usize,
    state: State,
}

impl Drop for Prepared {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Relaxed);
    }
}

#[pymethods]
impl Prepared {
    fn product(&self, py: Python<'_>, mode: u8, args: Vec<Vec<f64>>) -> PyResult<Vec<Lane>> {
        let l = &self.layout;
        let width = match mode {
            1 => l.inputs(),
            2 => 2 * l.nodes.len(),
            _ => return Err(PyValueError::new_err("invalid product")),
        };
        if args.len() != self.count || args.iter().any(|v| v.len() != width) {
            return Err(PyValueError::new_err("invalid batch layout"));
        }
        py.detach(|| self.products(mode, &args))
            .map_err(PyRuntimeError::new_err)
    }
}

impl Prepared {
    fn compute(
        l: Layout,
        params: &[Vec<f64>],
        op: Options,
        backend: u8,
        target: Option<f64>,
        scale_mu: bool,
    ) -> Result<(Vec<Lane>, Self), String> {
        let count = params.len();
        let (lanes, state) = {
            let grids: Vec<_> = params.iter().map(|p| l.build(p)).collect();
            if backend != 0 {
                if backend == 1 && !cfg!(all(feature = "metal", target_os = "macos")) {
                    return Err("Metal not compiled".into());
                }
                if backend == 2 && !cfg!(all(feature = "cuda", target_os = "linux")) {
                    return Err("CUDA not compiled".into());
                }
                if backend > 2 {
                    return Err("unknown backend".into());
                }
                #[cfg(any(
                    all(feature = "metal", target_os = "macos"),
                    all(feature = "cuda", target_os = "linux")
                ))]
                {
                    device(&l, grids, op.mu, target, scale_mu)?
                }
                #[cfg(not(any(
                    all(feature = "metal", target_os = "macos"),
                    all(feature = "cuda", target_os = "linux")
                )))]
                return Err("GPU not compiled".into());
            } else {
                let (lanes, states) = grids
                    .into_iter()
                    .map(|grid| {
                        let result = grid.map_err(failed).and_then(|g| {
                            let mut options = op;
                            if let Some(t) = target.filter(|_| scale_mu) {
                                options.mu = g.budget_mu(t).map_err(failed)?;
                            }
                            CPU_SOLVES.fetch_add(1, Relaxed);
                            Ok(g.prepare(options))
                        });
                        match result {
                            Ok(Ok(solved)) => {
                                let audit = target.map(|t| solved.assess(t));
                                (
                                    l.cpu_forward(solved.solution(), audit),
                                    Ok(CpuLane {
                                        solved,
                                        linear: OnceLock::new(),
                                    }),
                                )
                            }
                            Ok(Err(e)) => (failed(e), Err(failed(implicit::Error::Forward(e)))),
                            Err(error) => (error.clone(), Err(error)),
                        }
                    })
                    .unzip();
                (lanes, State::Cpu(states))
            }
        };
        LIVE.fetch_add(1, Relaxed);
        Ok((
            lanes,
            Prepared {
                layout: l,
                count,
                state,
            },
        ))
    }

    fn products(&self, mode: u8, args: &[Vec<f64>]) -> Result<Vec<Lane>, String> {
        let l = &self.layout;
        match &self.state {
            State::Cpu(lanes) => Ok(lanes
                .iter()
                .zip(args)
                .map(|(lane, arg)| match lane {
                    Ok(cpu) => l.product(cpu, mode, arg),
                    Err(e) => e.clone(),
                })
                .collect()),
            #[cfg(any(
                all(feature = "metal", target_os = "macos"),
                all(feature = "cuda", target_os = "linux")
            ))]
            State::Device(device) => device.product(l, mode, args),
        }
    }
}

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", target_os = "linux")
))]
struct DeviceBatch {
    batch: Option<gpu::OwnedBatch>,
    valid: Vec<usize>,
    failures: Vec<Lane>,
}

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", target_os = "linux")
))]
fn device_error(e: gpu::Error) -> String {
    format!(
        "{} {e:?}",
        if cfg!(target_os = "linux") {
            "CUDA"
        } else {
            "Metal"
        }
    )
}

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", target_os = "linux")
))]
impl DeviceBatch {
    fn product(&self, l: &Layout, mode: u8, args: &[Vec<f64>]) -> Result<Vec<Lane>, String> {
        let mut out = self.failures.clone();
        let Some(batch) = &self.batch else {
            return Ok(out);
        };
        let valid = &self.valid;
        GPU_PRODUCTS.fetch_add(1, Relaxed);
        let products = if mode == 1 {
            batch
                .jvp(
                    &valid
                        .iter()
                        .map(|&i| l.tangent(&args[i]))
                        .collect::<Vec<_>>(),
                )
                .map_err(device_error)?
                .results
                .into_iter()
                .map(|r| r.map(flat))
                .collect::<Vec<_>>()
        } else {
            batch
                .vjp(&valid.iter().map(|&i| l.loss(&args[i])).collect::<Vec<_>>())
                .map_err(device_error)?
                .results
                .into_iter()
                .map(|r| r.map(|p| l.pull(p)))
                .collect()
        };
        for (k, (result, &i)) in products.into_iter().zip(valid).enumerate() {
            out[i] = match result {
                Ok(v) => (
                    "Ok".into(),
                    v,
                    diagnostics(batch.profile(k).unwrap()),
                    "Unrequested".into(),
                ),
                Err(e) => failed(e),
            };
        }
        Ok(out)
    }
}

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", target_os = "linux")
))]
fn diagnostics(p: &gpu::Forward) -> BTreeMap<String, f64> {
    BTreeMap::from([
        ("iterations".into(), p.iterations as f64),
        ("mu_used".into(), p.mu),
        ("device_mu".into(), f64::from(p.mu as f32)),
        ("scaled_residual".into(), p.residual),
        ("device_residual".into(), p.device_residual),
    ])
}

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", target_os = "linux")
))]
fn device(
    l: &Layout,
    grids: Vec<Result<Grid, chronopath::Error>>,
    mu: f64,
    target: Option<f64>,
    scale_mu: bool,
) -> Result<(Vec<Lane>, State), String> {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    let gpu = gpu::Cuda::new().map_err(device_error)?;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let gpu = {
        use gpu::Metal;
        use std::sync::Mutex;
        static ENGINE: Mutex<Option<Metal>> = Mutex::new(None);
        let mut engine = ENGINE.lock().map_err(|_| "Metal init poisoned")?;
        if engine.is_none() {
            *engine = Some(Metal::new().map_err(device_error)?);
            METAL_INITS.fetch_add(1, Relaxed);
        }
        engine.as_ref().unwrap().clone()
    };
    let mut out: Vec<_> = grids
        .iter()
        .map(|g| g.as_ref().map_or_else(failed, |_| Lane::default()))
        .collect();
    let valid: Vec<_> = grids
        .iter()
        .enumerate()
        .filter_map(|(i, g)| g.is_ok().then_some(i))
        .collect();
    let mut state = DeviceBatch {
        valid,
        failures: out.clone(),
        batch: None,
    };
    let valid = &state.valid;
    if valid.is_empty() {
        return Ok((out, State::Device(Box::new(state))));
    }
    let inputs: Vec<_> = grids.into_iter().flatten().collect();
    GPU_SOLVES.fetch_add(1, Relaxed);
    let (batch, budgets) = if let Some(t) = target.filter(|_| scale_mu) {
        let (b, audit) = gpu.solve_budget(&inputs, t).map_err(device_error)?;
        (b, Some(audit))
    } else {
        (
            gpu.solve(&inputs, &vec![mu; inputs.len()])
                .map_err(device_error)?,
            None,
        )
    };
    for (k, &i) in valid.iter().enumerate() {
        let Some(p) = batch.profile(k) else {
            out[i] = failed(batch.results()[k].as_ref().unwrap_err());
            continue;
        };
        let mut diag = diagnostics(p);
        let audit = target.map(|t| {
            budgets
                .as_ref()
                .map_or_else(|| p.assess(&inputs[k], t), |b| b[k])
        });
        let flag = budget_info(&mut diag, audit);
        let status = match &batch.results()[k] {
            Ok(_) => "Converged".into(),
            Err(e) => format!("{e:?}"),
        };
        out[i] = (status, l.forward(&p.x, p.seconds), diag, flag.into());
    }
    state.batch = Some(batch);
    Ok((out, State::Device(Box::new(state))))
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn launch_device(
    engine: &gpu::Cuda,
    stream: *mut std::ffi::c_void,
    mode: u32,
    [batch, n, stride, width]: [u32; 4],
    k: u32,
    mut addresses: [usize; 6],
) -> Result<(), gpu::Error> {
    use gpu::Kernel::*;
    use std::ffi::c_void;
    let mut params = [batch, n, stride, width];
    let dims = params.as_mut_ptr().cast::<c_void>();
    let [state_ptr, io_ptr, p_ptr, y_ptr, mask_ptr, layout_ptr] = addresses
        .each_mut()
        .map(|ptr| std::ptr::from_mut(ptr).cast::<c_void>());
    let launch =
        |kernel, args: &mut [*mut c_void]| unsafe { engine.launch(kernel, batch, stream, args) };
    if mode == 1 {
        launch(PackJvp, &mut [io_ptr, p_ptr, mask_ptr, layout_ptr, dims])?;
        launch(Products, &mut [state_ptr, io_ptr, dims])?;
        launch(UnpackJvp, &mut [y_ptr, io_ptr, dims])?;
    } else if mode == 2 {
        launch(PackVjp, &mut [io_ptr, y_ptr, mask_ptr, dims])?;
        launch(Products, &mut [state_ptr, io_ptr, dims])?;
        launch(UnpackVjp, &mut [p_ptr, io_ptr, mask_ptr, layout_ptr, dims])?;
    } else {
        match k {
            0..=1 => launch(PackSingle, &mut [state_ptr, p_ptr, layout_ptr, dims])?,
            2..=4 => launch(PackSmall, &mut [state_ptr, p_ptr, layout_ptr, dims])?,
            _ => launch(
                PackAndPhaseOne,
                &mut [state_ptr, p_ptr, layout_ptr, dims, io_ptr],
            )?,
        }
        launch(Forward, &mut [state_ptr, io_ptr, dims])?;
        launch(
            UnpackForward,
            &mut [y_ptr, mask_ptr, io_ptr, p_ptr, layout_ptr, dims, state_ptr],
        )?;
    }
    Ok(())
}

#[pymodule]
mod _native {
    use super::*;
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[pyfunction]
    fn cuda_capture_info(py: Python<'_>) -> PyResult<Option<u64>> {
        let cuda = py.import(pyo3::intern!(py, "torch.cuda"))?;
        let initialized: bool = cuda
            .call_method0(pyo3::intern!(py, "is_initialized"))?
            .extract()?;
        if !initialized {
            return Ok(None);
        }
        let stream_handle: usize = cuda
            .call_method0(pyo3::intern!(py, "current_stream"))?
            .getattr(pyo3::intern!(py, "cuda_stream"))?
            .extract()?;
        let (capturing, capture_id) =
            unsafe { gpu::stream_capture_info(stream_handle as *mut std::ffi::c_void) }
                .map_err(|e| PyRuntimeError::new_err(device_error(e)))?;
        Ok(capturing.then_some(capture_id))
    }
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn cuda_launch(
        py: Python<'_>,
        backward: bool,
        dims: (u32, u32, u32, u32, u32),
        state: &Bound<'_, PyAny>,
        io: &Bound<'_, PyAny>,
        p: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        mask: &Bound<'_, PyAny>,
        layout: &Bound<'_, PyAny>,
    ) -> PyResult<Option<u64>> {
        use pyo3::exceptions::PyTypeError;
        use std::ffi::c_void;

        let (batch, n, m, fixed, k) = dims;
        if !(1..=65536).contains(&batch)
            || !(2..=1024).contains(&n)
            || m > 8192
            || fixed > n
            || k > m
            || k * (n - 1) < m
            || fixed + 4 * m == 0
        {
            return Err(PyValueError::new_err("invalid CUDA dimensions"));
        }
        let stride = 2 + 12 * n + 8 * m;
        let width = if backward {
            1 + 3 * n + 4 * m
        } else {
            k.max(n + 4)
        };
        let lanes = |size: u32| u64::from(batch) * u64::from(size);
        if lanes(stride + 1 + 3 * n + 4 * m) > 1 << 26 {
            return Err(PyValueError::new_err("CUDA allocation limit exceeded"));
        }
        let sizes = [
            lanes(stride),
            lanes(width),
            lanes(fixed + 4 * m),
            lanes(2 * n),
            lanes(1),
            u64::from(3 + 5 * n + m),
        ];
        let torch = py.import(pyo3::intern!(py, "torch"))?;
        let tensor_type = torch.getattr(pyo3::intern!(py, "Tensor"))?;
        let f32_dtype = torch.getattr(pyo3::intern!(py, "float32"))?;
        let bool_dtype = torch.getattr(pyo3::intern!(py, "bool"))?;
        let strided = torch.getattr(pyo3::intern!(py, "strided"))?;
        let tensors = [state, io, p, y, mask, layout];
        let mut addresses = [0_usize; 6];
        let mut device_index: Option<i32> = None;
        for (i, (&tensor, expected)) in tensors.iter().zip(sizes).enumerate() {
            if !tensor.get_type().is(&tensor_type) {
                return Err(PyTypeError::new_err(format!(
                    "CUDA buffer {i} must be an exact torch.Tensor"
                )));
            }
            if !tensor
                .getattr(pyo3::intern!(py, "is_cuda"))?
                .extract::<bool>()?
            {
                return Err(PyTypeError::new_err(format!(
                    "CUDA buffer {i} must be a CUDA tensor"
                )));
            }
            if !tensor.getattr(pyo3::intern!(py, "layout"))?.eq(&strided)? {
                return Err(PyTypeError::new_err(format!(
                    "CUDA buffer {i} must have strided layout"
                )));
            }
            let expected_dtype = if i == 4 { &bool_dtype } else { &f32_dtype };
            if !tensor
                .getattr(pyo3::intern!(py, "dtype"))?
                .eq(expected_dtype)?
            {
                return Err(PyTypeError::new_err(format!(
                    "CUDA buffer {i} has wrong dtype"
                )));
            }
            let index: i32 = tensor
                .getattr(pyo3::intern!(py, "device"))?
                .getattr(pyo3::intern!(py, "index"))?
                .extract()?;
            if let Some(target) = device_index {
                if index != target {
                    return Err(PyValueError::new_err(format!(
                        "CUDA buffer {i} must reside on cuda:{target}"
                    )));
                }
            } else {
                device_index = Some(index);
            }
            if !tensor_type
                .call_method1(pyo3::intern!(py, "is_contiguous"), (tensor,))?
                .extract::<bool>()?
            {
                return Err(PyValueError::new_err(format!(
                    "CUDA buffer {i} must be contiguous"
                )));
            }
            if tensor_type
                .call_method1(pyo3::intern!(py, "is_neg"), (tensor,))?
                .extract::<bool>()?
                || tensor_type
                    .call_method1(pyo3::intern!(py, "is_conj"), (tensor,))?
                    .extract::<bool>()?
            {
                return Err(PyValueError::new_err(format!(
                    "CUDA buffer {i} must not be negated or conjugated"
                )));
            }
            let count: u64 = tensor_type
                .call_method1(pyo3::intern!(py, "numel"), (tensor,))?
                .extract()?;
            if count != expected {
                return Err(PyValueError::new_err(format!(
                    "CUDA buffer {i} must have {expected} elements"
                )));
            }
            let ptr: usize = tensor_type
                .call_method1(pyo3::intern!(py, "data_ptr"), (tensor,))?
                .extract()?;
            let alignment = if i == 4 { 1 } else { 4 };
            if ptr == 0 || ptr % alignment != 0 {
                return Err(PyValueError::new_err(format!(
                    "CUDA buffer {i} has invalid pointer"
                )));
            }
            addresses[i] = ptr;
        }
        let target_device = device_index.unwrap();
        let cuda = py.import(pyo3::intern!(py, "torch.cuda"))?;
        let current: i32 = cuda
            .call_method0(pyo3::intern!(py, "current_device"))?
            .extract()?;
        if current != target_device {
            return Err(PyValueError::new_err("wrong current CUDA device"));
        }
        let stream = cuda.call_method1(pyo3::intern!(py, "current_stream"), (target_device,))?;
        let stream_handle: usize = stream
            .getattr(pyo3::intern!(py, "cuda_stream"))?
            .extract()?;
        let (capturing, capture_id) =
            unsafe { gpu::stream_capture_info(stream_handle as *mut c_void) }
                .map_err(|e| PyRuntimeError::new_err(device_error(e)))?;
        let engine = gpu::Cuda::new().map_err(|e| PyRuntimeError::new_err(device_error(e)))?;
        launch_device(
            &engine,
            stream_handle as *mut c_void,
            if backward { 2 } else { 0 },
            [batch, n, stride, width],
            k,
            addresses,
        )
        .map_err(|e| PyRuntimeError::new_err(device_error(e)))?;
        if capturing {
            Ok(Some(capture_id))
        } else {
            tensor_type.call_method1(pyo3::intern!(py, "record_stream"), (layout, stream))?;
            Ok(None)
        }
    }
    #[pyfunction]
    fn has_cuda() -> bool {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            gpu::has_cuda()
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            false
        }
    }
    #[pyfunction]
    fn load_nvrtc(path: &std::ffi::CStr) -> bool {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            gpu::load_nvrtc(path)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = path;
            false
        }
    }
    #[pyfunction]
    fn metal_source() -> &'static str {
        include_str!("../../src/metal/solver.metal")
    }
    #[pyfunction]
    fn has_metal() -> bool {
        cfg!(all(feature = "metal", target_os = "macos"))
    }
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        py: Python<'_>,
        nodes: Vec<f64>,
        kinds: Vec<u8>,
        rows: Vec<(usize, bool)>,
        params: Vec<Vec<f64>>,
        options: (f64, f64, usize),
        backend: u8,
        target: Option<f64>,
        scale_mu: bool,
    ) -> PyResult<(Vec<Lane>, Prepared)> {
        let l = Layout::new(nodes, kinds, rows).map_err(PyValueError::new_err)?;
        if params.is_empty() || params.iter().any(|p| p.len() != l.inputs()) {
            return Err(PyValueError::new_err("invalid batch layout"));
        }
        if backend != 0 && (options.1 != 1e-9 || options.2 != 100) {
            return Err(PyValueError::new_err("GPU uses fixed solver settings"));
        }
        let op = Options {
            mu: options.0,
            tolerance: options.1,
            max_iterations: options.2,
        };

        if (scale_mu && target.is_none())
            || target.is_some_and(|t| !t.is_finite() || t <= 0. || (scale_mu && !t.is_normal()))
        {
            return Err(PyValueError::new_err("invalid solve budget"));
        }
        py.detach(|| Prepared::compute(l, &params, op, backend, target, scale_mu))
            .map_err(PyRuntimeError::new_err)
    }

    #[pyfunction]
    fn ffi_handler(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                pyo3::ffi::PyCapsule_New(ffi::handler as *mut _, std::ptr::null(), None),
            )
        }
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[pyfunction]
    fn ffi_cuda_handler(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                pyo3::ffi::PyCapsule_New(ffi::cuda_handler as *mut _, std::ptr::null(), None),
            )
        }
    }

    #[pyfunction]
    fn clear_jax_cache() {
        ffi::clear_cache();
    }

    #[pyfunction]
    fn stats() -> BTreeMap<&'static str, usize> {
        BTreeMap::from([
            ("live", LIVE.load(Relaxed)),
            ("cpu_solves", CPU_SOLVES.load(Relaxed)),
            ("cpu_linearizations", CPU_LINEARIZATIONS.load(Relaxed)),
            ("cuda_inits", cuda_inits()),
            ("cuda_solves", CUDA_SOLVES.load(Relaxed)),
            ("cuda_products", CUDA_PRODUCTS.load(Relaxed)),
            ("metal_inits", METAL_INITS.load(Relaxed)),
            ("metal_solves", METAL_SOLVES.load(Relaxed)),
            ("metal_products", METAL_PRODUCTS.load(Relaxed)),
        ])
    }
}
