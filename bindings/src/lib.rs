mod cone;
mod ffi;
mod jerk;
mod jerk_continuous;
mod validation;

use chronopath::cuda_limits::{BUDGET, Mode, Shape};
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
    quadratic: bool,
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
            quadratic: false,
        })
    }
    fn inputs(&self) -> usize {
        self.base_inputs()
            + if self.quadratic {
                1 + 5 * (self.nodes.len() - 1)
            } else {
                0
            }
    }
    fn base_inputs(&self) -> usize {
        self.moving.len() + 4 * self.rows.len()
    }
    fn cost(&self, p: &[f64]) -> Option<chronopath::barrier::QuadraticCost> {
        self.quadratic.then(|| {
            let c = &p[self.base_inputs()..];
            chronopath::barrier::QuadraticCost {
                time_weight: c[0],
                stages: c[1..]
                    .chunks_exact(5)
                    .map(|row| row.try_into().unwrap())
                    .collect(),
            }
        })
    }

    fn build(&self, p: &[f64]) -> Result<Grid, chronopath::Error> {
        if self.cost(p).is_some_and(|c| !c.valid(self.nodes.len() - 1)) {
            return Err(chronopath::Error::InvalidInput);
        }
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
        for (&(i, right), r) in self
            .rows
            .iter()
            .zip(p[self.moving.len()..self.base_inputs()].chunks_exact(4))
        {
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
        let rows = d[self.moving.len()..self.base_inputs()]
            .chunks_exact(4)
            .map(|row| row.try_into().unwrap())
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
    fn pull_cost(&self, (p, c): (Parameters, chronopath::barrier::QuadraticCost)) -> Vec<f64> {
        let mut v = self.pull(p);
        v.push(c.time_weight);
        v.extend(c.stages.into_iter().flatten());
        v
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
        if self.quadratic {
            diag.insert("objective".into(), p.objective);
        }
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
            l.jvp_with_cost(&self.tangent(arg), self.cost(arg).as_ref())
                .map(flat)
        } else if self.quadratic {
            l.vjp_with_cost(&self.loss(arg)).map(|p| self.pull_cost(p))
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
                if matches!(backend, 2 | 3) && !cfg!(all(feature = "cuda", target_os = "linux")) {
                    return Err("CUDA not compiled".into());
                }
                if backend > 3 {
                    return Err("unknown backend".into());
                }
                #[cfg(any(
                    all(feature = "metal", target_os = "macos"),
                    all(feature = "cuda", target_os = "linux")
                ))]
                {
                    device(&l, grids, params, op.mu, target, scale_mu, backend == 3)?
                }
                #[cfg(not(any(
                    all(feature = "metal", target_os = "macos"),
                    all(feature = "cuda", target_os = "linux")
                )))]
                return Err("GPU not compiled".into());
            } else {
                let (lanes, states) = grids
                    .into_iter()
                    .zip(params)
                    .map(|(grid, p)| {
                        let result = grid.map_err(failed).and_then(|g| {
                            let mut options = op;
                            let cost = l.cost(p);
                            if let Some(t) = target.filter(|_| {
                                scale_mu && cost.as_ref().is_none_or(|c| c.is_minimum_time())
                            }) {
                                options.mu = g.budget_mu(t).map_err(failed)?;
                            }
                            CPU_SOLVES.fetch_add(1, Relaxed);
                            Ok(g.prepare_with_cost(options, cost))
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
        let results: Vec<Lane> = match &self.state {
            State::Cpu(lanes) => lanes
                .iter()
                .zip(args)
                .map(|(lane, arg)| match lane {
                    Ok(cpu) => l.product(cpu, mode, arg),
                    Err(e) => e.clone(),
                })
                .collect(),
            #[cfg(any(
                all(feature = "metal", target_os = "macos"),
                all(feature = "cuda", target_os = "linux")
            ))]
            State::Device(device) => device.product(l, mode, args)?,
        };
        Ok(results)
    }
}

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", target_os = "linux")
))]
enum Retained {
    Single(gpu::OwnedBatch),
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    Double(gpu::OwnedBatchF64),
}

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", target_os = "linux")
))]
impl Retained {
    fn results(&self) -> &[Result<gpu::Forward, gpu::Error>] {
        match self {
            Self::Single(b) => b.results(),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Double(b) => b.results(),
        }
    }
    fn profile(&self, i: usize) -> Option<&gpu::Forward> {
        match self {
            Self::Single(b) => b.profile(i),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Double(b) => b.results()[i].as_ref().ok(),
        }
    }
    fn diagnostics(&self, i: usize) -> BTreeMap<String, f64> {
        let p = self.profile(i).unwrap();
        let device_mu = match self {
            Self::Single(_) => f64::from(p.mu as f32),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Double(_) => p.mu,
        };
        BTreeMap::from([
            ("iterations".into(), p.iterations as f64),
            ("mu_used".into(), p.mu),
            ("device_mu".into(), device_mu),
            ("scaled_residual".into(), p.residual),
            ("device_residual".into(), p.device_residual),
        ])
    }
}

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", target_os = "linux")
))]
struct DeviceBatch {
    batch: Option<Retained>,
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
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        l.check_host(
            matches!(batch, Retained::Double(_)),
            valid.len(),
            if mode == 1 { Mode::Jvp } else { Mode::Vjp },
        )?;
        GPU_PRODUCTS.fetch_add(1, Relaxed);
        let products = if mode == 1 {
            let d = valid
                .iter()
                .map(|&i| l.tangent(&args[i]))
                .collect::<Vec<_>>();
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            let costs = l.quadratic.then(|| {
                valid
                    .iter()
                    .map(|&i| l.cost(&args[i]).unwrap())
                    .collect::<Vec<_>>()
            });
            match batch {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                Retained::Single(b) => b.jvp(&d),
                #[cfg(all(feature = "cuda", target_os = "linux"))]
                Retained::Single(b) => b.jvp_with_cost(&d, costs.as_deref()),
                #[cfg(all(feature = "cuda", target_os = "linux"))]
                Retained::Double(b) => b.jvp_with_cost(&d, costs.as_deref()),
            }
            .map_err(device_error)?
            .results
            .into_iter()
            .map(|r| r.map(flat))
            .collect::<Vec<_>>()
        } else {
            let w = valid.iter().map(|&i| l.loss(&args[i])).collect::<Vec<_>>();
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            let custom = if l.quadratic {
                let result = match batch {
                    Retained::Single(b) => b.vjp_with_cost(&w),
                    Retained::Double(b) => b.vjp_with_cost(&w),
                }
                .map_err(device_error)?;
                Some(
                    result
                        .results
                        .into_iter()
                        .map(|r| r.map(|p| l.pull_cost(p)))
                        .collect(),
                )
            } else {
                None
            };
            #[cfg(all(feature = "metal", target_os = "macos"))]
            let custom = None;
            if let Some(v) = custom {
                v
            } else {
                match batch {
                    Retained::Single(b) => b.vjp(&w),
                    #[cfg(all(feature = "cuda", target_os = "linux"))]
                    Retained::Double(b) => b.vjp_f64(&w),
                }
                .map_err(device_error)?
                .results
                .into_iter()
                .map(|r| r.map(|p| l.pull(p)))
                .collect()
            }
        };
        for (k, (result, &i)) in products.into_iter().zip(valid).enumerate() {
            out[i] = match result {
                Ok(v) => ("Ok".into(), v, batch.diagnostics(k), "Unrequested".into()),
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
fn device(
    l: &Layout,
    grids: Vec<Result<Grid, chronopath::Error>>,
    _params: &[Vec<f64>],
    mu: f64,
    target: Option<f64>,
    scale_mu: bool,
    double: bool,
) -> Result<(Vec<Lane>, State), String> {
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
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    l.check_host(double, valid.len(), Mode::Forward)?;
    GPU_SOLVES.fetch_add(1, Relaxed);
    let mus = if let Some(t) = target.filter(|_| scale_mu) {
        inputs
            .iter()
            .zip(valid)
            .map(|(g, &i)| {
                if l.cost(&_params[i]).is_some_and(|c| !c.is_minimum_time()) {
                    mu
                } else {
                    g.budget_mu(t).unwrap_or(0.)
                }
            })
            .collect()
    } else {
        vec![mu; inputs.len()]
    };
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let batch = {
        debug_assert!(!double);
        use gpu::Metal;
        use std::sync::Mutex;
        static ENGINE: Mutex<Option<Metal>> = Mutex::new(None);
        let mut guard = ENGINE.lock().map_err(|_| "Metal init poisoned")?;
        if guard.is_none() {
            *guard = Some(Metal::new().map_err(device_error)?);
            METAL_INITS.fetch_add(1, Relaxed);
        }
        let engine = guard.as_ref().unwrap().clone();
        drop(guard);
        Retained::Single(engine.solve(&inputs, &mus).map_err(device_error)?)
    };
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    let costs = l.quadratic.then(|| {
        valid
            .iter()
            .map(|&i| l.cost(&_params[i]).unwrap())
            .collect::<Vec<_>>()
    });
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    let batch = if double {
        Retained::Double(
            gpu::CudaF64::new()
                .map_err(device_error)?
                .solve_with_cost(&inputs, &mus, costs.as_deref())
                .map_err(device_error)?,
        )
    } else {
        Retained::Single(
            gpu::Cuda::new()
                .map_err(device_error)?
                .solve_with_cost(&inputs, &mus, costs.as_deref())
                .map_err(device_error)?,
        )
    };
    for (k, &i) in valid.iter().enumerate() {
        let Some(p) = batch.profile(k) else {
            out[i] = failed(batch.results()[k].as_ref().unwrap_err());
            continue;
        };
        let mut diag = batch.diagnostics(k);
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if l.quadratic {
            diag.insert("objective".into(), p.objective);
        }
        let audit = target.map(|t| p.assess(&inputs[k], t));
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
const QUADRATIC_LAYOUT: u32 = 1 << 16;

fn cuda_mode(mode: u32) -> Result<Mode, &'static str> {
    match mode {
        0 => Ok(Mode::Forward),
        1 => Ok(Mode::Jvp),
        2 => Ok(Mode::Vjp),
        3 => Ok(Mode::PhaseOne),
        _ => Err("invalid CUDA mode"),
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
impl Layout {
    fn check_host(&self, double: bool, batch: usize, mode: Mode) -> Result<(), String> {
        let mut shape = Shape {
            double,
            quadratic: self.quadratic,
            ..Shape::host(batch, self.nodes.len(), self.rows.len(), mode)
        };
        let mut count = 0;
        for (j, &(i, _)) in self.rows.iter().enumerate() {
            if j == 0 || self.rows[j - 1].0 != i {
                count = 0;
            }
            count += 1;
            if count > shape.peak {
                shape.peak = count;
                shape.stage = Some(i);
            }
            if !double && mode == Mode::Jvp {
                let span = 2. * (self.nodes[i + 1] - self.nodes[i]);
                if span != f64::from(span as f32) {
                    shape.span_scratch = 2 * (j + 1);
                }
            }
        }
        let checks = shape.checks();
        if checks.is_empty() {
            Ok(())
        } else {
            Err(shape.diagnostic(&checks))
        }
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn cuda_sizes(
    double: bool,
    mode: u32,
    [batch, n, m, fixed, k]: [usize; 5],
    quadratic: bool,
) -> Result<[u32; 3], String> {
    let shape = Shape {
        double,
        tensor: true,
        fixed,
        peak: k,
        quadratic,
        ..Shape::host(batch, n, m, cuda_mode(mode)?)
    };
    let checks = shape.checks();
    if !checks.is_empty() {
        return Err(shape.diagnostic(&checks));
    }
    let w = shape.workspace();
    Ok([
        w.stride as u32,
        w.width as u32,
        (3 + if double { 3 * n } else { 5 * n } + m) as u32,
    ])
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
enum Engine {
    Single(gpu::Cuda),
    Double(gpu::CudaF64),
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
impl Engine {
    unsafe fn copy(
        &self,
        dst: usize,
        src: usize,
        count: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), gpu::Error> {
        unsafe {
            match self {
                Self::Single(e) => e.copy_async(dst, src, count * 4, stream),
                Self::Double(e) => e.copy_async(dst, src, count * 8, stream),
            }
        }
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn launch_device(
    engine: &Engine,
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
    let launch = |kernel, args: &mut [*mut c_void]| unsafe {
        match engine {
            Engine::Single(e) => e.launch(kernel, batch, stream, args),
            Engine::Double(e) => e.launch(kernel, batch, stream, args),
        }
    };
    if mode == 1 && matches!(engine, Engine::Double(_)) {
        launch(Products, &mut [state_ptr, io_ptr, dims])?;
    } else if mode == 1 {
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
    #[pyfunction]
    fn cuda_limits(
        py: Python<'_>,
        double: bool,
        tensor: bool,
        mode: u32,
        dims: [usize; 6],
        quadratic: bool,
        stage: Option<usize>,
    ) -> PyResult<Bound<'_, pyo3::types::PyDict>> {
        let [batch, n, m, fixed, peak, span_scratch] = dims;
        let mode = cuda_mode(mode).map_err(PyValueError::new_err)?;
        let shape = Shape {
            double,
            tensor,
            fixed,
            peak,
            quadratic,
            stage,
            span_scratch,
            ..Shape::host(batch, n, m, mode)
        };
        let w = shape.workspace();
        let checks = shape.checks();
        let result = pyo3::types::PyDict::new(py);
        result.set_item("max_supported_rows", shape.ceiling())?;
        result.set_item("max_rows_for_batch", shape.max_rows_for_batch())?;
        result.set_item("max_batch", shape.max_batch())?;
        result.set_item("stage_cap", shape.stage_cap())?;
        result.set_item("stride", w.stride)?;
        result.set_item("io_words", w.width)?;
        result.set_item("budget_bytes", BUDGET)?;
        result.set_item("budget_words", w.budget_words)?;
        result.set_item("limiting_checks", &checks)?;
        if !checks.is_empty() {
            result.set_item("error", shape.diagnostic(&checks))?;
        }
        Ok(result)
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[pymodule_export]
    use super::ffi::jerk::jerk_cuda_launch;
    #[pymodule_export]
    use super::ffi::smooth::chronopath_smooth_v2;
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[pymodule_export]
    use super::ffi::smooth::{
        smooth_v2_cuda_forward_raw, smooth_v2_cuda_products_raw, smooth_v2_forward_scratch_bytes,
        smooth_v2_products_scratch_bytes,
    };
    #[pymodule_export]
    use super::jerk::{PreparedJerk, jerk_counts, jerk_prepare, jerk_prepare_auto};
    #[pymodule_export]
    use super::jerk_continuous::{continuous_prepare, continuous_prepare_batch};
    #[pyfunction]
    fn smooth_ffi_handler(py: Python<'_>, cuda: bool) -> PyResult<Bound<'_, PyAny>> {
        let handler = if cuda {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            {
                ffi::smooth::cuda_handler
            }
            #[cfg(not(all(feature = "cuda", target_os = "linux")))]
            {
                return Err(PyValueError::new_err("CUDA unavailable"));
            }
        } else {
            ffi::smooth::handler
        };
        unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                pyo3::ffi::PyCapsule_New(handler as *mut _, std::ptr::null(), None),
            )
        }
    }
    #[pyfunction]
    fn jerk_ffi_handler(py: Python<'_>, cuda: bool) -> PyResult<Bound<'_, PyAny>> {
        let handler = if cuda {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            {
                ffi::jerk::cuda_handler
            }
            #[cfg(not(all(feature = "cuda", target_os = "linux")))]
            {
                return Err(PyValueError::new_err("CUDA unavailable"));
            }
        } else {
            ffi::jerk::handler
        };
        unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                pyo3::ffi::PyCapsule_New(handler as *mut _, std::ptr::null(), None),
            )
        }
    }
    #[pymodule_export]
    use super::cone::{PreparedCone, cone_barrier, cone_reachability};
    #[pymodule_export]
    use super::validation::{check_stages, refine_stages};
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
    #[pyo3(signature=(backward,dims,state,io,p,y,mask,layout,*,jvp=false))]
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
        jvp: bool,
    ) -> PyResult<Option<u64>> {
        use pyo3::exceptions::PyTypeError;
        use std::ffi::c_void;

        if backward && jvp {
            return Err(PyValueError::new_err("conflicting CUDA product modes"));
        }
        let (batch, n, m, fixed, k) = dims;
        let quadratic = k & QUADRATIC_LAYOUT != 0;
        let k = k & !QUADRATIC_LAYOUT;
        let torch = py.import(pyo3::intern!(py, "torch"))?;
        let tensor_type = torch.getattr(pyo3::intern!(py, "Tensor"))?;
        let tensors = [state, io, p, y, mask, layout];
        for (i, tensor) in tensors.iter().enumerate() {
            if !tensor.get_type().is(&tensor_type) {
                return Err(PyTypeError::new_err(format!(
                    "CUDA buffer {i} must be an exact torch.Tensor"
                )));
            }
        }
        let dtype = p.getattr(pyo3::intern!(py, "dtype"))?;
        let double = dtype.is(&torch.getattr(pyo3::intern!(py, "float64"))?);
        if !double && !dtype.is(&torch.getattr(pyo3::intern!(py, "float32"))?) {
            return Err(PyTypeError::new_err("expected float32 or float64"));
        }
        let bool_dtype = torch.getattr(pyo3::intern!(py, "bool"))?;
        for (i, tensor) in tensors.iter().enumerate() {
            if !tensor.getattr(pyo3::intern!(py, "dtype"))?.is(if i == 4 {
                &bool_dtype
            } else {
                &dtype
            }) {
                return Err(PyTypeError::new_err(format!(
                    "CUDA buffer {i} has wrong dtype"
                )));
            }
        }
        let mode = if jvp {
            1
        } else if backward {
            2
        } else {
            0
        };
        let [stride, width, layout_size] = cuda_sizes(
            double,
            mode,
            [batch, n, m, fixed, k].map(|x| x as usize),
            quadratic,
        )
        .map_err(PyValueError::new_err)?;
        let lanes = |size: u32| u64::from(batch) * u64::from(size);
        let sizes = [
            lanes(stride),
            lanes(width),
            lanes(fixed + 4 * m + if quadratic { 1 + 5 * (n - 1) } else { 0 }),
            lanes(2 * n),
            lanes(1),
            u64::from(layout_size),
        ];
        let strided = torch.getattr(pyo3::intern!(py, "strided"))?;
        let mut addresses = [0_usize; 6];
        let mut device_index: Option<i32> = None;
        for (i, (&tensor, expected)) in tensors.iter().zip(sizes).enumerate() {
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
            let alignment = if i == 4 {
                1
            } else if double {
                8
            } else {
                4
            };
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
        let engine = if double {
            gpu::CudaF64::new().map(Engine::Double)
        } else {
            gpu::Cuda::new().map(Engine::Single)
        }
        .map_err(|e| PyRuntimeError::new_err(device_error(e)))?;
        launch_device(
            &engine,
            stream_handle as *mut c_void,
            mode,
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
    use chronopath::reachability::{Chain, Interval, Reachability};
    use pyo3::{buffer::PyBuffer, types::PyByteArray};

    type Flags = (String, bool, bool, usize, Option<usize>, usize);

    #[pyfunction]
    fn packed_reachability<'py>(
        py: Python<'py>,
        nodes: PyBuffer<f64>,
        rows: PyBuffer<f64>,
        start: [f64; 2],
        end: [f64; 2],
    ) -> PyResult<(Bound<'py, PyByteArray>, Vec<Flags>)> {
        let &[batch, n, m, 4] = rows.shape() else {
            return Err(PyValueError::new_err("expected (batch,nodes,rows,4)"));
        };
        if batch == 0
            || n < 2
            || m == 0
            || nodes.shape() != [n]
            || !nodes.is_c_contiguous()
            || !rows.is_c_contiguous()
        {
            return Err(PyValueError::new_err(
                "expected contiguous grid and nonempty row batch",
            ));
        }
        let invalid = |e| PyValueError::new_err(format!("reachability input: {e:?}"));
        let start = Interval::new(start[0], start[1]).map_err(invalid)?;
        let end = Interval::new(end[0], end[1]).map_err(invalid)?;
        let grid = nodes.to_vec(py)?;
        let spans: Vec<_> = grid.windows(2).map(|w| 2. * (w[1] - w[0])).collect();
        let data = rows.to_vec(py)?;
        let results = py
            .detach(|| {
                let run = |part: &[f64]| {
                    let mut chain = Chain::default();
                    part.chunks_exact(n * m * 4)
                        .map(|lane| chain.packed(&spans, lane, m, start, end))
                        .collect::<Result<Vec<Reachability>, _>>()
                };
                #[cfg(not(target_arch = "wasm32"))]
                if batch >= 8 && batch * n >= 256 {
                    let workers = std::thread::available_parallelism()
                        .map_or(1, usize::from)
                        .min(8);
                    if workers > 1 {
                        return std::thread::scope(|scope| {
                            let tasks: Vec<_> = data
                                .chunks(batch.div_ceil(workers) * n * m * 4)
                                .map(|part| scope.spawn(move || run(part)))
                                .collect();
                            let mut out = Vec::with_capacity(batch);
                            for t in tasks {
                                out.extend(t.join().map_err(|_| chronopath::Error::Numerical)??)
                            }
                            Ok(out)
                        });
                    }
                }
                run(&data)
            })
            .map_err(invalid)?;
        let mut flags = Vec::with_capacity(batch);
        let buffer = PyByteArray::new_with(py, batch * n * 64, |bytes| {
            for (out, r) in bytes.chunks_exact_mut(n * 64).zip(results) {
                flags.push((
                    format!("{:?}", r.status),
                    r.active_ties,
                    r.monotone_successor,
                    r.unresolved_predicates,
                    r.greedy_stop_stage,
                    r.x.len(),
                ));
                let mut slots = out.chunks_exact_mut(8);
                for v in
                    r.x.iter()
                        .chain(&r.u)
                        .copied()
                        .chain(r.seconds)
                        .chain(std::iter::repeat(f64::NAN))
                        .take(n * 2)
                {
                    slots.next().unwrap().copy_from_slice(&v.to_ne_bytes());
                }
                for pair in r
                    .feasible
                    .into_iter()
                    .chain(r.controllable)
                    .chain(r.reachable)
                {
                    for v in pair.map_or([f64::NAN; 2], |p| [p.lo, p.hi]) {
                        slots.next().unwrap().copy_from_slice(&v.to_ne_bytes());
                    }
                }
            }
            Ok(())
        })?;
        Ok((buffer, flags))
    }

    #[pyfunction]
    fn packed_duration<'py>(
        py: Python<'py>,
        nodes: Vec<f64>,
        rows: PyBuffer<f64>,
        bounds: [[f64; 2]; 2],
        target: f64,
        saturate: bool,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let &[n, m, 4] = rows.shape() else {
            return Err(PyValueError::new_err("expected (nodes,rows,4)"));
        };
        if n != nodes.len() || m == 0 || !rows.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "expected contiguous rows for each node",
            ));
        }
        let data = rows.to_vec(py)?;
        let invalid = |e| PyValueError::new_err(format!("duration input: {e:?}"));
        let [start, end] = bounds;
        let s = Interval::new(start[0], start[1]).map_err(invalid)?;
        let e = Interval::new(end[0], end[1]).map_err(invalid)?;
        let result = py
            .detach(|| {
                let grid = match chronopath::grid::ReachGrid::from_packed(&nodes, &data, m) {
                    Ok(grid) => grid,
                    Err(chronopath::Error::Numerical) => {
                        return Ok(chronopath::duration::DurationResult::default());
                    }
                    Err(e) => return Err(e),
                };
                let result = chronopath::duration::solve_duration(&grid, s, e, target);
                Ok(if saturate {
                    result.saturate(&grid)
                } else {
                    result
                })
            })
            .map_err(invalid)?;
        duration_dict(py, result)
    }
    fn duration_dict(
        py: Python<'_>,
        r: chronopath::duration::DurationResult,
    ) -> PyResult<Bound<'_, pyo3::types::PyDict>> {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("status", format!("{:?}", r.status))?;
        d.set_item("x", r.x)?;
        d.set_item("u", r.u)?;
        d.set_item("seconds", r.seconds)?;
        d.set_item("alpha", r.alpha)?;
        d.set_item("t_min", r.t_min)?;
        d.set_item("t_max", r.t_max)?;
        d.set_item("dwell_limit", r.dwell_limit)?;
        d.set_item("d_alpha_dt", r.d_alpha_dt)?;
        d.set_item("dx_dt", r.dx_dt)?;
        d.set_item("du_dt", r.du_dt)?;
        d.set_item("stage_diff", r.stage_diff)?;
        d.set_item("escalated", r.escalated)?;
        d.set_item("fast", r.fast)?;
        d.set_item("slow", r.slow)?;
        Ok(d)
    }
    type ReachLane = (Vec<Vec<[f64; 4]>>, [f64; 2], [f64; 2]);

    type ReachProblem = (
        chronopath::grid::ReachGrid,
        chronopath::reachability::Interval,
        chronopath::reachability::Interval,
    );
    fn reach_problems(nodes: &[f64], lanes: Vec<ReachLane>) -> PyResult<Vec<ReachProblem>> {
        use chronopath::{grid::ReachGrid, reachability::Interval};

        let invalid = |e| PyValueError::new_err(format!("reachability input: {e:?}"));
        if lanes.is_empty() {
            return Err(PyValueError::new_err("empty reachability batch"));
        }
        let mut problems = Vec::with_capacity(lanes.len());
        for (rows, [sl, sh], [el, eh]) in lanes {
            if rows.len() != nodes.len() {
                return Err(PyValueError::new_err("expected one row list per node"));
            }
            let grid = ReachGrid::from_rows(nodes, rows).map_err(invalid)?;
            problems.push((
                grid,
                Interval::new(sl, sh).map_err(invalid)?,
                Interval::new(el, eh).map_err(invalid)?,
            ));
        }
        Ok(problems)
    }

    #[pyfunction]
    #[pyo3(signature=(nodes,lanes,targets,backend="cpu",saturate=false))]
    fn duration<'py>(
        py: Python<'py>,
        nodes: Vec<f64>,
        lanes: Vec<ReachLane>,
        targets: Vec<f64>,
        backend: &str,
        saturate: bool,
    ) -> PyResult<Vec<Bound<'py, pyo3::types::PyDict>>> {
        let problems = reach_problems(&nodes, lanes)?;
        if targets.len() != problems.len() {
            return Err(PyValueError::new_err("expected one target per lane"));
        }
        let results = py.detach(|| match backend {
            "cpu" => Ok(problems
                .iter()
                .zip(&targets)
                .map(|((g, s, e), &t)| chronopath::duration::solve_duration(g, *s, *e, t))
                .collect::<Vec<_>>()),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            "cuda64" | "cuda32" => {
                let precision = if backend == "cuda64" {
                    gpu::ReachPrecision::F64
                } else {
                    gpu::ReachPrecision::F32
                };
                gpu::DurationCuda::new(precision)
                    .and_then(|gpu| gpu.solve(&problems, &targets))
                    .map(|b| b.results)
                    .map_err(|e| PyRuntimeError::new_err(format!("CUDA duration: {e:?}")))
            }
            _ => Err(PyValueError::new_err(
                "unknown or unavailable duration backend",
            )),
        })?;
        results
            .into_iter()
            .zip(&problems)
            .map(|(r, (grid, _, _))| {
                let r = if saturate { r.saturate(grid) } else { r };
                duration_dict(py, r)
            })
            .collect()
    }

    #[pyfunction]
    #[pyo3(signature=(nodes, lanes, backend="cpu"))]
    fn reachability<'py>(
        py: Python<'py>,
        nodes: Vec<f64>,
        lanes: Vec<ReachLane>,
        backend: &str,
    ) -> PyResult<Vec<Bound<'py, pyo3::types::PyDict>>> {
        use pyo3::types::PyDict;
        let problems = reach_problems(&nodes, lanes)?;
        let results = py.detach(|| match backend {
            "cpu" => problems
                .iter()
                .map(|(grid, start, end)| {
                    grid.reachability(*start, *end)
                        .map_err(|e| PyRuntimeError::new_err(format!("reachability: {e:?}")))
                })
                .collect::<PyResult<Vec<_>>>(),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            "cuda64" | "cuda32" => {
                let precision = if backend == "cuda64" {
                    gpu::ReachPrecision::F64
                } else {
                    gpu::ReachPrecision::F32
                };
                gpu::ReachCuda::new(precision)
                    .and_then(|gpu| gpu.solve(&problems))
                    .map(|batch| batch.results)
                    .map_err(|e| PyRuntimeError::new_err(format!("CUDA reachability: {e:?}")))
            }
            _ => Err(PyValueError::new_err(
                "unknown or unavailable reachability backend",
            )),
        })?;
        results
            .into_iter()
            .map(|r| {
                let d = PyDict::new(py);
                for (key, sets) in [
                    ("feasible", r.feasible),
                    ("controllable", r.controllable),
                    ("reachable", r.reachable),
                ] {
                    d.set_item(
                        key,
                        sets.into_iter()
                            .map(|s| s.map(|v| (v.lo, v.hi)))
                            .collect::<Vec<_>>(),
                    )?;
                }
                d.set_item("status", format!("{:?}", r.status))?;
                d.set_item("greedy_stop_stage", r.greedy_stop_stage)?;
                d.set_item("unresolved_predicates", r.unresolved_predicates)?;
                d.set_item("active_ties", r.active_ties)?;
                d.set_item("monotone_successor", r.monotone_successor)?;
                d.set_item("x", r.x)?;
                d.set_item("u", r.u)?;
                d.set_item("seconds", r.seconds)?;
                Ok(d)
            })
            .collect()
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
        let mut l = Layout::new(nodes, kinds, rows).map_err(PyValueError::new_err)?;
        l.quadratic = matches!(backend, 4 | 6 | 7);

        let backend = if l.quadratic { backend - 4 } else { backend };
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
