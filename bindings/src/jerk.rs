use chronopath::jerk::{
    AUTO_DIAGNOSTICS, AutoSolution, Batch, Inputs, Layout, Model, Options, Spec,
};
use pyo3::{
    buffer::PyBuffer,
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyByteArray, PyFloat, PyInt, PyMemoryView},
};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub(crate) static CPU: AtomicUsize = AtomicUsize::new(0);
pub(crate) static CUDA: AtomicUsize = AtomicUsize::new(0);

#[pyfunction]
pub fn jerk_counts() -> (usize, usize) {
    (CPU.load(Relaxed), CUDA.load(Relaxed))
}

pub(crate) fn options(
    model: usize,
    mu: f64,
    fraction: f64,
    beta: f64,
) -> Result<Options, &'static str> {
    Ok(Options {
        model: match model {
            0 => Model::A,
            1 => Model::B,
            2 => Model::CThenB,
            _ => return Err("invalid jerk model"),
        },
        mu,
        fraction,
        beta,
        tolerance: None,
    })
}

pub(crate) fn prepare(spec: &Spec, p: &[f64], c2: bool, acc: [f64; 2]) -> Result<Batch, String> {
    spec.prepare_batch(&inputs(spec, p, c2, acc))
        .map_err(|e| format!("{e:?}"))
}
pub(crate) fn prepare_auto(
    spec: &Spec,
    p: &[f64],
    c2: bool,
    acc: [f64; 2],
) -> Result<Vec<AutoSolution>, String> {
    spec.prepare_auto_batch(&inputs(spec, p, c2, acc))
        .map_err(|e| format!("{e:?}"))
}
fn inputs<'a>(spec: &Spec, p: &'a [f64], c2: bool, acc: [f64; 2]) -> Vec<Inputs<'a>> {
    CPU.fetch_add(1, Relaxed);
    p.chunks_exact(spec.param_len())
        .map(|params| Inputs {
            params,
            c2,
            accelerations: acc,
        })
        .collect()
}
pub(crate) fn diagnostics(lane: &chronopath::jerk::Prepared) -> [f64; 16] {
    fields(&lane.result().diagnostics, !lane.has_sensitivities())
}
pub(crate) fn fields(d: &chronopath::jerk::Diagnostics, withheld: bool) -> [f64; 16] {
    [
        d.iterations as _,
        d.warm_iterations as _,
        d.anchors as _,
        d.inexact_anchors as _,
        d.restoration_iterations as _,
        d.shifts as _,
        d.backtracks as _,
        d.residual,
        d.scaled_residual,
        d.linear_residual,
        d.min_slack,
        d.min_pivot,
        d.condition,
        d.scaled_condition,
        d.objective,
        f64::from(withheld),
    ]
}
#[pyclass(frozen)]
pub struct PreparedJerk {
    batch: Batch,
    p: usize,
    y: usize,
}
type Bytes<'a> = Bound<'a, PyByteArray>;
type Info = (String, String, [f64; 16], Option<&'static str>);
pub(crate) fn bytes<'a>(py: Python<'a>, data: &[f64]) -> PyResult<Bytes<'a>> {
    PyByteArray::new_with(py, std::mem::size_of_val(data), |buf| {
        for (chunk, value) in buf.chunks_exact_mut(8).zip(data) {
            chunk.copy_from_slice(&value.to_ne_bytes())
        }
        Ok(())
    })
}
impl PreparedJerk {
    fn product<'a>(&self, py: Python<'a>, seed: PyBuffer<f64>, mode: u8) -> PyResult<Bytes<'a>> {
        if seed.shape()
            != [
                self.batch.lanes().len(),
                if mode == 1 { self.p } else { self.y },
            ]
            || !seed.is_c_contiguous()
        {
            return Err(PyValueError::new_err("expected contiguous seed matrix"));
        }
        let seed = seed.to_vec(py)?;
        let values = py
            .detach(|| match mode {
                1 => self.batch.jvp(&seed),
                2 => self.batch.vjp(&seed),
                _ => self.batch.batch_reduce(&seed),
            })
            .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        bytes(py, &values)
    }
}
#[pymethods]
impl PreparedJerk {
    fn result<'a>(&self, py: Python<'a>) -> PyResult<(Bytes<'a>, Vec<Info>)> {
        let mut out = vec![0.; self.y * self.batch.lanes().len()];
        let info = self
            .batch
            .lanes()
            .iter()
            .zip(out.chunks_exact_mut(self.y))
            .map(|(lane, row)| {
                let r = lane.result();
                if r.feasible() {
                    row.copy_from_slice(&r.output)
                }
                (
                    format!("{:?}", r.status),
                    r.reason.to_string(),
                    diagnostics(lane),
                    r.diagnostics.sensitivity_error,
                )
            })
            .collect();
        Ok((bytes(py, &out)?, info))
    }
    fn jvp<'a>(&self, py: Python<'a>, seed: PyBuffer<f64>) -> PyResult<Bytes<'a>> {
        self.product(py, seed, 1)
    }
    fn vjp<'a>(&self, py: Python<'a>, seed: PyBuffer<f64>) -> PyResult<Bytes<'a>> {
        self.product(py, seed, 2)
    }
    fn batch_reduce<'a>(&self, py: Python<'a>, seed: PyBuffer<f64>) -> PyResult<Bytes<'a>> {
        self.product(py, seed, 3)
    }
}

fn checked_grid(grid: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let invalid = || PyValueError::new_err("expected float64 jerk grid");
    match PyMemoryView::from(grid) {
        Ok(view) => {
            let format = view.getattr("format")?.extract::<String>()?;
            return match format.as_str() {
                "d" => view.extract(),
                "=d" | "<d" | ">d" | "@d" => grid
                    .py()
                    .import("numpy")?
                    .call_method1("asarray", (view,))?
                    .extract(),
                _ => Err(invalid()),
            };
        }
        Err(err) if err.is_instance_of::<PyTypeError>(grid.py()) => (),
        Err(err) => return Err(err),
    }
    if grid.hasattr("dtype")? && !grid.getattr("dtype")?.eq("float64")? {
        return Err(invalid());
    }
    grid.try_iter()?
        .map(|item| {
            let item = item?;
            if !item.is_exact_instance_of::<PyFloat>()
                && !item.is_exact_instance_of::<PyInt>()
                && !item
                    .getattr("dtype")
                    .map_err(|_| invalid())?
                    .eq("float64")?
            {
                return Err(invalid());
            }
            item.extract()
        })
        .collect()
}

fn parse(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    stops: Vec<usize>,
    settings: (usize, usize, f64, f64, f64),
    params: &Bound<'_, PyAny>,
    flags: u32,
) -> PyResult<(Spec, Vec<f64>)> {
    let grid = if flags == 0 {
        grid.extract::<Vec<f64>>()?
    } else {
        checked_grid(grid)?
    };
    let (d, model, mu, fraction, beta) = settings;
    let spec = Spec::with_layout(
        &grid,
        d,
        &stops,
        options(model, mu, fraction, beta).map_err(PyValueError::new_err)?,
        Layout::from_flags(flags).map_err(|e| PyValueError::new_err(format!("{e:?}")))?,
    )
    .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    let params = PyBuffer::<f64>::get(params)
        .map_err(|_| PyValueError::new_err("expected float64 jerk parameters"))?;
    let p = spec.param_len();
    if !matches!(params.shape(),[b,w] if *b>0 && *w==p) || !params.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "expected contiguous packed jerk matrix",
        ));
    }
    Ok((spec, params.to_vec(py)?))
}
#[pyfunction(signature = (grid, stops, settings, params, c2, acc, flags=0))]
#[allow(clippy::too_many_arguments)]
pub fn jerk_prepare(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    stops: Vec<usize>,
    settings: (usize, usize, f64, f64, f64),
    params: &Bound<'_, PyAny>,
    c2: bool,
    acc: [f64; 2],
    flags: u32,
) -> PyResult<PreparedJerk> {
    let (spec, data) = parse(py, grid, stops, settings, params, flags)?;
    let (p, y) = (spec.param_len(), spec.output_len());
    let batch = py
        .detach(|| prepare(&spec, &data, c2, acc))
        .map_err(PyValueError::new_err)?;
    Ok(PreparedJerk { batch, p, y })
}

#[pyclass(frozen)]
pub struct ControlJerk {
    lanes: Vec<AutoSolution>,
    width: usize,
}
type AutoInfo = (
    String,
    String,
    [f64; AUTO_DIAGNOSTICS],
    Option<&'static str>,
);
#[pymethods]
impl ControlJerk {
    fn result<'a>(&self, py: Python<'a>) -> PyResult<(Bytes<'a>, Vec<AutoInfo>)> {
        let mut out = vec![0.; self.width * self.lanes.len()];
        let info = self
            .lanes
            .iter()
            .zip(out.chunks_exact_mut(self.width))
            .map(|(r, row)| {
                if r.feasible() {
                    row.copy_from_slice(&r.output)
                }
                (
                    format!("{:?}", r.status),
                    r.reason.to_string(),
                    r.diagnostics,
                    None,
                )
            })
            .collect();
        Ok((bytes(py, &out)?, info))
    }
    fn jvp(&self, _seed: &Bound<'_, PyAny>) -> PyResult<()> {
        Err(no_products())
    }
    fn vjp(&self, _seed: &Bound<'_, PyAny>) -> PyResult<()> {
        Err(no_products())
    }
    fn batch_reduce(&self, _seed: &Bound<'_, PyAny>) -> PyResult<()> {
        Err(no_products())
    }
}
fn no_products() -> PyErr {
    PyValueError::new_err("auto is inference only; choose a positive fixed mu for derivatives")
}
#[pyfunction(signature = (grid, stops, settings, params, c2, acc, flags=0))]
#[allow(clippy::too_many_arguments)]
pub fn jerk_prepare_auto(
    py: Python<'_>,
    grid: &Bound<'_, PyAny>,
    stops: Vec<usize>,
    settings: (usize, usize, f64, f64, f64),
    params: &Bound<'_, PyAny>,
    c2: bool,
    acc: [f64; 2],
    flags: u32,
) -> PyResult<ControlJerk> {
    let (spec, data) = parse(py, grid, stops, settings, params, flags)?;
    let lanes = py
        .detach(|| prepare_auto(&spec, &data, c2, acc))
        .map_err(PyValueError::new_err)?;
    Ok(ControlJerk {
        lanes,
        width: spec.output_len(),
    })
}
