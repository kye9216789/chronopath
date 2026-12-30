use crate::jerk::{CPU, bytes, fields};
use chronopath::jerk::continuous::{Batch, Prepared, Side, Spec, Status};
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*, types::PyByteArray};
use std::sync::atomic::Ordering;

pub(crate) fn metadata(lane: &Prepared, backward: bool) -> Vec<f64> {
    let n = lane.spec().grid().len();
    let mut out = vec![0.; 16 + n + 6 * (n - 1) + lane.spec().samples() + 1];
    if let Some(t) = lane.trajectory() {
        let d = lane.diagnostics();
        out[..16].copy_from_slice(&fields(d, !backward || d.sensitivity_error.is_some()));
        out[16..16 + n].copy_from_slice(&t.knots_t);
        let end = 16 + n + 6 * (n - 1);
        out[16 + n..end].copy_from_slice(t.local_seconds.as_flattened());
        for (dst, side) in out[end..].iter_mut().zip(&t.sides) {
            *dst = match side {
                Side::Left => -1.,
                Side::Right => 1.,
                Side::Interior => 0.,
            };
        }
    }
    out
}

pub(crate) fn spec(config: &[f64], breaks: &[f64]) -> Result<Spec, String> {
    let &[n, d, degree, mu, fraction, ref rest @ ..] = config else {
        return Err("missing continuous config".into());
    };
    if [n, d, degree]
        .iter()
        .any(|x| x.fract() != 0. || !(1. ..=16777216.).contains(x))
        || rest.len() < n as usize
    {
        return Err("invalid continuous dimensions".into());
    }
    let (grid, stops) = rest.split_at(n as usize);
    if stops
        .iter()
        .any(|s| s.fract() != 0. || *s < 1. || *s >= n - 1.)
    {
        return Err("invalid stops".into());
    }
    Spec::new(grid, breaks, d as usize, degree as usize, mu)
        .and_then(|s| s.with_fraction(fraction))
        .and_then(|s| s.with_stops(&stops.iter().map(|s| *s as usize).collect::<Vec<_>>()))
        .map_err(|e| format!("{e:?}"))
}
#[pyclass(frozen)]
pub struct Continuous {
    batch: Batch,
    backward: bool,
}
type Bytes<'a> = Bound<'a, PyByteArray>;
type Info = (String, String, Vec<f64>, Option<&'static str>);
impl Continuous {
    fn product<'a>(&self, py: Python<'a>, seed: PyBuffer<f64>, mode: u8) -> PyResult<Bytes<'a>> {
        let lanes = self.batch.lanes();
        let s = lanes[0].spec();
        let width = if mode == 1 {
            s.param_len()
        } else {
            s.output_len()
        };
        if !seed.is_c_contiguous() || seed.shape() != [lanes.len(), width] {
            return Err(PyValueError::new_err("invalid continuous seed matrix"));
        }
        let data = seed.to_vec(py)?;
        let out = py
            .detach(|| {
                let rows = data.chunks_exact(width).collect::<Vec<_>>();
                match mode {
                    1 => self.batch.jvp(&rows).map(|v| v.concat()),
                    2 => self.batch.vjp(&rows).map(|v| v.concat()),
                    _ => self.batch.batch_reduce(&rows),
                }
            })
            .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        bytes(py, &out)
    }
}
#[pymethods]
impl Continuous {
    fn result<'a>(&self, py: Python<'a>) -> PyResult<(Bytes<'a>, Vec<Info>)> {
        let mut y = Vec::new();
        let info = self
            .batch
            .lanes()
            .iter()
            .map(|p| {
                if p.status() == Status::Ok {
                    y.extend_from_slice(p.output())
                } else {
                    y.resize(y.len() + p.spec().output_len(), 0.)
                }
                let status = format!("{:?}", p.status());
                (
                    status.clone(),
                    status,
                    metadata(p, self.backward),
                    p.diagnostics().sensitivity_error,
                )
            })
            .collect();
        Ok((bytes(py, &y)?, info))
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
#[pyfunction]
pub fn continuous_prepare_batch(
    py: Python<'_>,
    config: Vec<f64>,
    breaks: Vec<f64>,
    params: PyBuffer<f64>,
    backward: bool,
) -> PyResult<Continuous> {
    let s = spec(&config, &breaks).map_err(PyValueError::new_err)?;
    if !params.is_c_contiguous() || !matches!(params.shape(),[b,w] if *b>0 && *w==s.param_len()) {
        return Err(PyValueError::new_err("invalid continuous parameter matrix"));
    }
    let data = params.to_vec(py)?;
    CPU.fetch_add(1, Ordering::Relaxed);
    let batch = py
        .detach(|| {
            s.prepare_batch(
                &data.chunks_exact(s.param_len()).collect::<Vec<_>>(),
                backward,
            )
        })
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    Ok(Continuous { batch, backward })
}
#[pyfunction]
pub fn continuous_prepare(
    py: Python<'_>,
    config: Vec<f64>,
    breaks: Vec<f64>,
    params: PyBuffer<f64>,
    backward: bool,
) -> PyResult<Continuous> {
    if !matches!(params.shape(), [1, _]) {
        return Err(PyValueError::new_err("expected one continuous lane"));
    }
    continuous_prepare_batch(py, config, breaks, params, backward)
}
