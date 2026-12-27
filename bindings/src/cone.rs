use super::*;
use chronopath::cone::{ConeGrid, ConeRow, Interval};
use pyo3::types::PyDict;

type Rows = (
    Vec<(usize, bool, [f64; 4])>,
    Vec<(usize, bool, [f64; 3], Vec<[f64; 3]>)>,
);
type Lane = (Rows, [f64; 2], [f64; 2]);
fn invalid(e: impl std::fmt::Debug) -> PyErr {
    PyValueError::new_err(format!("cone: {e:?}"))
}
fn grid(nodes: &[f64], (linear, cones): Rows) -> PyResult<ConeGrid> {
    let mut g = ConeGrid::new(nodes).map_err(invalid)?;
    let at = |right| {
        if right {
            Endpoint::Right
        } else {
            Endpoint::Left
        }
    };
    for (i, right, [a, b, lower, upper]) in linear {
        g.add_linear(
            i,
            at(right),
            Row {
                a,
                b,
                bounds: Bounds { lower, upper },
            },
        )
        .map_err(invalid)?
    }
    for (i, right, [a, b, rhs], p) in cones {
        g.add(i, at(right), ConeRow { a, b, rhs, p })
            .map_err(invalid)?
    }
    Ok(g)
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn engine(backend: &str) -> PyResult<gpu::ConeCuda> {
    gpu::ConeCuda::new(if backend == "cuda32" {
        gpu::ReachPrecision::F32
    } else {
        gpu::ReachPrecision::F64
    })
    .map_err(invalid)
}

#[pyfunction]
pub fn cone_reachability<'py>(
    py: Python<'py>,
    nodes: Vec<f64>,
    lanes: Vec<Lane>,
    backend: &str,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let problems = lanes
        .into_iter()
        .map(|(rows, [a, b], [c, d])| {
            Ok((
                grid(&nodes, rows)?,
                Interval::new(a, b).map_err(invalid)?,
                Interval::new(c, d).map_err(invalid)?,
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let results = py.detach(|| match backend {
        "cpu" => problems
            .iter()
            .map(|(g, s, t)| g.reachability(*s, *t).map_err(invalid))
            .collect::<PyResult<Vec<_>>>(),
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        "cuda32" | "cuda64" => engine(backend)?
            .solve_reachability(&problems)
            .map_err(invalid),
        _ => Err(invalid("unknown or unavailable backend")),
    })?;
    results
        .into_iter()
        .map(|r| {
            let d = PyDict::new(py);
            for (name, ranges) in [
                ("feasible", r.feasible),
                ("controllable", r.controllable),
                ("reachable", r.reachable),
            ] {
                d.set_item(
                    name,
                    ranges
                        .into_iter()
                        .map(|v| v.map(|a| [a.lo, a.hi]))
                        .collect::<Vec<_>>(),
                )?
            }
            d.set_item("x", r.x)?;
            d.set_item("u", r.u)?;
            d.set_item("seconds", r.seconds)?;
            d.set_item("status", format!("{:?}", r.status))?;
            d.set_item("escalated", r.escalated)?;
            Ok(d)
        })
        .collect()
}

#[pyclass(frozen)]
pub struct PreparedCone(chronopath::cone::PreparedCone);
#[pymethods]
impl PreparedCone {
    #[getter]
    fn x(&self) -> Vec<f64> {
        self.0.x.clone()
    }
    #[getter]
    fn u(&self) -> Vec<f64> {
        self.0.u.clone()
    }
    #[getter]
    fn seconds(&self) -> f64 {
        self.0.seconds
    }
    #[getter]
    fn status(&self) -> &str {
        "Converged"
    }
    #[getter]
    fn min_cone_margin(&self) -> f64 {
        self.0.min_cone_margin
    }
    #[getter]
    fn residual_inf(&self) -> f64 {
        self.0.residual_inf
    }
    #[getter]
    fn scaled_residual(&self) -> f64 {
        self.0.scaled_residual
    }
    #[getter]
    fn parameters(&self) -> usize {
        self.0.parameters()
    }
    fn jvp(&self, d: Vec<f64>) -> PyResult<Vec<f64>> {
        self.0.jvp(&d).map_err(invalid)
    }
    fn vjp(&self, w: Vec<f64>) -> PyResult<Vec<f64>> {
        self.0.vjp(&w).map_err(invalid)
    }
}

#[pyfunction]
pub fn cone_barrier(
    py: Python<'_>,
    nodes: Vec<f64>,
    rows: Rows,
    ends: [f64; 2],
    mu: f64,
    tolerance: f64,
    backend: &str,
) -> PyResult<PreparedCone> {
    let g = grid(&nodes, rows)?;
    let op = Options {
        mu,
        tolerance,
        max_iterations: 180,
    };
    py.detach(|| match backend {
        "cpu" => g.prepare(ends[0], ends[1], op).map_err(invalid),
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        "cuda32" | "cuda64" => engine(backend)?
            .prepare(&g, ends[0], ends[1], op)
            .map_err(invalid),
        _ => Err(invalid("unknown or unavailable backend")),
    })
    .map(PreparedCone)
}
