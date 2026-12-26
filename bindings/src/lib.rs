use chronopath::{
    barrier::{
        Options,
        implicit::{Parameters, Profile},
    },
    budget::Budget,
    grid::{Endpoint, Grid},
    physical::{Bounds, Row},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use std::collections::BTreeMap;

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
    fn cpu(&self, g: &Grid, op: Options, mode: u8, arg: &[f64], target: Option<f64>) -> Lane {
        let mut diag = BTreeMap::new();
        if mode == 0 {
            let p = match g.barrier(op) {
                Ok(p) => p,
                Err(e) => return failed(e),
            };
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
            let budget = budget_info(&mut diag, target.map(|t| g.assess(&p, t)));
            return (
                format!("{:?}", p.status),
                self.forward(&p.x, p.seconds),
                diag,
                budget.into(),
            );
        }
        let l = match g.linearize(op) {
            Ok(s) => s,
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

#[cfg(all(feature = "metal", target_os = "macos"))]
fn device(
    l: &Layout,
    mut grids: Vec<Result<Grid, chronopath::Error>>,
    mu: f64,
    mode: u8,
    args: &[Vec<f64>],
    target: Option<f64>,
    scale_mu: bool,
) -> PyResult<Vec<Lane>> {
    use chronopath::metal::Metal;
    let err = |e| PyRuntimeError::new_err(format!("Metal {e:?}"));
    let gpu = Metal::new().map_err(err)?;
    let mut out: Vec<_> = grids
        .iter()
        .map(|g| g.as_ref().map_or_else(failed, |_| Lane::default()))
        .collect();
    let valid: Vec<_> = grids
        .iter()
        .enumerate()
        .filter_map(|(i, g)| g.is_ok().then_some(i))
        .collect();
    if valid.is_empty() {
        return Ok(out);
    }
    let inputs: Vec<_> = grids.drain(..).flatten().collect();
    let (batch, budgets) = if let Some(t) = target.filter(|_| scale_mu) {
        let (b, audit) = gpu.solve_budget(&inputs, t).map_err(err)?;
        (b, Some(audit))
    } else {
        (
            gpu.solve(&inputs, &vec![mu; inputs.len()]).map_err(err)?,
            None,
        )
    };
    let products = match mode {
        1 => Some(
            batch
                .jvp(
                    &valid
                        .iter()
                        .map(|&i| l.tangent(&args[i]))
                        .collect::<Vec<_>>(),
                )
                .map_err(err)?
                .results
                .into_iter()
                .map(|r| r.map(flat))
                .collect::<Vec<_>>(),
        ),
        2 => Some(
            batch
                .vjp(&valid.iter().map(|&i| l.loss(&args[i])).collect::<Vec<_>>())
                .map_err(err)?
                .results
                .into_iter()
                .map(|r| r.map(|p| l.pull(p)))
                .collect(),
        ),
        _ => None,
    };
    for (k, &i) in valid.iter().enumerate() {
        let Some(p) = batch.profile(k) else {
            out[i] = failed(batch.results()[k].as_ref().unwrap_err());
            continue;
        };
        let mut diag = BTreeMap::from([
            ("iterations".into(), p.iterations as f64),
            ("mu_used".into(), p.mu),
            ("device_mu".into(), f64::from(p.mu as f32)),
            ("scaled_residual".into(), p.residual),
            ("device_residual".into(), p.device_residual),
        ]);
        out[i] = match &products {
            None => {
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
                (status, l.forward(&p.x, p.seconds), diag, flag.into())
            }
            Some(values) => match &values[k] {
                Ok(v) => ("Ok".into(), v.clone(), diag, "Unrequested".into()),
                Err(e) => failed(e),
            },
        };
    }
    Ok(out)
}

#[pymodule]
mod _native {
    use super::*;
    #[pyfunction]
    fn has_metal() -> bool {
        cfg!(all(feature = "metal", target_os = "macos"))
    }
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn run(
        nodes: Vec<f64>,
        kinds: Vec<u8>,
        rows: Vec<(usize, bool)>,
        params: Vec<Vec<f64>>,
        options: (f64, f64, usize),
        mode: u8,
        args: Vec<Vec<f64>>,
        metal: bool,
        target: Option<f64>,
        scale_mu: bool,
    ) -> PyResult<Vec<Lane>> {
        let moving: Vec<_> = kinds
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| (k == 2).then_some(i))
            .collect();
        let n = nodes.len();
        let width = moving.len() + 4 * rows.len();
        if n < 2
            || kinds.len() != n
            || kinds.iter().any(|&k| k > 2)
            || rows.iter().any(|r| r.0 >= n - 1)
            || rows.windows(2).any(|w| w[0].0 > w[1].0)
            || params.is_empty()
            || params.iter().any(|p| p.len() != width)
            || mode > 2
            || args.len() != params.len()
            || args
                .iter()
                .any(|v| v.len() != [0, width, 2 * n][mode as usize])
        {
            return Err(PyValueError::new_err("invalid batch layout"));
        }
        let l = Layout {
            nodes,
            kinds,
            rows,
            moving,
        };
        let op = Options {
            mu: options.0,
            tolerance: options.1,
            max_iterations: options.2,
        };
        let grids: Vec<_> = params.iter().map(|p| l.build(p)).collect();
        if (scale_mu && target.is_none())
            || target.is_some_and(|t| {
                mode != 0 || !t.is_finite() || t <= 0. || (scale_mu && !t.is_normal())
            })
        {
            return Err(PyValueError::new_err("invalid solve budget"));
        }
        if metal {
            if options.1 != 1e-9 || options.2 != 100 {
                return Err(PyValueError::new_err("Metal uses fixed solver settings"));
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            return device(&l, grids, op.mu, mode, &args, target, scale_mu);
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            return Err(PyRuntimeError::new_err("Metal not compiled"));
        }
        Ok(grids
            .into_iter()
            .zip(args)
            .map(|(g, a)| match g {
                Ok(g) => {
                    let mut options = op;
                    if let Some(t) = target.filter(|_| scale_mu) {
                        options.mu = match g.budget_mu(t) {
                            Ok(mu) => mu,
                            Err(e) => return failed(e),
                        };
                    }
                    l.cpu(&g, options, mode, &a, target)
                }
                Err(e) => failed(e),
            })
            .collect())
    }
}
