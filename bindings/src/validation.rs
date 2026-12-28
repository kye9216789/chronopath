use super::{Bounds, Options, budget_info};
use chronopath::{
    refine::{Limits, Scheme, Settings},
    validation::{
        Basis, Effort, Method, PiecewisePath, Segment, SegmentAxis, SegmentEffort, Verdict,
    },
};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::BTreeMap;

type Pair = [f64; 2];
type Axis = ([f64; 4], Option<Pair>, Option<Pair>, [Pair; 2]);
type Torque = ([[f64; 3]; 3], Pair, [Pair; 3]);
type Model = (Vec<f64>, bool, Vec<(Vec<Axis>, Vec<Torque>)>);
fn bounds([lower, upper]: Pair) -> Bounds {
    Bounds { lower, upper }
}
fn model((knots, position, segments): Model) -> PiecewisePath {
    PiecewisePath {
        knots,
        segments: segments
            .into_iter()
            .map(|(axes, efforts)| Segment {
                axes: axes
                    .into_iter()
                    .map(|(p, v, a, r)| SegmentAxis {
                        basis: if position {
                            Basis::Position(p)
                        } else {
                            Basis::Local(p)
                        },
                        velocity: v.map(bounds),
                        acceleration: a.map(bounds),
                        remainder: r.map(bounds),
                    })
                    .collect(),
                efforts: efforts
                    .into_iter()
                    .map(|([inertia, quadratic, bias], limits, r)| SegmentEffort {
                        model: Effort {
                            inertia,
                            quadratic,
                            bias,
                            limits: bounds(limits),
                        },
                        remainder: r.map(bounds),
                    })
                    .collect(),
                global_effort: false,
            })
            .collect(),
    }
}
fn invalid(e: impl std::fmt::Debug) -> PyErr {
    PyValueError::new_err(format!("{e:?}"))
}
type Evidence = (usize, &'static str, Option<String>);
#[pyfunction]
pub fn check_stages(
    py: Python<'_>,
    path: Model,
    s: Vec<f64>,
    x: Vec<f64>,
    u: Option<Vec<f64>>,
    depth: u8,
) -> PyResult<Vec<Evidence>> {
    py.detach(move || {
        let obs = model(path)
            .observe(&s, &x, u.as_deref(), Method::Enclose(depth))
            .map_err(invalid)?;
        Ok(obs
            .into_iter()
            .map(|r| {
                (
                    r.check.stage,
                    match r.check.verdict {
                        Verdict::Proven => "proven",
                        Verdict::Violated(_) => "violated",
                        _ => "sampled",
                    },
                    r.witness.map(|v| v.to_string()),
                )
            })
            .collect())
    })
}
type Round = (
    usize,
    usize,
    f64,
    bool,
    String,
    &'static str,
    BTreeMap<String, f64>,
    usize,
    usize,
);
type Refined = (String, Vec<Round>, Option<(Vec<f64>, Vec<f64>, f64)>);
type Config = (bool, f64, Option<f64>, usize, usize, u8, usize, bool);
#[pyfunction]
pub fn refine_stages(
    py: Python<'_>,
    path: Model,
    s: Vec<f64>,
    fixed: Vec<Option<f64>>,
    config: Config,
) -> PyResult<Refined> {
    py.detach(move || {
        let (interpolate, mu, budget, max_refinements, max_nodes, depth, max_iterations, warm) =
            config;
        let settings = Settings {
            scheme: if interpolate {
                Scheme::Interpolation
            } else {
                Scheme::Collocation
            },
            budget,
            warm,
        };
        let op = Options {
            mu,
            max_iterations,
            ..Options::default()
        };
        let r = model(path)
            .refine(
                &s,
                &fixed,
                op,
                Limits {
                    max_nodes,
                    max_refinements,
                    depth,
                },
                settings,
            )
            .map_err(invalid)?;
        let history = r
            .history
            .into_iter()
            .map(|h| {
                let mut gap = BTreeMap::new();
                let flag = budget_info(&mut gap, h.budget);
                (
                    h.nodes,
                    h.inequalities,
                    h.mu,
                    h.warm,
                    format!("{:?}", h.status),
                    flag,
                    gap,
                    h.violations,
                    h.unresolved,
                )
            })
            .collect();
        Ok((
            format!("{:?}", r.termination),
            history,
            r.last.map(|p| (p.nodes, p.solution.x, p.solution.seconds)),
        ))
    })
}
