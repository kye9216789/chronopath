use super::{
    Axis, Budget, Candidate, CubicPath, Failure, Interval, Joint, Limits, ReachGrid, Result,
    solve_with_rows,
};
use crate::{
    certificate::{self, Interval as Enclosure, Problem, Reason, Report, SolverClock, point},
    physical::Row,
};

#[derive(Debug)]
#[doc = "Outward bounds on lower − value and value − upper. A strictly positive lower endpoint proves excess. None denotes an unbounded side."]
pub struct BandResidual {
    pub lower: Option<Enclosure>,
    pub upper: Option<Enclosure>,
}

impl BandResidual {
    fn new(value: Enclosure, [lo, hi]: [f64; 2]) -> std::result::Result<Self, Reason> {
        Ok(Self {
            lower: (lo != f64::NEG_INFINITY)
                .then(|| point(lo).minus(value))
                .transpose()?,
            upper: (hi != f64::INFINITY)
                .then(|| value.minus(point(hi)))
                .transpose()?,
        })
    }
}

#[derive(Debug)]
#[doc = "One applied row a*u + b*x_left in insertion order, evaluated with each control separately."]
pub struct RowResidual {
    pub stage: usize,
    pub row: Row,
    pub solver: BandResidual,
    pub nodal: BandResidual,
}

#[derive(Debug)]
#[doc = "An immutable association between the original model, returned nodes, diagnostics and independent verdict."]
pub struct CheckedCandidate<'a> {
    grid: &'a [f64],
    joints: &'a [Joint],
    endpoint_x: [[f64; 2]; 2],
    proposal: Proposal,
    report: Report,
}

#[derive(Debug)]
pub struct Proposal {
    candidate: Candidate,
    rows: Vec<RowResidual>,
    endpoints: [BandResidual; 2],
}

impl Candidate {
    fn problem<'a>(
        &'a self,
        grid: &'a [f64],
        joints: &'a [Joint],
        endpoint_x: [[f64; 2]; 2],
    ) -> Problem<'a> {
        Problem {
            grid,
            joints,
            endpoint_x,
            x: &self.x,
            solver: Some(SolverClock {
                u: &self.solver_u,
                total_time: self.seconds,
            }),
        }
    }
}

impl CheckedCandidate<'_> {
    pub fn candidate(&self) -> &Candidate {
        &self.proposal.candidate
    }

    pub fn problem(&self) -> Problem<'_> {
        self.candidate()
            .problem(self.grid, self.joints, self.endpoint_x)
    }

    pub fn report(&self) -> &Report {
        &self.report
    }

    pub fn rows(&self) -> &[RowResidual] {
        &self.proposal.rows
    }

    pub fn endpoints(&self) -> &[BandResidual; 2] {
        &self.proposal.endpoints
    }
}

fn row_residuals(
    grid: &[f64],
    candidate: &Candidate,
    lp: &ReachGrid,
) -> std::result::Result<Vec<RowResidual>, Reason> {
    let mut rows = Vec::new();
    for (stage, xs) in candidate.x.windows(2).enumerate() {
        let x = point(xs[0]);
        let width = point(grid[stage + 1]).minus(point(grid[stage]))?;
        let nodal = point(xs[1])
            .minus(x)?
            .over_positive(width.times(point(2.))?)?;
        for &row in &lp.stages[stage] {
            let offset = point(row.b).times(x)?;
            let residual = |u| {
                BandResidual::new(
                    point(row.a).times(u)?.plus(offset)?,
                    [row.bounds.lower, row.bounds.upper],
                )
            };
            rows.push(RowResidual {
                stage,
                row,
                solver: residual(point(candidate.solver_u[stage]))?,
                nodal: residual(nodal)?,
            });
        }
    }
    Ok(rows)
}

#[doc = r#"
Generate a CPU polynomial proposal and independently check its nodal interpolation.
Inspect **report().nodal_verdict** even on success. Only
[VerifiedNodal](crate::certificate::Verdict::VerifiedNodal) proves the modeled
position, velocity, one-sided acceleration, position and velocity joins, and
endpoint squared-speed bands. A violation is a strict witness for this interpolant.
An inconclusive verdict or generation failure gives no proof. Conservative
Bernstein envelopes can reject feasible paths. LP tolerances and diagnostics
do not establish safety or physical infeasibility.

Inputs are exact binary64 reals. Supply complete per-joint partitions, degree
at most 16 and finite bands. Only endpoint upper bounds may be +infinity.
Between successive original nodes separated by h, linearly interpolate the
returned squared speeds X,Y in s, with ds/dt = sqrt(x), u = (Y-X)/(2h)
and duration 2h/(sqrt(X)+sqrt(Y)). Solver controls, total time and their
residuals are diagnostic only. This excludes packed or substituted clocks,
floating-point playback, jerk, tracking and any unmodeled constraints.
Requires strict IEEE binary64, correctly rounded operations including sqrt
and FMA, ties to even and gradual underflow throughout. Runtime checks for
flushing and rounding are safeguards and cannot establish compiler semantics.

```
use chronopath::{certificate, joint_candidate::*, reachability::Interval};
let span = [0., 1.];
let joints = [Joint {
    pieces: vec![Piece { span, origin: 0., coefficients: vec![0., 1.] }],
    limits: vec![Limits {
        span, position: [-1., 2.], velocity: [-2., 2.], acceleration: [-2., 2.],
    }],
}];
let fixed = Interval::new(1., 1.).unwrap();
let result = generate_and_verify(&span, &joints, fixed, fixed,
    Budget { max_cells: 32, max_depth: 4, max_splits: 8 },
    certificate::Budget { max_cells: 256, max_depth: 8 }).unwrap();
assert_eq!(result.report().nodal_verdict, certificate::Verdict::VerifiedNodal);
assert_eq!(result.problem().x, &[1., 1.]);
```
"#]
pub fn generate_and_verify<'a>(
    grid: &'a [f64],
    joints: &'a [Joint],
    start: Interval,
    end: Interval,
    generation: Budget,
    verification: certificate::Budget,
) -> Result<CheckedCandidate<'a>> {
    generate_with_rows(
        grid,
        joints,
        [start, end],
        generation,
        verification,
        |_, _, _| Ok(()),
    )
}

pub(crate) fn generate_with_rows<'a, E: From<Failure>>(
    grid: &'a [f64],
    joints: &'a [Joint],
    [start, end]: [Interval; 2],
    generation: Budget,
    verification: certificate::Budget,
    add_rows: impl FnMut(&mut ReachGrid, usize, [f64; 2]) -> std::result::Result<(), E>,
) -> std::result::Result<CheckedCandidate<'a>, E> {
    let proposal = propose(
        grid,
        joints.iter().map(Axis::Power),
        [start, end],
        generation,
        add_rows,
    )?;
    let endpoint_x = [[start.lo, start.hi], [end.lo, end.hi]];
    let report = certificate::verify_nodal(
        &proposal.candidate.problem(grid, joints, endpoint_x),
        verification,
    );
    if report.solver_residuals.is_none() {
        return Err(Failure::Arithmetic.into());
    }
    Ok(CheckedCandidate {
        grid,
        joints,
        endpoint_x,
        proposal,
        report,
    })
}

fn propose<'a, E: From<Failure>>(
    grid: &[f64],
    axes: impl Iterator<Item = Axis<'a>> + Clone,
    [start, end]: [Interval; 2],
    generation: Budget,
    add_rows: impl FnMut(&mut ReachGrid, usize, [f64; 2]) -> std::result::Result<(), E>,
) -> std::result::Result<Proposal, E> {
    let (candidate, lp) = solve_with_rows(grid, axes, start, end, generation, add_rows)?;
    let endpoint_x = [[start.lo, start.hi], [end.lo, end.hi]];
    let rows = row_residuals(grid, &candidate, &lp).map_err(|_| Failure::Arithmetic)?;
    let endpoint = |i: usize, side: usize| {
        BandResidual::new(point(candidate.x[i]), endpoint_x[side]).map_err(|_| Failure::Arithmetic)
    };
    let endpoints = [endpoint(0, 0)?, endpoint(grid.len() - 1, 1)?];
    Ok(Proposal {
        candidate,
        rows,
        endpoints,
    })
}

fn needs_stop(path: &CubicPath, s: f64) -> Result<bool> {
    let spans = path.spans();
    let i = spans.partition_point(|p| p.bounds()[1] <= s);
    if i == 0
        || spans[i].bounds()[0] != s
        || spans[i - 1].join_after().is_some_and(|j| j.continuous(1))
    {
        return Ok(false);
    }
    for axis in 0..path.axes() {
        let tangent = |index: usize| {
            spans[index]
                .point(axis, s)
                .map(|p| p[1])
                .map_err(|_| Failure::Arithmetic)
        };
        let [a, b] = tangent(i - 1)?;
        let [c, d] = tangent(i)?;
        if b < c || d < a {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn cubic_with_rows<E: From<Failure>>(
    grid: &[f64],
    path: &CubicPath,
    limits: &[Vec<Limits>],
    endpoints: [Interval; 2],
    generation: Budget,
    mut add_rows: impl FnMut(&mut ReachGrid, usize, [f64; 2]) -> std::result::Result<(), E>,
) -> std::result::Result<Proposal, E> {
    if limits.len() != path.axes() {
        return Err(Failure::InvalidInput.into());
    }
    let axes = limits
        .iter()
        .enumerate()
        .map(|(axis, bands)| Axis::Cubic(path, axis, bands));
    propose(grid, axes, endpoints, generation, |lp, stage, closed| {
        if closed[0] == grid[stage] && needs_stop(path, closed[0])? {
            lp.add(stage, 0., 1., 0., 0.)
                .map_err(|_| Failure::Arithmetic)?;
        }
        add_rows(lp, stage, closed)
    })
}

impl Proposal {
    pub fn candidate(&self) -> &Candidate {
        &self.candidate
    }
    pub fn rows(&self) -> &[RowResidual] {
        &self.rows
    }
    pub fn endpoints(&self) -> &[BandResidual; 2] {
        &self.endpoints
    }

    pub(crate) fn residuals(
        &self,
        grid: &[f64],
        duration: Enclosure,
    ) -> std::result::Result<certificate::Residuals, Reason> {
        let c = self.candidate();
        let mut recurrence = Vec::with_capacity(c.solver_u.len());
        for (i, w) in grid.windows(2).enumerate() {
            let twice_h = point(w[1]).minus(point(w[0]))?.times(point(2.))?;
            let delta = point(c.x[i + 1]).minus(point(c.x[i]))?;
            recurrence.push(delta.minus(twice_h.times(point(c.solver_u[i]))?)?);
        }
        Ok(certificate::Residuals {
            delta_x_minus_two_h_u: recurrence,
            solver_minus_nodal_time: point(c.seconds).minus(duration)?,
        })
    }
}
