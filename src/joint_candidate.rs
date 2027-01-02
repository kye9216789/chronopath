use crate::{
    bernstein::{Bernstein, Error as PolynomialError},
    cubic::CubicPath,
    grid::ReachGrid,
    reachability::{Interval, Reachability, Status},
};

mod checked;
pub use crate::certificate::{Joint, Limits, Piece};
pub use checked::{BandResidual, CheckedCandidate, Proposal, RowResidual, generate_and_verify};
pub(crate) use checked::{cubic_with_rows, generate_with_rows};

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub max_cells: usize,
    pub max_depth: usize,
    pub max_splits: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Failure {
    InvalidInput,
    UnsupportedDegree,
    Arithmetic,
    CellBudget,
    NoProgress,
    Inconclusive {
        stage: usize,
        splits: usize,
        lp_status: Option<Status>,
    },
}

impl From<PolynomialError> for Failure {
    fn from(value: PolynomialError) -> Self {
        match value {
            PolynomialError::InvalidInput => Self::InvalidInput,
            PolynomialError::UnsupportedDegree => Self::UnsupportedDegree,
            PolynomialError::Inconclusive => Self::Arithmetic,
        }
    }
}

type Result<T> = std::result::Result<T, Failure>;

#[derive(Debug)]
#[doc = "Nodal squared speeds on the original nodes. Solver u and seconds are diagnostic only. Residuals are FP64 diagnostics, never a safety certificate."]
pub struct Candidate {
    pub x: Vec<f64>,
    pub solver_u: Vec<f64>,
    pub seconds: f64,
    pub max_lp_excess: f64,
    pub max_clock_residual: f64,
    pub cells: usize,
    pub splits: usize,
}

struct Cell {
    stage: usize,
    span: [f64; 2],
    depth: usize,
}

fn partition(spans: impl Iterator<Item = [f64; 2]>, start: f64, end: f64) -> Result<()> {
    let mut cursor = start;
    for [a, b] in spans {
        if a != cursor || !b.is_finite() || b <= a {
            return Err(Failure::InvalidInput);
        }
        cursor = b;
    }
    if cursor != end {
        return Err(Failure::InvalidInput);
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Axis<'a> {
    Power(&'a Joint),
    Cubic(&'a CubicPath, usize, &'a [Limits]),
}

impl<'a> From<&'a Joint> for Axis<'a> {
    fn from(joint: &'a Joint) -> Self {
        Self::Power(joint)
    }
}

impl<'a> Axis<'a> {
    fn limits(self) -> &'a [Limits] {
        match self {
            Self::Power(j) => &j.limits,
            Self::Cubic(_, _, limits) => limits,
        }
    }

    fn jets(self, span: [f64; 2]) -> Result<[Bernstein; 3]> {
        match self {
            Self::Power(j) => {
                let p = &j.pieces[j.pieces.partition_point(|p| p.span[1] <= span[0])];
                let jet = |order| {
                    Bernstein::from_power(&p.coefficients, p.origin, p.span, order)?.restrict(span)
                };
                Ok([jet(0)?, jet(1)?, jet(2)?])
            }
            Self::Cubic(path, axis, _) => path
                .span_for(span)
                .and_then(|piece| piece.restrict(axis, span))
                .map(|jets| jets.rows)
                .map_err(|_| Failure::Arithmetic),
        }
    }
}

fn mesh<'a>(
    nodes: &[f64],
    joints: impl IntoIterator<Item = impl Into<Axis<'a>>>,
    cap: usize,
) -> Result<Vec<Cell>> {
    let mut axes = joints.into_iter().map(Into::into).peekable();
    if nodes.len() < 2 || axes.peek().is_none() || !nodes[0].is_finite() {
        return Err(Failure::InvalidInput);
    }
    let start = nodes[0];
    let end = nodes[nodes.len() - 1];
    partition(nodes.windows(2).map(|w| [w[0], w[1]]), start, end)?;
    let mut cuts = std::collections::HashSet::new();
    let mut insert = |s: f64| {
        cuts.insert(if s == 0. { 0 } else { s.to_bits() });
        if cuts.len() - 1 > cap {
            return Err(Failure::CellBudget);
        }
        Ok(())
    };
    for &s in nodes {
        insert(s)?;
    }
    for axis in axes {
        let limits = axis.limits();
        partition(limits.iter().map(|p| p.span), start, end)?;
        match axis {
            Axis::Power(joint) => {
                partition(joint.pieces.iter().map(|p| p.span), start, end)?;
                for p in &joint.pieces {
                    if p.coefficients.is_empty()
                        || !p.origin.is_finite()
                        || !p.coefficients.iter().all(|v| v.is_finite())
                    {
                        return Err(Failure::InvalidInput);
                    }
                    if p.coefficients.len() > 17 {
                        return Err(Failure::UnsupportedDegree);
                    }
                    insert(p.span[0])?;
                }
            }
            Axis::Cubic(path, 0, _) => {
                if path.domain() != [start, end] {
                    return Err(Failure::InvalidInput);
                }
                for piece in path.spans() {
                    insert(piece.bounds()[0])?;
                }
            }
            Axis::Cubic(..) => {}
        }
        for l in limits {
            for [lo, hi] in [l.position, l.velocity, l.acceleration] {
                if !lo.is_finite() || !hi.is_finite() || lo > hi {
                    return Err(Failure::InvalidInput);
                }
            }
            insert(l.span[0])?;
        }
    }
    let mut cells = Vec::new();
    let mut stage = 0;
    let mut a = start;
    let mut cuts: Vec<_> = cuts.into_iter().map(f64::from_bits).collect();
    cuts.sort_unstable_by(f64::total_cmp);
    for b in cuts.into_iter().skip(1) {
        cells.push(Cell {
            stage,
            span: [a, b],
            depth: 0,
        });
        a = b;
        if b == nodes[stage + 1] {
            stage += 1;
        }
    }
    Ok(cells)
}

fn inward_square(v: f64, lower: bool) -> f64 {
    let square = v * v;
    if v == 0. {
        return 0.;
    }
    let tail = v.mul_add(v, -square);
    let exact_tail_threshold = f64::MIN_POSITIVE * (1_u64 << 55) as f64;
    if square >= exact_tail_threshold && (if lower { tail <= 0. } else { tail >= 0. }) {
        square
    } else if lower {
        square.next_up()
    } else {
        square.next_down().max(0.)
    }
}

fn velocity_band([lo, hi]: [f64; 2], [dmin, dmax]: [f64; 2]) -> Result<Option<[f64; 2]>> {
    let (min, max) = if dmin >= 0. {
        (lo.max(0.), hi)
    } else if dmax <= 0. {
        ((-hi).max(0.), -lo)
    } else {
        (0., hi.min(-lo))
    };
    if max < min {
        return Ok(None);
    }
    let lower = if min == 0. {
        f64::NEG_INFINITY
    } else {
        inward_square(min, true)
    };
    let upper = inward_square(max, false);
    if !upper.is_finite() || lower == f64::INFINITY {
        return Err(Failure::Arithmetic);
    }
    Ok((lower <= upper).then_some([lower, upper]))
}

fn constrain(
    grid: &mut ReachGrid,
    stage: usize,
    a: &Bernstein,
    b: &Bernstein,
    [lo, hi]: [f64; 2],
) -> Result<bool> {
    if a.controls().len() != b.controls().len() {
        return Err(Failure::Arithmetic);
    }
    for ([amin, amax], [bmin, bmax]) in a.controls().zip(b.controls()) {
        for u_coeff in [amin, amax]
            .into_iter()
            .take(if amin == amax { 1 } else { 2 })
        {
            for (x_coeff, lower, upper) in
                [(bmin, lo, f64::INFINITY), (bmax, f64::NEG_INFINITY, hi)]
            {
                if lower == f64::NEG_INFINITY && upper == f64::INFINITY {
                    continue;
                }
                if grid.add(stage, u_coeff, x_coeff, lower, upper).is_err() {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

impl Cell {
    fn add_rows<'a>(
        &self,
        grid: &mut ReachGrid,
        nodes: &[f64],
        axes: impl Iterator<Item = Axis<'a>>,
    ) -> Result<bool> {
        let i = self.stage;
        let parent = [nodes[i], nodes[i + 1]];
        let offset = Bernstein::from_power(&[0., 2.], parent[0], parent, 0)?.restrict(self.span)?;
        let one = Bernstein::from_linear([1., 1.], self.span)?;
        for axis in axes {
            let limits = axis.limits();
            let l = &limits[limits.partition_point(|l| l.span[1] <= self.span[0])];
            let [q, mut d, dd] = axis.jets(self.span)?;
            let [qlo, qhi] = q.hull();
            if qlo < l.position[0] || qhi > l.position[1] {
                return Ok(false);
            }
            let [low, high] = d.hull();
            if low < 0. && high > 0. && l.velocity[0] != -l.velocity[1] {
                let bounds: Vec<_> = d
                    .controls()
                    .zip(q.derivative()?.controls())
                    .map(|([a, b], [c, e])| [a.max(c), b.min(e)])
                    .collect();
                d = Bernstein::from_controls(&bounds, self.span)?;
            }
            let Some(band) = velocity_band(l.velocity, d.hull())? else {
                return Ok(false);
            };
            let square = d.product(&d)?;
            if !constrain(
                grid,
                i,
                &square.product(&offset)?,
                &square.product(&one)?,
                band,
            )? {
                return Ok(false);
            }
            if !constrain(
                grid,
                i,
                &dd.product(&offset)?.add(&d)?,
                &dd.product(&one)?,
                l.acceleration,
            )? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

fn diagnostics(
    grid: &ReachGrid,
    r: Reachability,
    cells: usize,
    splits: usize,
) -> Result<Candidate> {
    if r.u.len() != grid.spans.len() || !r.u.iter().all(|u| u.is_finite()) {
        return Err(Failure::Arithmetic);
    }
    let mut max_lp_excess: f64 = 0.;
    let mut max_clock_residual: f64 = 0.;
    for (i, w) in r.x.windows(2).enumerate() {
        let delta = w[1] - w[0];
        let u = delta / grid.spans[i];
        let residual = grid.spans[i].mul_add(r.u[i], -delta).abs();
        if !residual.is_finite() || !u.is_finite() || w == [0., 0.] {
            return Err(Failure::Arithmetic);
        }
        max_clock_residual = max_clock_residual.max(residual);
        for row in &grid.stages[i] {
            let value = row.a.mul_add(u, row.b * w[0]);
            if !value.is_finite() {
                return Err(Failure::Arithmetic);
            }
            max_lp_excess = max_lp_excess
                .max(value - row.bounds.upper)
                .max(row.bounds.lower - value);
        }
    }
    if !max_lp_excess.is_finite() {
        return Err(Failure::Arithmetic);
    }
    Ok(Candidate {
        x: r.x,
        solver_u: r.u,
        seconds: r.seconds.ok_or(Failure::Arithmetic)?,
        max_lp_excess,
        max_clock_residual,
        cells,
        splits,
    })
}

#[doc = "Opt-in CPU proposal for squared-speed endpoint intervals (use [0, +inf] for a free end). Requires IEEE binary64 with gradual underflow, no FTZ/DAZ. No packed-clock claim. All partitions must cover the grid exactly. Independently check joins, original limits and the nodal interpolant. LP failure is inconclusive."]
pub fn generate(
    nodes: &[f64],
    joints: &[Joint],
    start: Interval,
    end: Interval,
    budget: Budget,
) -> Result<Candidate> {
    solve(nodes, joints, start, end, budget).map(|(candidate, _)| candidate)
}

fn solve(
    nodes: &[f64],
    joints: &[Joint],
    start: Interval,
    end: Interval,
    budget: Budget,
) -> Result<(Candidate, ReachGrid)> {
    solve_with_rows(
        nodes,
        joints.iter().map(Axis::Power),
        start,
        end,
        budget,
        |_, _, _| Ok(()),
    )
}

fn solve_with_rows<'a, E: From<Failure>>(
    nodes: &[f64],
    axes: impl Iterator<Item = Axis<'a>> + Clone,
    start: Interval,
    end: Interval,
    budget: Budget,
    mut add_rows: impl FnMut(&mut ReachGrid, usize, [f64; 2]) -> std::result::Result<(), E>,
) -> std::result::Result<(Candidate, ReachGrid), E> {
    if !crate::certificate::supported_arithmetic() {
        return Err(Failure::Arithmetic.into());
    }
    for bound in [start, end] {
        Interval::new(bound.lo, bound.hi).map_err(|_| Failure::InvalidInput)?;
    }
    let mut cells = mesh(nodes, axes.clone(), budget.max_cells)?;
    let mut splits = 0;
    loop {
        let mut grid = ReachGrid::new(nodes).map_err(|_| Failure::Arithmetic)?;
        let mut obstruction = None;
        for (index, cell) in cells.iter().enumerate() {
            if !cell.add_rows(&mut grid, nodes, axes.clone())? {
                obstruction = Some(index);
                break;
            }
            add_rows(&mut grid, cell.stage, cell.span)?;
        }
        let (index, lp_status) = if let Some(index) = obstruction {
            (index, None)
        } else {
            let r = grid
                .reachability(start, end)
                .map_err(|_| Failure::Arithmetic)?;
            if r.status == Status::Ok {
                if r.x.len() != nodes.len()
                    || !r.x.iter().all(|x| x.is_finite() && *x >= 0.)
                    || !(start.lo..=start.hi).contains(&r.x[0])
                    || !(end.lo..=end.hi).contains(&r.x[nodes.len() - 1])
                    || !r.seconds.is_some_and(|t| t.is_finite() && t > 0.)
                {
                    return Err(Failure::Arithmetic.into());
                }
                return Ok((diagnostics(&grid, r, cells.len(), splits)?, grid));
            }
            let stage = r
                .greedy_stop_stage
                .or_else(|| r.feasible.iter().position(Option::is_none))
                .or_else(|| r.controllable.iter().rposition(Option::is_none))
                .or_else(|| {
                    r.reachable
                        .iter()
                        .position(Option::is_none)
                        .map(|i| i.saturating_sub(1))
                })
                .unwrap_or(0);
            let index = cells
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| {
                    (
                        c.depth >= budget.max_depth,
                        c.depth,
                        c.stage.abs_diff(stage),
                    )
                })
                .unwrap()
                .0;
            (index, Some(r.status))
        };
        let cell = &cells[index];
        let stage = cell.stage;
        if splits >= budget.max_splits
            || cell.depth >= budget.max_depth
            || cells.len() >= budget.max_cells
        {
            return Err(Failure::Inconclusive {
                stage,
                splits,
                lp_status,
            }
            .into());
        }
        let [a, b] = cell.span;
        let mid = a.midpoint(b);
        if !(a < mid && mid < b) {
            return Err(Failure::NoProgress.into());
        }
        let depth = cell.depth + 1;
        cells[index] = Cell {
            stage,
            span: [a, mid],
            depth,
        };
        cells.insert(
            index + 1,
            Cell {
                stage,
                span: [mid, b],
                depth,
            },
        );
        splits += 1;
    }
}

#[cfg(test)]
mod tests;
