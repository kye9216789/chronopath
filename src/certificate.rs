#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}

#[derive(Clone, Debug)]
#[doc = "Ascending powers of s - origin, valid on the closed span."]
pub struct Piece {
    pub span: [f64; 2],
    pub origin: f64,
    pub coefficients: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
#[doc = "Constant inner bands over the entire closed span, including each one-sided limit."]
pub struct Limits {
    pub span: [f64; 2],
    pub position: [f64; 2],
    pub velocity: [f64; 2],
    pub acceleration: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct Joint {
    pub pieces: Vec<Piece>,
    pub limits: Vec<Limits>,
}

impl From<[f64; 2]> for Interval {
    fn from([lo, hi]: [f64; 2]) -> Self {
        Self { lo, hi }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SolverClock<'a> {
    pub u: &'a [f64],
    pub total_time: f64,
}

#[derive(Debug)]
pub struct Problem<'a> {
    pub grid: &'a [f64],
    pub x: &'a [f64],
    pub endpoint_x: [[f64; 2]; 2],
    pub joints: &'a [Joint],
    pub solver: Option<SolverClock<'a>>,
}

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub max_cells: usize,
    pub max_depth: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    SquaredSpeed,
    EndpointSquaredSpeed,
    Position,
    Velocity,
    Acceleration,
    PositionJump,
    VelocityJump,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Witness {
    pub quantity: Quantity,
    pub s: f64,
    pub stage: usize,
    pub piece: Option<usize>,
    pub limit: Option<usize>,
    pub axis: Option<usize>,
    pub value: Interval,
    pub allowed: Interval,
    pub margin_lower: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    InvalidInput,
    ConsecutiveStops,
    Arithmetic,
    Equality,
    CellBudget,
    DepthLimit,
    NoInteriorFloat,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    VerifiedNodal,
    Violated(Witness),
    Inconclusive(Reason),
}

#[derive(Debug)]
pub struct Residuals {
    pub delta_x_minus_two_h_u: Vec<Interval>,
    pub solver_minus_nodal_time: Interval,
}

#[derive(Debug)]
pub struct Report {
    pub nodal_verdict: Verdict,
    pub nodal_duration: Option<Interval>,
    pub solver_residuals: Option<Residuals>,
    pub cells: usize,
}

type Check<T> = Result<T, Reason>;

pub(crate) fn point(x: f64) -> Interval {
    Interval { lo: x, hi: x }
}

fn next_up(x: f64) -> f64 {
    if x == 0.0 {
        f64::from_bits(1)
    } else if x > 0.0 {
        f64::from_bits(x.to_bits() + 1)
    } else {
        f64::from_bits(x.to_bits() - 1)
    }
}

fn rounded(value: f64, error: Option<f64>) -> Check<Interval> {
    if !value.is_finite() {
        return Err(Reason::Arithmetic);
    }
    Interval {
        lo: if error.is_some_and(|e| e >= 0.0) {
            value
        } else {
            -next_up(-value)
        },
        hi: if error.is_some_and(|e| e <= 0.0) {
            value
        } else {
            next_up(value)
        },
    }
    .checked()
}

fn sum(a: f64, b: f64) -> Check<Interval> {
    let s = a + b;
    let v = s - a;
    rounded(s, Some((a - (s - v)) + (b - v)))
}

fn product(a: f64, b: f64) -> Check<Interval> {
    let p = a * b;
    if a == 0.0 || b == 0.0 || a.abs() == 1.0 || b.abs() == 1.0 {
        return Ok(point(p));
    }
    const MIN_EXACT_RESIDUAL_PRODUCT: f64 = f64::MIN_POSITIVE * ((1_u64 << 54) as f64);
    let residual = (p.abs() >= MIN_EXACT_RESIDUAL_PRODUCT).then(|| a.mul_add(b, -p));
    rounded(p, residual)
}

fn quotient(a: f64, b: f64) -> Check<Interval> {
    let q = a / b;
    if q.is_finite() && product(q, b)? == point(a) {
        return Ok(point(q));
    }
    rounded(q, None)
}

fn root(a: f64) -> Check<Interval> {
    let r = a.sqrt();
    if r.is_finite() && product(r, r)? == point(a) {
        return Ok(point(r));
    }
    rounded(r, None)
}

impl Interval {
    fn valid(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi
    }

    fn checked(self) -> Check<Self> {
        self.valid().then_some(self).ok_or(Reason::Arithmetic)
    }

    pub(crate) fn plus(self, b: Self) -> Check<Self> {
        Ok(Self {
            lo: sum(self.lo, b.lo)?.lo,
            hi: sum(self.hi, b.hi)?.hi,
        })
    }

    pub(crate) fn minus(self, b: Self) -> Check<Self> {
        self.plus(Self {
            lo: -b.hi,
            hi: -b.lo,
        })
    }

    pub(crate) fn times(self, b: Self) -> Check<Self> {
        let mut out = product(self.lo, b.lo)?;
        for (a, b) in [(self.lo, b.hi), (self.hi, b.lo), (self.hi, b.hi)] {
            let p = product(a, b)?;
            out.lo = out.lo.min(p.lo);
            out.hi = out.hi.max(p.hi);
        }
        Ok(out)
    }

    pub(crate) fn over_positive(self, b: Self) -> Check<Self> {
        if b.lo <= 0.0 {
            return Err(Reason::Arithmetic);
        }
        Ok(Self {
            lo: quotient(self.lo, if self.lo < 0.0 { b.lo } else { b.hi })?.lo,
            hi: quotient(self.hi, if self.hi < 0.0 { b.hi } else { b.lo })?.hi,
        })
    }

    fn sqrt(self) -> Check<Self> {
        Ok(Self {
            lo: root(self.lo)?.lo,
            hi: root(self.hi)?.hi,
        })
    }

    fn fixed_sign(self) -> bool {
        self.lo >= 0.0 || self.hi <= 0.0
    }

    fn hull(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    fn inside(self, band: Self) -> bool {
        self.lo >= band.lo && self.hi <= band.hi
    }
}

fn covers(spans: impl Iterator<Item = [f64; 2]>, start: f64, end: f64) -> bool {
    let mut boundary = start;
    for [left, right] in spans {
        if left != boundary || !right.is_finite() || right <= left {
            return false;
        }
        boundary = right;
    }
    boundary == end
}

#[derive(Debug, Clone, Copy)]
pub struct CubicProblem<'a> {
    pub grid: &'a [f64],
    pub x: &'a [f64],
    pub endpoint_x: [[f64; 2]; 2],
    pub path: &'a crate::cubic::CubicPath,
    pub limits: &'a [Vec<Limits>],
}

struct Clock<'a> {
    grid: &'a [f64],
    x: &'a [f64],
    endpoint_x: [[f64; 2]; 2],
    solver: Option<SolverClock<'a>>,
}

#[derive(Clone, Copy)]
enum Pieces<'a> {
    Power(&'a [Piece]),
    Cubic(&'a [crate::cubic::Span], usize),
}

impl Pieces<'_> {
    fn span(self, i: usize) -> [f64; 2] {
        match self {
            Self::Power(p) => p[i].span,
            Self::Cubic(p, _) => p[i].bounds(),
        }
    }

    fn valid(self, start: f64, end: f64) -> bool {
        match self {
            Self::Power(p) => {
                covers(p.iter().map(|p| p.span), start, end)
                    && p.iter().all(|p| {
                        p.origin.is_finite()
                            && !p.coefficients.is_empty()
                            && p.coefficients.iter().all(|v| v.is_finite())
                    })
            }
            Self::Cubic(p, _) => p[0].bounds()[0] == start && p[p.len() - 1].bounds()[1] == end,
        }
    }

    fn jet(self, i: usize, s: Interval) -> Check<[Interval; 3]> {
        match self {
            Self::Power(p) => jet(&p[i].coefficients, s.minus(point(p[i].origin))?),
            Self::Cubic(p, axis) => {
                let values = if s.lo == s.hi {
                    p[i].point(axis, s.lo)
                } else {
                    p[i].restrict(axis, [s.lo, s.hi])
                        .map(|jets| jets.rows.map(|row| row.hull()))
                };
                Ok(values.map_err(|_| Reason::Arithmetic)?.map(Interval::from))
            }
        }
    }

    fn continuity(self, i: usize) -> [bool; 2] {
        match self {
            Self::Power(p) => {
                [p[i - 1].origin == p[i].origin && p[i - 1].coefficients == p[i].coefficients; 2]
            }
            Self::Cubic(p, _) => {
                [0, 1].map(|order| p[i - 1].join_after().is_some_and(|j| j.continuous(order)))
            }
        }
    }
}

impl Clock<'_> {
    fn validate<'a>(
        &self,
        axes: impl ExactSizeIterator<Item = (Pieces<'a>, &'a [Limits])>,
    ) -> Check<()> {
        let n = self.grid.len();
        if n < 2
            || axes.len() == 0
            || self.x.len() != n
            || !self.grid.iter().chain(self.x).all(|v| v.is_finite())
            || !self.grid.windows(2).all(|w| w[0] < w[1])
            || !self
                .endpoint_x
                .iter()
                .all(|&b| b[0].is_finite() && b[0] >= 0. && b[1] >= b[0])
            || self.solver.is_some_and(|c| {
                c.u.len() != n - 1
                    || !c.u.iter().all(|u| u.is_finite())
                    || !c.total_time.is_finite()
                    || c.total_time <= 0.
            })
        {
            return Err(Reason::InvalidInput);
        }
        let (start, end) = (self.grid[0], self.grid[n - 1]);
        for (pieces, limits) in axes {
            if !pieces.valid(start, end)
                || !covers(limits.iter().map(|l| l.span), start, end)
                || !limits.iter().all(|l| {
                    [l.position, l.velocity, l.acceleration]
                        .into_iter()
                        .all(|b| Interval::from(b).valid())
                })
            {
                return Err(Reason::InvalidInput);
            }
        }
        Ok(())
    }
}

struct Stage {
    left: f64,
    right: f64,
    x: f64,
    y: f64,
    u: Interval,
    duration: Interval,
    twice_h: Interval,
    delta: Interval,
}

impl Stage {
    fn new(p: &Clock<'_>, i: usize) -> Check<Self> {
        let (left, right) = (p.grid[i], p.grid[i + 1]);
        let (x, y) = (p.x[i], p.x[i + 1]);
        if x == 0.0 && y == 0.0 {
            return Err(Reason::ConsecutiveStops);
        }
        let twice_h = point(right).minus(point(left))?.times(point(2.0))?;
        let delta = point(y).minus(point(x))?;
        let u = delta.over_positive(twice_h)?;
        let duration = twice_h.over_positive(root(x)?.plus(root(y)?)?)?;
        if duration.lo <= 0.0 {
            return Err(Reason::Arithmetic);
        }
        Ok(Self {
            left,
            right,
            x,
            y,
            u,
            duration,
            twice_h,
            delta,
        })
    }

    fn squared_speed(&self, s: Interval) -> Check<Interval> {
        if s == point(self.left) {
            return Ok(point(self.x));
        }
        if s == point(self.right) {
            return Ok(point(self.y));
        }
        let affine = s
            .minus(point(self.left))?
            .times(self.u)?
            .times(point(2.0))?
            .plus(point(self.x))?;
        Interval {
            lo: affine.lo.max(self.x.min(self.y)),
            hi: affine.hi.min(self.x.max(self.y)),
        }
        .checked()
    }
}

fn jet(coeff: &[f64], t: Interval) -> Check<[Interval; 3]> {
    let [mut q, mut d, mut e] = [point(0.0); 3];
    for &a in coeff.iter().rev() {
        e = e.times(t)?.plus(d.times(point(2.0))?)?;
        d = d.times(t)?.plus(q)?;
        q = q.times(t)?.plus(point(a))?;
    }
    Ok([q, d, e])
}

#[derive(Clone, Copy)]
struct Location {
    stage: usize,
    piece: Option<usize>,
    limit: Option<usize>,
    axis: Option<usize>,
}

impl Location {
    fn witness(
        self,
        s: f64,
        quantity: Quantity,
        value: Interval,
        allowed: Interval,
    ) -> Check<Option<Witness>> {
        let margin_lower = if value.hi < allowed.lo {
            sum(allowed.lo, -value.hi)?.lo
        } else if value.lo > allowed.hi {
            sum(value.lo, -allowed.hi)?.lo
        } else {
            return Ok(None);
        };
        Ok(Some(Witness {
            quantity,
            s,
            stage: self.stage,
            piece: self.piece,
            limit: self.limit,
            axis: self.axis,
            value,
            allowed,
            margin_lower,
        }))
    }
}

struct Cell<'a> {
    stage: &'a Stage,
    pieces: Pieces<'a>,
    index: usize,
    limits: &'a Limits,
    location: Location,
}

impl Cell<'_> {
    fn bounds(&self, s: Interval) -> Check<(bool, Option<Witness>)> {
        let x = self.stage.squared_speed(s)?;
        let speed = x.sqrt()?;
        let mut safe = true;
        let [mut q, mut d, e] = self.pieces.jet(self.index, s)?;
        if s.lo < s.hi
            && !q.inside(self.limits.position.into())
            && (d.fixed_sign() || e.fixed_sign())
        {
            let at = |s| self.pieces.jet(self.index, point(s));
            let [ql, dl, _] = at(s.lo)?;
            let [qr, dr, _] = at(s.hi)?;
            if e.fixed_sign() {
                d = dl.hull(dr);
            }
            if d.fixed_sign() {
                q = ql.hull(qr);
            }
        }
        let v = d.times(speed)?;
        let a = e.times(x)?.plus(d.times(self.stage.u)?)?;
        for (quantity, value, band) in [
            (Quantity::Position, q, self.limits.position),
            (Quantity::Velocity, v, self.limits.velocity),
            (Quantity::Acceleration, a, self.limits.acceleration),
        ] {
            let allowed = Interval::from(band);
            if !value.inside(allowed) {
                safe = false;
                if s.lo == s.hi {
                    if let Some(w) = self.location.witness(s.lo, quantity, value, allowed)? {
                        return Ok((false, Some(w)));
                    }
                }
            }
        }
        Ok((safe, None))
    }

    fn join(&self, unresolved: &mut Option<Reason>) -> Check<Option<Witness>> {
        let [position, tangent] = self.pieces.continuity(self.index);
        if position && tangent {
            return Ok(None);
        }
        let s = self.pieces.span(self.index)[0];
        let speed = self.stage.squared_speed(point(s))?.sqrt()?;
        let [q0, d0, _] = self.pieces.jet(self.index - 1, point(s))?;
        let [q1, d1, _] = self.pieces.jet(self.index, point(s))?;
        for (kind, proved, left, right, scale) in [
            (Quantity::PositionJump, position, q0, q1, point(1.)),
            (Quantity::VelocityJump, tangent, d0, d1, speed),
        ] {
            if proved || scale == point(0.) {
                continue;
            }
            let delta = right.minus(left)?.times(scale)?;
            if let Some(w) = self.location.witness(s, kind, delta, point(0.))? {
                return Ok(Some(w));
            }
            if delta != point(0.) {
                *unresolved = Some(Reason::Equality);
            }
        }
        Ok(None)
    }

    fn verify(
        &self,
        budget: Budget,
        cells: &mut usize,
        unresolved: &mut Option<Reason>,
    ) -> Check<Option<Witness>> {
        let domain = Interval {
            lo: self
                .stage
                .left
                .max(self.pieces.span(self.index)[0])
                .max(self.limits.span[0]),
            hi: self
                .stage
                .right
                .min(self.pieces.span(self.index)[1])
                .min(self.limits.span[1]),
        };
        let mut stack = vec![(domain, 0)];
        while let Some((range, depth)) = stack.pop() {
            if *cells >= budget.max_cells {
                return Err(Reason::CellBudget);
            }
            *cells += 1;
            if self.bounds(range)?.0 {
                continue;
            }
            let mid = range.lo.midpoint(range.hi);
            for s in [range.lo, range.hi, mid] {
                if let Some(w) = self.bounds(point(s))?.1 {
                    return Ok(Some(w));
                }
            }
            if depth >= budget.max_depth {
                unresolved.get_or_insert(Reason::DepthLimit);
            } else if mid <= range.lo || mid >= range.hi {
                unresolved.get_or_insert(Reason::NoInteriorFloat);
            } else {
                stack.push((
                    Interval {
                        lo: mid,
                        hi: range.hi,
                    },
                    depth + 1,
                ));
                stack.push((
                    Interval {
                        lo: range.lo,
                        hi: mid,
                    },
                    depth + 1,
                ));
            }
        }
        Ok(None)
    }
}

fn run<'a>(
    p: &Clock<'_>,
    axes: impl ExactSizeIterator<Item = (Pieces<'a>, &'a [Limits])> + Clone,
    budget: Budget,
    report: &mut Report,
) -> Check<Verdict> {
    if !supported_arithmetic() {
        return Err(Reason::Arithmetic);
    }
    p.validate(axes.clone())?;
    let last = p.grid.len() - 1;
    for (i, &x) in p.x.iter().enumerate() {
        let (kind, band) = if x < 0. {
            (
                Quantity::SquaredSpeed,
                Interval {
                    lo: 0.,
                    hi: f64::MAX,
                },
            )
        } else if i == 0 || i == last {
            (
                Quantity::EndpointSquaredSpeed,
                Interval::from(p.endpoint_x[usize::from(i == last)]),
            )
        } else {
            continue;
        };
        let location = Location {
            stage: i.min(last - 1),
            piece: None,
            limit: None,
            axis: None,
        };
        if let Some(w) = location.witness(p.grid[i], kind, point(x), band)? {
            return Ok(Verdict::Violated(w));
        }
    }
    let mut duration = point(0.0);
    let mut residuals = Vec::new();
    let mut stages = Vec::with_capacity(last);
    for i in 0..last {
        let stage = Stage::new(p, i)?;
        duration = duration.plus(stage.duration)?;
        if let Some(solver) = p.solver {
            residuals.push(
                stage
                    .delta
                    .minus(stage.twice_h.times(point(solver.u[i]))?)?,
            );
        }
        stages.push(stage);
    }
    report.nodal_duration = Some(duration);
    if let Some(solver) = p.solver {
        report.solver_residuals = Some(Residuals {
            delta_x_minus_two_h_u: residuals,
            solver_minus_nodal_time: point(solver.total_time).minus(duration)?,
        });
    }
    let mut unresolved = None;
    for (axis, (pieces, bands)) in axes.enumerate() {
        let (mut i, mut j, mut k) = (0, 0, 0);
        while i < stages.len() {
            let stage = &stages[i];
            let span = pieces.span(j);
            let limits = &bands[k];
            let cell = Cell {
                stage,
                pieces,
                index: j,
                limits,
                location: Location {
                    stage: i,
                    piece: Some(j),
                    limit: Some(k),
                    axis: Some(axis),
                },
            };
            if j > 0 && span[0] >= stage.left && span[0] >= limits.span[0] {
                if let Some(w) = cell.join(&mut unresolved)? {
                    return Ok(Verdict::Violated(w));
                }
            }
            if let Some(w) = cell.verify(budget, &mut report.cells, &mut unresolved)? {
                return Ok(Verdict::Violated(w));
            }
            let end = stage.right.min(span[1]).min(limits.span[1]);
            if stage.right == end {
                i += 1;
            }
            if span[1] == end {
                j += 1;
            }
            if limits.span[1] == end {
                k += 1;
            }
        }
    }
    Ok(unresolved.map_or(Verdict::VerifiedNodal, Verdict::Inconclusive))
}

pub(crate) fn supported_arithmetic() -> bool {
    use std::hint::black_box;
    let half = black_box(0.5);
    let tiny = black_box(f64::MIN_POSITIVE) * half;
    let tie = black_box(f64::EPSILON) * half;
    tiny.to_bits() == 1 << 51
        && black_box(tiny) * black_box(2.) == f64::MIN_POSITIVE
        && black_box(1.) + tie == 1.
        && black_box(1_f64.next_up()) + tie == 1_f64.next_up().next_up()
}

#[doc = "Checks only the exact-real nodal interpolant described by [crate::joint_candidate::generate_and_verify]. Optional solver data are diagnostics. Endpoint upper bounds may be +infinity. Requires strict IEEE binary64 with gradual underflow and ties to even throughout."]
pub fn verify_nodal(problem: &Problem<'_>, budget: Budget) -> Report {
    let clock = Clock {
        grid: problem.grid,
        x: problem.x,
        endpoint_x: problem.endpoint_x,
        solver: problem.solver,
    };
    verify(
        clock,
        problem
            .joints
            .iter()
            .map(|j| (Pieces::Power(&j.pieces), j.limits.as_slice())),
        budget,
    )
}

pub fn verify_cubic(problem: &CubicProblem<'_>, budget: Budget) -> Report {
    let clock = Clock {
        grid: problem.grid,
        x: problem.x,
        endpoint_x: problem.endpoint_x,
        solver: None,
    };
    if problem.path.axes() != problem.limits.len() {
        return invalid_report();
    }
    verify(
        clock,
        problem
            .limits
            .iter()
            .enumerate()
            .map(|(axis, l)| (Pieces::Cubic(problem.path.spans(), axis), l.as_slice())),
        budget,
    )
}

fn invalid_report() -> Report {
    Report {
        nodal_verdict: Verdict::Inconclusive(Reason::InvalidInput),
        nodal_duration: None,
        solver_residuals: None,
        cells: 0,
    }
}

fn verify<'a>(
    clock: Clock<'_>,
    axes: impl ExactSizeIterator<Item = (Pieces<'a>, &'a [Limits])> + Clone,
    budget: Budget,
) -> Report {
    let mut report = invalid_report();
    report.nodal_verdict =
        run(&clock, axes, budget, &mut report).unwrap_or_else(Verdict::Inconclusive);
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUDGET: Budget = Budget {
        max_cells: 4096,
        max_depth: 20,
    };
    const WIDE: [f64; 2] = [-100., 100.];

    fn piece(left: f64, right: f64, coefficients: &[f64]) -> Piece {
        Piece {
            span: [left, right],
            origin: left,
            coefficients: coefficients.to_vec(),
        }
    }

    fn limits(span: [f64; 2]) -> Limits {
        Limits {
            span,
            position: WIDE,
            velocity: WIDE,
            acceleration: WIDE,
        }
    }

    fn joint(pieces: impl Into<Vec<Piece>>) -> Joint {
        Joint {
            pieces: pieces.into(),
            limits: vec![limits([0., 1.])],
        }
    }

    fn unit(joints: &[Joint]) -> Problem<'_> {
        Problem {
            grid: &[0., 1.],
            x: &[1., 1.],
            endpoint_x: [[1.; 2]; 2],
            joints,
            solver: None,
        }
    }

    fn verdict(p: &Problem<'_>) -> Verdict {
        verify_nodal(p, BUDGET).nodal_verdict
    }

    fn violation(p: &Problem<'_>, kind: Quantity) -> Witness {
        let Verdict::Violated(w) = verdict(p) else {
            panic!("expected {kind:?}")
        };
        assert_eq!(w.quantity, kind);
        assert!(w.margin_lower > 0.);
        assert!(w.value.lo > w.allowed.hi || w.value.hi < w.allowed.lo);
        w
    }

    #[test]
    fn solver_residuals_do_not_certify_packed_clocks() {
        let mut pieces = [joint([piece(0., 1., &[0., 1.])])];
        pieces[0].limits[0].acceleration[1] = 5e-9;
        for (u, total_time) in [(1e-8, 1.), (0., 1.01), (0., 1.)] {
            let clock = [u];
            let p = Problem {
                solver: Some(SolverClock {
                    u: &clock,
                    total_time,
                }),
                ..unit(&pieces)
            };
            let report = verify_nodal(&p, BUDGET);
            assert_eq!(report.nodal_verdict, Verdict::VerifiedNodal);
            assert_eq!(report.nodal_duration, Some(point(1.)));
            let r = report.solver_residuals.unwrap();
            assert_eq!(r.delta_x_minus_two_h_u, [point(-2. * u)]);
            assert_eq!(r.solver_minus_nodal_time, point(total_time - 1.));
            if u != 0. || total_time != 1. {
                let t = total_time - 1e-9;
                assert!(t + 0.5 * u * t * t > 1.);
                assert!(u > pieces[0].limits[0].acceleration[1] || total_time > 1.);
            }
        }
    }

    #[test]
    fn adaptive_proof_and_strict_interior_witness() {
        let mut pieces = [joint([piece(0., 1., &[0., 4., -4.])])];
        pieces[0].limits[0].position[1] = 1.;
        let report = verify_nodal(&unit(&pieces), BUDGET);
        assert_eq!(report.nodal_verdict, Verdict::VerifiedNodal);
        assert!(report.cells > 1);
        for (budget, reason) in [
            (
                Budget {
                    max_cells: 1,
                    ..BUDGET
                },
                Reason::CellBudget,
            ),
            (
                Budget {
                    max_depth: 0,
                    ..BUDGET
                },
                Reason::DepthLimit,
            ),
        ] {
            assert_eq!(
                verify_nodal(&unit(&pieces), budget).nodal_verdict,
                Verdict::Inconclusive(reason)
            );
        }
        pieces[0].limits[0].position[1] = 0.875;
        let w = violation(&unit(&pieces), Quantity::Position);
        assert_eq!((w.s, w.margin_lower), (0.5, 0.125));
    }

    #[test]
    fn off_center_maximum_requires_refinement() {
        let mut joints = [joint([piece(0., 1., &[0., 0.9375, 0.75, -1.])])];
        joints[0].limits[0].velocity[1] = 1.0625;
        let p = unit(&joints);
        let shallow = verify_nodal(
            &p,
            Budget {
                max_depth: 0,
                ..BUDGET
            },
        );
        assert_eq!(
            shallow.nodal_verdict,
            Verdict::Inconclusive(Reason::DepthLimit)
        );
        let w = violation(&p, Quantity::Velocity);
        assert_eq!((w.s, w.margin_lower), (0.25, 0.0625));
    }

    #[test]
    fn signed_velocity_and_local_origin() {
        let mut joints = [
            joint([piece(0., 1., &[0.])]),
            joint([piece(0., 1., &[2., -2.])]),
        ];
        joints[1].pieces[0].origin = -1.;
        joints[1].limits[0].position = [-2., 0.];
        joints[1].limits[0].velocity = [-1., 3.];
        let w = violation(&unit(&joints), Quantity::Velocity);
        assert_eq!((w.axis, w.margin_lower), (Some(1), 1.));
        joints[1].limits[0].velocity = [-2.; 2];
        assert_eq!(verdict(&unit(&joints)), Verdict::VerifiedNodal);
    }

    #[test]
    fn joins_require_equality_and_allow_tangent_jump_at_rest() {
        let mut joints = [joint([
            piece(0., 0.5, &[0., 1.]),
            piece(0.5, 1., &[0.5, -1.]),
        ])];
        let w = violation(&unit(&joints), Quantity::VelocityJump);
        assert_eq!((w.piece, w.s, w.margin_lower), (Some(1), 0.5, 2.));
        let stopped = |joints: &[Joint]| {
            verdict(&Problem {
                grid: &[0., 0.5, 1.],
                x: &[1., 0., 1.],
                ..unit(joints)
            })
        };
        assert_eq!(stopped(&joints), Verdict::VerifiedNodal);
        joints[0].pieces[1].coefficients[0] = 0.25;
        assert!(matches!(
            stopped(&joints),
            Verdict::Violated(Witness {
                quantity: Quantity::PositionJump,
                ..
            })
        ));
        let uncertain = [joint([
            piece(0., 0.1, &[0., 0.1]),
            piece(0.1, 1., &[0.1 * 0.1, 0.1]),
        ])];
        assert_eq!(
            verdict(&unit(&uncertain)),
            Verdict::Inconclusive(Reason::Equality)
        );
    }

    #[test]
    fn both_sides_at_independent_clock_path_and_limit_boundaries() {
        let mut joints = [
            joint([piece(0., 1., &[0.])]),
            joint([piece(0., 0.25, &[0., 1.]), piece(0.25, 1., &[0.25, 1.])]),
        ];
        joints[1].limits = vec![limits([0., 0.375]), limits([0.375, 1.])];
        joints[1].limits[1].acceleration[1] = 2.;
        let p = Problem {
            grid: &[0., 0.5, 1.],
            x: &[1., 1., 4.],
            endpoint_x: [[1.; 2], [3., 5.]],
            ..unit(&joints)
        };
        let w = violation(&p, Quantity::Acceleration);
        assert_eq!(
            (w.s, w.stage, w.piece, w.limit, w.margin_lower),
            (0.5, 1, Some(1), Some(1), 1.)
        );
        joints[1].limits[0].position[1] = 0.3;
        let w = violation(&unit(&joints), Quantity::Position);
        assert_eq!((w.s, w.limit), (0.375, Some(0)));
        joints[1].limits[0].position = WIDE;
        joints[1].limits[1].position[0] = 0.4;
        let w = violation(&unit(&joints), Quantity::Position);
        assert_eq!((w.s, w.limit), (0.375, Some(1)));
        joints[1].limits[1].span[0] = 0.4;
        assert_eq!(
            verdict(&unit(&joints)),
            Verdict::Inconclusive(Reason::InvalidInput)
        );
    }

    #[test]
    fn coincident_boundaries_pair_each_acceleration_with_its_own_band() {
        let mut joints = [joint([
            piece(0., 0.5, &[0., 1.]),
            piece(0.5, 1., &[0.5, 1.]),
        ])];
        joints[0].limits = vec![limits([0., 0.5]), limits([0.5, 1.])];
        joints[0].limits[0].acceleration = [1.; 2];
        joints[0].limits[1].acceleration = [-1.; 2];
        let check = |joints: &[Joint]| {
            verdict(&Problem {
                grid: &[0., 0.5, 1.],
                x: &[1., 2., 1.],
                ..unit(joints)
            })
        };
        assert_eq!(check(&joints), Verdict::VerifiedNodal);
        joints[0].pieces[1].coefficients[1] = 2.;
        assert!(matches!(
            check(&joints),
            Verdict::Violated(Witness {
                quantity: Quantity::VelocityJump,
                ..
            })
        ));
    }

    #[test]
    fn chain_rule_and_inexact_duration() {
        let mut pieces = [joint([piece(0., 1., &[0., 0., 1.])])];
        pieces[0].limits[0].acceleration[1] = 10.;
        let p = Problem {
            x: &[1., 4.],
            endpoint_x: [[1.; 2], [4.; 2]],
            ..unit(&pieces)
        };
        let w = violation(&p, Quantity::Acceleration);
        assert_eq!((w.s, w.value), (1., point(11.)));
        let duration = verify_nodal(&p, BUDGET).nodal_duration.unwrap();
        assert!(duration.lo <= 2. / 3. && duration.hi > 2. / 3.);
    }

    #[test]
    fn invalid_coverage_and_nonfinite_inputs_fail_closed() {
        let line = piece(0., 1., &[0., 1.]);
        for pieces in [
            vec![],
            vec![piece(0., 1., &[])],
            vec![piece(0., 1., &[f64::NAN])],
            vec![piece(0., 0.4, &[0.]), piece(0.5, 1., &[0.])],
            vec![piece(0., 0.6, &[0.]), piece(0.5, 1., &[0.])],
            vec![piece(0.5, 1., &[0.]), piece(0., 0.5, &[0.])],
            vec![piece(0., 0.5, &[0.])],
        ] {
            assert_eq!(
                verdict(&unit(&[joint(pieces)])),
                Verdict::Inconclusive(Reason::InvalidInput)
            );
        }
        let pieces = [joint([line])];
        for p in [
            Problem {
                grid: &[0., 0.],
                ..unit(&pieces)
            },
            Problem {
                x: &[1.],
                ..unit(&pieces)
            },
            Problem {
                x: &[1., f64::INFINITY],
                ..unit(&pieces)
            },
            Problem {
                solver: Some(SolverClock {
                    u: &[],
                    total_time: 1.,
                }),
                ..unit(&pieces)
            },
        ] {
            assert_eq!(verdict(&p), Verdict::Inconclusive(Reason::InvalidInput));
        }
        let mut huge = [joint([piece(0., 1., &[f64::MAX, f64::MAX])])];
        huge[0].pieces[0].origin = -1.;
        assert_eq!(
            verdict(&unit(&huge)),
            Verdict::Inconclusive(Reason::Arithmetic)
        );
    }

    #[test]
    fn nodal_conditions() {
        let pieces = [joint([piece(0., 1., &[0.])])];
        for x in [&[-1., 1.], &[1., -1.]] {
            violation(&Problem { x, ..unit(&pieces) }, Quantity::SquaredSpeed);
        }
        for endpoint_x in [[[0.; 2], [1.; 2]], [[1.; 2], [0.; 2]]] {
            violation(
                &Problem {
                    endpoint_x,
                    ..unit(&pieces)
                },
                Quantity::EndpointSquaredSpeed,
            );
        }
        assert_eq!(
            verdict(&Problem {
                x: &[0., 0.],
                endpoint_x: [[0.; 2]; 2],
                ..unit(&pieces)
            }),
            Verdict::Inconclusive(Reason::ConsecutiveStops)
        );
    }
}

#[cfg(test)]
mod cubic_tests;
