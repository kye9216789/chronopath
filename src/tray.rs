pub mod dynamics;
pub mod kinematics;
pub mod serial;

use crate::{
    bernstein::{Bernstein, Error, Interval as I},
    grid::ReachGrid,
    reachability::{Interval, Status},
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    pub stage: usize,
    pub piece: usize,
    pub closed: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct Affine {
    pub u: [f64; 2],
    pub x: [f64; 2],
    pub bias: [f64; 2],
}

#[derive(Debug)]
pub struct Enclosure {
    pub cell: Cell,
    pub cup_xyz_newtons: [Affine; 3],
    pub torque_nm: Vec<Affine>,
    pub mu: [f64; 2],
}

pub enum Evidence {
    ValidatedInterval(Enclosure),
    RigorousRemainderIncluded(Enclosure),
    Unsupported,
}

pub trait CupFrameProvider {
    fn enclose_closed(&self, cell: Cell) -> Evidence;
}

#[derive(Debug)]
pub struct Tray<'a> {
    pub nodes: &'a [f64],
    pub piece_edges: &'a [f64],
    pub normal_newtons: [f64; 2],
    pub torque_nm: &'a [[f64; 2]],
    pub start_x: f64,
    pub end_x: f64,
    pub max_x: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Constraint {
    Normal,
    CircleSquared,
    Torque(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Failure {
    Unsupported,
    InvalidClock,
    Inconclusive,
    Witness {
        cell: Cell,
        constraint: Constraint,
        range: [f64; 2],
        stage_x: [f64; 2],
    },
}

use Failure::{Inconclusive, Unsupported};
type Result<T> = std::result::Result<T, Failure>;

impl From<Error> for Failure {
    fn from(_: Error) -> Self {
        Inconclusive
    }
}

fn interval([lo, hi]: [f64; 2]) -> Result<I> {
    if lo.is_finite() && hi.is_finite() && lo <= hi {
        Ok(I(lo, hi))
    } else {
        Err(Unsupported)
    }
}

type Form = [I; 3];

impl Affine {
    fn form(self) -> Result<Form> {
        Ok([interval(self.u)?, interval(self.x)?, interval(self.bias)?])
    }
}

struct Loads {
    force: [Form; 3],
    torque: Vec<Form>,
    mu: I,
}

impl Tray<'_> {
    fn loads(&self, provider: &impl CupFrameProvider, cell: Cell) -> Result<Loads> {
        let e = match provider.enclose_closed(cell) {
            Evidence::ValidatedInterval(e) | Evidence::RigorousRemainderIncluded(e) => e,
            Evidence::Unsupported => return Err(Unsupported),
        };
        self.validate_loads(cell, e)
    }

    fn validate_loads(&self, cell: Cell, e: Enclosure) -> Result<Loads> {
        if e.cell != cell || e.torque_nm.len() != self.torque_nm.len() || e.mu[0] < 0. {
            return Err(Unsupported);
        }
        let [a, b, c] = e.cup_xyz_newtons;
        Ok(Loads {
            force: [a.form()?, b.form()?, c.form()?],
            torque: e
                .torque_nm
                .into_iter()
                .map(Affine::form)
                .collect::<Result<_>>()?,
            mu: interval(e.mu)?,
        })
    }

    fn validate_limits(&self) -> Result<()> {
        if interval(self.normal_newtons)?.0 < 0.
            || self.torque_nm.is_empty()
            || self.torque_nm.iter().any(|&limit| interval(limit).is_err())
        {
            return Err(Unsupported);
        }
        Ok(())
    }

    fn partition(&self) -> Result<Vec<Cell>> {
        self.validate_limits()?;
        for edges in [self.nodes, self.piece_edges] {
            if edges.len() < 2
                || edges.iter().any(|s| !s.is_finite())
                || edges.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(Unsupported);
            }
        }
        if self.nodes.first() != self.piece_edges.first()
            || self.nodes.last() != self.piece_edges.last()
            || !self.max_x.is_finite()
            || ![self.start_x, self.end_x]
                .iter()
                .all(|x| (0.0..=self.max_x).contains(x))
        {
            return Err(Unsupported);
        }
        let mut cells = Vec::new();
        let mut piece = 0;
        for (stage, w) in self.nodes.windows(2).enumerate() {
            let mut a = w[0];
            while a < w[1] {
                let b = w[1].min(self.piece_edges[piece + 1]);
                cells.push(Cell {
                    stage,
                    piece,
                    closed: [a, b],
                });
                if b == self.piece_edges[piece + 1] {
                    piece += 1;
                }
                a = b;
            }
        }
        Ok(cells)
    }
}

impl Cell {
    fn split(self) -> Option<[Self; 2]> {
        let [a, b] = self.closed;
        let mid = a.midpoint(b);
        (a < mid && mid < b).then_some([
            Self {
                closed: [a, mid],
                ..self
            },
            Self {
                closed: [mid, b],
                ..self
            },
        ])
    }
}

fn combine(f: Form, g: Form, weight: I) -> Result<Form> {
    let mut out = f;
    for i in 0..3 {
        out[i] = f[i].add(g[i].mul(weight)?)?;
    }
    Ok(out)
}

struct StageRows<'a> {
    grid: &'a mut ReachGrid,
    stage: usize,
    offset: I,
    span_ratio: I,
}

impl StageRows<'_> {
    fn upper(&mut self, [a, b, c]: Form, limit: f64) -> Result<()> {
        let slope = a.add(b.mul(self.offset)?)?.mul(self.span_ratio)?;
        let rhs = I::point(limit)?.sub(c)?.0;
        const LP_HEADROOM: f64 = 64. * f64::EPSILON;
        let rhs = rhs - LP_HEADROOM * rhs.abs();
        let floor = f64::EPSILON * slope.0.abs().max(slope.1.abs()).max(1.);
        let upper = |value: f64| {
            if value.abs() >= floor || value == 0. {
                value
            } else if value < 0. {
                0.
            } else {
                floor
            }
        };
        let lo = -upper(-slope.0);
        let hi = upper(slope.1);
        for signed in [lo, hi] {
            self.grid
                .add(self.stage, signed, b.1, f64::NEG_INFINITY, rhs)
                .map_err(|_| Inconclusive)?;
            if lo == hi {
                break;
            }
        }
        Ok(())
    }

    fn band(&mut self, f: Form, [lo, hi]: [f64; 2]) -> Result<()> {
        self.upper(f, hi)?;
        self.upper(f.map(|I(a, b)| I(-b, -a)), -lo)
    }

    fn polygon(&mut self, [tx, ty, n]: [Form; 3], mu: I) -> Result<()> {
        const COS_PI_OVER_8_LO: f64 = 0.9238795325112866;
        const SQRT_2_COS_PI_OVER_8_LO: f64 = 1.3065629648763764;
        for [dx, dy] in [[1, 0], [0, 1], [1, 1], [1, -1]] {
            let scale = if dx * dy == 0 {
                COS_PI_OVER_8_LO
            } else {
                SQRT_2_COS_PI_OVER_8_LO
            };
            let normal = I::point(-scale)?.mul(I::point(mu.0)?)?;
            let tangent = combine(
                if dx == 0 { [I(0., 0.); 3] } else { tx },
                ty,
                I::point(dy as f64)?,
            )?;
            for face in [tangent, tangent.map(|I(a, b)| I(-b, -a))] {
                self.upper(combine(face, n, normal)?, 0.)?;
            }
        }
        Ok(())
    }
}

impl Tray<'_> {
    fn add_rows(&self, grid: &mut ReachGrid, cell: Cell, loads: Loads) -> Result<()> {
        let i = cell.stage;
        let left = I::point(self.nodes[i])?;
        let width = I::point(self.nodes[i + 1])?.sub(left)?;
        let rounded = I::point(self.nodes[i + 1] - self.nodes[i])?;
        let span_ratio = rounded.div_positive(width)?;
        let [a, b] = cell.closed;
        let offset = I(a, b).sub(left)?.mul(I::point(2.)?)?;
        let mut rows = StageRows {
            grid,
            stage: i,
            offset,
            span_ratio,
        };
        rows.band(loads.force[2], self.normal_newtons)?;
        rows.polygon(loads.force, loads.mu)?;
        for (f, &bounds) in loads.torque.into_iter().zip(self.torque_nm) {
            rows.band(f, bounds)?;
        }
        Ok(())
    }

    pub fn solve(
        &self,
        provider: &impl CupFrameProvider,
        lp_depth: u8,
        check_depth: u8,
    ) -> Result<Vec<f64>> {
        let cells = self.partition()?;
        let mut grid = ReachGrid::new(self.nodes).map_err(|_| Unsupported)?;
        for i in 0..self.nodes.len() {
            grid.add(i, 0., 1., 0., self.max_x)
                .map_err(|_| Inconclusive)?;
        }
        let mut remaining = MAX_CELLS;
        for root in cells {
            let mut stack = vec![(root, lp_depth)];
            while let Some((cell, depth)) = stack.pop() {
                if depth > 0 {
                    if let Some(children) = cell.split() {
                        stack.extend(children.map(|c| (c, depth - 1)));
                        continue;
                    }
                }
                remaining = remaining.checked_sub(1).ok_or(Inconclusive)?;
                let loads = self.loads(provider, cell)?;
                self.add_rows(&mut grid, cell, loads)?;
            }
        }
        let fixed = |x| Interval { lo: x, hi: x };
        let candidate = grid
            .reachability(fixed(self.start_x), fixed(self.end_x))
            .map_err(|_| Inconclusive)?;
        if candidate.status != Status::Ok {
            return Err(Inconclusive);
        }
        self.verify(provider, &candidate.x, check_depth)
            .map_err(|failure| match failure {
                Failure::InvalidClock => Inconclusive,
                other => other,
            })?;
        Ok(candidate.x)
    }

    pub fn verify(&self, provider: &impl CupFrameProvider, x: &[f64], depth: u8) -> Result<()> {
        self.verify_with(x, depth, |cell| self.loads(provider, cell))
    }

    fn verify_with(
        &self,
        x: &[f64],
        depth: u8,
        loads_for: impl Fn(Cell) -> Result<Loads>,
    ) -> Result<()> {
        let cells = self.partition()?;
        if x.len() != self.nodes.len()
            || x[0] != self.start_x
            || x[x.len() - 1] != self.end_x
            || x.iter().any(|v| !(0.0..=self.max_x).contains(v))
            || x.windows(2).any(|v| v == [0., 0.])
        {
            return Err(Failure::InvalidClock);
        }
        let mut remaining = MAX_CELLS;
        let mut unresolved = false;
        for root in cells {
            let i = root.stage;
            let stage_x = [x[i], x[i + 1]];
            let clock = Bernstein::from_linear(stage_x, [self.nodes[i], self.nodes[i + 1]])?;
            let u = interval(clock.derivative()?.hull())?.mul(I::point(0.5)?)?;
            let mut stack = vec![(root, depth)];
            while let Some((cell, d)) = stack.pop() {
                remaining = remaining.checked_sub(1).ok_or(Inconclusive)?;
                let loads = loads_for(cell)?;
                let speed = interval(clock.restrict(cell.closed)?.hull())?;
                if self.check(cell, loads, stage_x, u, speed)? {
                    continue;
                }
                if d > 0 {
                    if let Some(children) = cell.split() {
                        stack.extend(children.map(|c| (c, d - 1)));
                        continue;
                    }
                }
                unresolved = true;
            }
        }
        if unresolved {
            Err(Inconclusive)
        } else {
            Ok(())
        }
    }

    fn check(&self, cell: Cell, loads: Loads, stage_x: [f64; 2], u: I, x: I) -> Result<bool> {
        let evaluate = |[a, b, c]: Form| -> Result<I> { Ok(a.mul(u)?.add(b.mul(x)?)?.add(c)?) };
        let inside = |constraint, I(lo, hi): I, [min, max]: [f64; 2]| {
            if lo > max || hi < min {
                Err(Failure::Witness {
                    cell,
                    constraint,
                    range: [lo, hi],
                    stage_x,
                })
            } else {
                Ok(lo >= min && hi <= max)
            }
        };
        let [fx, fy, fz] = loads.force;
        let n = evaluate(fz)?;
        let mut proved = inside(Constraint::Normal, n, self.normal_newtons)?;
        let residual = square(evaluate(fx)?)?
            .add(square(evaluate(fy)?)?)?
            .sub(square(loads.mu.mul(n)?)?)?;
        proved &= inside(Constraint::CircleSquared, residual, [f64::NEG_INFINITY, 0.])?;
        for (j, (f, &bounds)) in loads.torque.into_iter().zip(self.torque_nm).enumerate() {
            proved &= inside(Constraint::Torque(j), evaluate(f)?, bounds)?;
        }
        Ok(proved)
    }
}

const MAX_CELLS: usize = 16_384;

fn square(I(lo, hi): I) -> Result<I> {
    let abs = I(lo.max(-hi).max(0.), lo.abs().max(hi.abs()));
    Ok(abs.mul(abs)?)
}

#[cfg(test)]
mod tests;
