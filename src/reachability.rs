use crate::{
    Error, finite,
    grid::{Endpoint, Grid, ReachGrid},
    physical::{Bounds, Row},
};
#[derive(Debug, Clone, Copy)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok,
    Infeasible,
    GreedyStop,
    Unbounded,
    UnresolvedPredicate,
}

#[derive(Debug)]
pub struct Reachability {
    pub feasible: Vec<Option<Interval>>,
    pub controllable: Vec<Option<Interval>>,
    pub reachable: Vec<Option<Interval>>,
    pub x: Vec<f64>,
    pub u: Vec<f64>,
    pub seconds: Option<f64>,
    pub status: Status,
    pub greedy_stop_stage: Option<usize>,
    pub unresolved_predicates: usize,
    pub active_ties: bool,
    pub monotone_successor: bool,
}

impl Interval {
    pub fn new(lo: f64, hi: f64) -> Result<Self, Error> {
        if lo >= 0. && lo.is_finite() && hi >= lo {
            Ok(Self { lo, hi })
        } else {
            Err(Error::InvalidInput)
        }
    }
}

const ALL: Interval = Interval {
    lo: 0.,
    hi: f64::INFINITY,
};

impl Interval {
    fn clip(&mut self, a: f64, b: f64) -> Result<(), Error> {
        if a == 0. {
            if b < 0. {
                return Err(Error::Infeasible);
            }
        } else {
            let x = finite(b / a)?;
            if (x == 0. && b != 0.) || (x.is_subnormal() && (a * x - b).abs() > 1e-9 * b.abs()) {
                return Err(Error::Numerical);
            }
            if a > 0. {
                self.hi = self.hi.min(x)
            } else {
                self.lo = self.lo.max(x)
            }
        }
        Ok(())
    }

    fn normalize(mut self) -> Option<Self> {
        if self.lo > self.hi {
            if self.lo - self.hi > 1e-12 * self.lo.abs().max(self.hi.abs()).max(1.) {
                return None;
            }
            self.hi = self.lo;
        }
        Some(self)
    }

    fn intersect(self, other: Self) -> Option<Self> {
        Self {
            lo: self.lo.max(other.lo),
            hi: self.hi.min(other.hi),
        }
        .normalize()
        .map(|r| Self {
            lo: r.lo.min(other.hi),
            hi: r.hi.min(other.hi),
        })
    }
}

#[derive(Clone, Copy)]
struct Line {
    a: f64,
    b: f64,
    d: f64,
}

impl Line {
    fn restrict(self, upper: Self, range: &mut Interval) -> Result<(), Error> {
        let mut a = self.a * upper.b - upper.a * self.b;
        if a.abs() < 1e-12 * (self.a * upper.b).abs() {
            a = self.a.mul_add(upper.b, -(upper.a * self.b))
                - upper.a.mul_add(self.b, -(upper.a * self.b));
        }
        let mut b = self.a * upper.d - upper.a * self.d;
        if b.abs() < 1e-12 * (self.a * upper.d).abs() {
            b = self.a.mul_add(upper.d, -(upper.a * self.d))
                - upper.a.mul_add(self.d, -(upper.a * self.d));
        }
        if !a.is_finite() || !b.is_finite() {
            return Err(Error::Numerical);
        }
        if a == 0. && b < 0. && b.abs() <= 1e-12 * (self.a * upper.d).abs() {
            return Ok(());
        }
        range.clip(a, b)
    }
}

#[derive(Default)]
struct Hull {
    lines: Vec<Line>,
    starts: Vec<f64>,
}
impl Hull {
    fn build(&mut self, lines: &mut [Line], sign: f64) -> Result<(), Error> {
        self.lines.clear();
        self.starts.clear();
        for l in lines.iter_mut() {
            l.b = finite(-l.b / l.a)?;
            l.d = finite(l.d / l.a)?;
            l.a = 1.;
        }
        lines.sort_unstable_by(|l, r| (sign * l.b).total_cmp(&(sign * r.b)));
        'outer: for &line in lines.iter() {
            let mut start = f64::NEG_INFINITY;
            while let Some(last) = self.lines.last() {
                if last.b == line.b {
                    if sign * last.d >= sign * line.d {
                        continue 'outer;
                    }
                } else {
                    start = finite((last.d - line.d) / (line.b - last.b))?;
                    if start > *self.starts.last().unwrap() {
                        break;
                    }
                }
                self.lines.pop();
                self.starts.pop();
                start = f64::NEG_INFINITY;
            }
            self.lines.push(line);
            self.starts.push(start);
        }
        Ok(())
    }
}

#[derive(Default)]
struct Scratch {
    lower: Vec<Line>,
    upper: Vec<Line>,
    low: Hull,
    high: Hull,
}

impl Scratch {
    fn eliminate(&mut self, r: &mut Interval) -> Result<(), Error> {
        if self.lower.len() * self.upper.len() <= 256 {
            for &l in &self.lower {
                for &u in &self.upper {
                    l.restrict(u, r)?
                }
            }
        } else {
            self.low.build(&mut self.lower, 1.)?;
            self.high.build(&mut self.upper, -1.)?;
            let (mut i, mut j) = (0, 0);
            loop {
                let l = self.low.lines[i];
                let u = self.high.lines[j];
                r.clip(l.b - u.b, u.d - l.d)?;
                match (self.low.starts.get(i + 1), self.high.starts.get(j + 1)) {
                    (None, None) => break,
                    (Some(a), Some(b)) if a > b => j += 1,
                    (Some(_), _) => i += 1,
                    _ => j += 1,
                }
            }
        }
        Ok(())
    }

    fn project(
        &mut self,
        rows: &[StageRow],
        mut r: Interval,
        neighbor: Option<(f64, Interval)>,
    ) -> Result<Option<Interval>, Error> {
        self.lower.clear();
        self.upper.clear();
        let mut add = |a: f64, b: f64, bounds: Bounds| -> Result<(), Error> {
            if !a.is_finite() {
                return Err(Error::Numerical);
            }
            if a == 0. {
                if bounds.lower.is_finite() {
                    r.clip(-b, -bounds.lower)?
                }
                if bounds.upper.is_finite() {
                    r.clip(b, bounds.upper)?
                }
            } else {
                let (a, b, lo, hi) = if a > 0. {
                    (a, b, bounds.lower, bounds.upper)
                } else {
                    (-a, -b, -bounds.upper, -bounds.lower)
                };
                if lo.is_finite() {
                    self.lower.push(Line { a, b, d: lo })
                }
                if hi.is_finite() {
                    self.upper.push(Line { a, b, d: hi })
                }
            }
            Ok(())
        };
        let forward = neighbor.is_some_and(|(h, _)| h < 0.);
        let result = (|| {
            for s in rows {
                add(
                    if forward { s.forward } else { s.left },
                    s.row.b,
                    s.row.bounds,
                )?;
            }
            if let Some((h, n)) = neighbor {
                add(
                    h,
                    1.,
                    Bounds {
                        lower: n.lo,
                        upper: n.hi,
                    },
                )?
            }
            Ok(())
        })();
        match result.and_then(|_| self.eliminate(&mut r)) {
            Ok(()) => Ok(r.normalize()),
            Err(Error::Infeasible) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

#[derive(Clone, Copy)]
struct StageRow {
    row: Row,
    left: f64,
    forward: f64,
    right: bool,
}
impl StageRow {
    fn new(row: Row, h: f64, right: bool) -> Self {
        let (left, forward) = if right {
            (row.a + h * row.b, row.a)
        } else {
            (row.a, row.a - h * row.b)
        };
        Self {
            row,
            left,
            forward,
            right,
        }
    }
}

#[derive(Default)]
pub struct Chain {
    rows: Vec<StageRow>,
    offsets: Vec<usize>,
    scratch: Scratch,
}

impl Grid {
    pub fn reachability(&self, start: Interval, end: Interval) -> Result<Reachability, Error> {
        let mut chain = Chain::default();
        for (i, fixed) in self.fixed.iter().enumerate() {
            chain.offsets.push(chain.rows.len());
            let h = self.spans.get(i).copied().unwrap_or_default();
            if let Some(x) = fixed {
                chain.rows.push(StageRow::new(
                    Row::new(0., 1., Bounds::new(*x, *x)?)?,
                    h,
                    false,
                ));
            }
            if let Some(rows) = self.stages.get(i) {
                chain.rows.extend(
                    rows.iter()
                        .map(|s| StageRow::new(s.row, h, matches!(s.at, Endpoint::Right))),
                );
            }
        }
        chain.solve(&self.spans, start, end, true)
    }
}

impl ReachGrid {
    pub fn from_packed(nodes: &[f64], data: &[f64], width: usize) -> Result<Self, Error> {
        let mut grid = Self::new(nodes)?;
        if width == 0
            || width
                .checked_mul(nodes.len())
                .and_then(|n| n.checked_mul(4))
                != Some(data.len())
        {
            return Err(Error::InvalidInput);
        }
        for (stage, values) in grid.stages.iter_mut().zip(data.chunks_exact(width * 4)) {
            stage.reserve(width);
            for p in values.chunks_exact(4) {
                stage.push(Row::extended(p[0], p[1], Bounds::extended(p[2], p[3])?)?)
            }
        }
        let last = grid.stages.last_mut().unwrap();
        let terminal: Vec<_> = last
            .drain(..)
            .map(|row| StageRow::new(row, 0., false))
            .collect();
        let range = Scratch::default().project(&terminal, ALL, None)?;
        last.push(match range {
            Some(r) => Row::extended(0., 1., Bounds::extended(r.lo, r.hi)?)?,
            None => Row::extended(0., 0., Bounds::new(1., 1.)?)?,
        });
        Ok(grid)
    }

    pub fn reachability(&self, start: Interval, end: Interval) -> Result<Reachability, Error> {
        self.project(start, end, true)
    }
    pub(crate) fn project(
        &self,
        start: Interval,
        end: Interval,
        rollout: bool,
    ) -> Result<Reachability, Error> {
        let mut chain = Chain::default();
        for (i, rows) in self.stages.iter().enumerate() {
            chain.offsets.push(chain.rows.len());
            let h = self.spans.get(i).copied().unwrap_or_default();
            chain
                .rows
                .extend(rows.iter().map(|&r| StageRow::new(r, h, false)));
        }
        chain.solve(&self.spans, start, end, rollout)
    }
}

fn capped_step(x: f64, h: f64, u: f64) -> f64 {
    let y = h.mul_add(u, x);
    if y > 0. && (y - x) / h > u {
        y.next_down()
    } else {
        y
    }
}

fn segment_seconds(span: f64, x: f64, y: f64) -> Result<f64, Error> {
    let d = x.sqrt() + y.sqrt();
    let t = finite(span / d)?;
    if t <= 0.
        || (t.is_subnormal() && t.mul_add(d, -span) != 0. || t.is_subnormal() && span / t != d)
    {
        return Err(Error::Numerical);
    }
    Ok(t)
}

impl Chain {
    pub fn packed(
        &mut self,
        spans: &[f64],
        data: &[f64],
        width: usize,
        start: Interval,
        end: Interval,
    ) -> Result<Reachability, Error> {
        if spans.is_empty()
            || spans.iter().any(|&h| !h.is_finite() || h <= 0.)
            || width
                .checked_mul(spans.len() + 1)
                .and_then(|n| n.checked_mul(4))
                != Some(data.len())
        {
            return Err(Error::InvalidInput);
        }
        self.offsets.clear();
        self.rows.clear();
        for i in 0..=spans.len() {
            self.offsets.push(self.rows.len());
            let h = spans.get(i).copied().unwrap_or_default();
            for p in data[i * width * 4..(i + 1) * width * 4].chunks_exact(4) {
                let row = Row::extended(p[0], p[1], Bounds::extended(p[2], p[3])?)?;
                self.rows.push(StageRow::new(row, h, false));
            }
        }
        self.solve(spans, start, end, true)
    }

    fn solve(
        &mut self,
        spans: &[f64],
        start: Interval,
        end: Interval,
        rollout: bool,
    ) -> Result<Reachability, Error> {
        Interval::new(start.lo, start.hi)?;
        Interval::new(end.lo, end.hi)?;
        self.offsets.push(self.rows.len());
        let n = spans.len();
        let mut r = Reachability {
            feasible: vec![None; n + 1],
            controllable: vec![None; n + 1],
            reachable: vec![None; n + 1],
            x: Vec::with_capacity(n + 1),
            u: Vec::with_capacity(n),
            seconds: None,
            status: Status::Infeasible,
            greedy_stop_stage: None,
            unresolved_predicates: 0,
            active_ties: false,
            monotone_successor: false,
        };
        if let Err(e) = self.sweep(spans, start, end, &mut r, rollout) {
            if e != Error::Numerical {
                return Err(e);
            }
            r.x.clear();
            r.u.clear();
            r.status = Status::UnresolvedPredicate;
            r.unresolved_predicates = 1;
        }
        Ok(r)
    }

    fn sweep(
        &mut self,
        spans: &[f64],
        start: Interval,
        end: Interval,
        r: &mut Reachability,
        rollout: bool,
    ) -> Result<(), Error> {
        let rows = |i: usize| &self.rows[self.offsets[i]..self.offsets[i + 1]];
        let n = spans.len();
        for (i, local) in r.feasible.iter_mut().enumerate() {
            *local = self.scratch.project(rows(i), ALL, None)?
        }
        r.controllable[n] = r.feasible[n].and_then(|x| x.intersect(end));
        r.reachable[0] = r.feasible[0].and_then(|x| x.intersect(start));
        for (i, &h) in spans.iter().enumerate().rev() {
            if let Some(k) = r.controllable[i + 1] {
                let mut current = self.scratch.project(rows(i), ALL, Some((h, k)))?;
                if rollout && k.hi.is_finite() {
                    if let Some(range) = current.as_mut() {
                        for s in rows(i) {
                            if s.row.b == 0. && s.left != 0. {
                                let bound = if s.left > 0. {
                                    s.row.bounds.lower
                                } else {
                                    s.row.bounds.upper
                                };
                                let cap = capped_step(k.hi, h, -bound / s.left);
                                range.hi = range.hi.min(cap.max(range.lo));
                            }
                        }
                    }
                }
                r.controllable[i] = current;
            }
        }
        for (i, &h) in spans.iter().enumerate() {
            if let (Some(prev), Some(local)) = (r.reachable[i], r.feasible[i + 1]) {
                r.reachable[i + 1] = self.scratch.project(rows(i), local, Some((-h, prev)))?;
            }
        }
        let Some(first) = r.controllable[0].and_then(|k| k.intersect(start)) else {
            return Ok(());
        };
        if !rollout {
            r.status = Status::Ok;
            return Ok(());
        }
        let mut x = first.hi + 0.;
        if !x.is_finite() {
            r.status = Status::Unbounded;
            r.greedy_stop_stage = Some(0);
            return Ok(());
        }
        r.x.push(x);
        let mut monotone = true;
        let mut seconds = 0.;
        for (i, &h) in spans.iter().enumerate() {
            let next = r.controllable[i + 1].ok_or(Error::Numerical)?;
            let mut best = next.hi;
            let mut tied = false;
            let mut control = None;
            for s in rows(i) {
                let a = s.left;
                let b = s.row.b;
                let d = if a > 0. {
                    s.row.bounds.upper
                } else {
                    s.row.bounds.lower
                };
                if a == 0. || !d.is_finite() {
                    continue;
                }
                monotone &= (s.forward >= 0. && a > 0.) || (s.forward <= 0. && a < 0.);
                let u = finite((-b).mul_add(x, d) / a)?;
                let y = finite(
                    if s.forward.signum() != a.signum()
                        || s.forward == 0.
                        || s.forward.abs() > 1e8 * a.abs()
                    {
                        (s.forward * x + h * d) / a
                    } else if b == 0. {
                        capped_step(x, h, u)
                    } else {
                        h.mul_add(u, x)
                    },
                )?;
                if y < best {
                    best = y;
                    control = Some(u);
                    tied = false;
                } else if y == best {
                    tied = true
                }
            }
            r.active_ties |= tied;
            if !best.is_finite() {
                r.status = Status::Unbounded;
                r.greedy_stop_stage = Some(i);
                return Ok(());
            }
            let y = best.max(next.lo) + 0.;
            let acc = finite((y - x) / h)?;
            if acc.is_subnormal() && acc * h != y - x {
                return Err(Error::Numerical);
            }
            let u = control
                .filter(|v| y == x && best == y && !v.is_subnormal())
                .unwrap_or(acc);
            if !rows(i).iter().all(|s| {
                let v = if s.right { y } else { x };
                s.row.accepts(v, u) && s.row.accepts(v, acc)
            }) {
                return Err(Error::Numerical);
            }
            if x == 0. && y == 0. {
                r.status = Status::GreedyStop;
                r.greedy_stop_stage = Some(i);
                return Ok(());
            }
            seconds = finite(seconds + segment_seconds(h, x, y)?)?;
            r.x.push(y);
            r.u.push(u);
            x = y;
        }
        if x < end.lo
            || x > end.hi
            || !rows(n)
                .iter()
                .all(|s| s.row.a != 0. || s.row.accepts(x, 0.))
        {
            return Err(Error::Numerical);
        }
        r.status = Status::Ok;
        r.monotone_successor = monotone;
        r.seconds = Some(seconds);
        Ok(())
    }
}
#[cfg(test)]
mod reach_tests {
    use super::*;
    const ZERO: Interval = Interval { lo: 0., hi: 0. };

    #[test]
    fn long_chain_tracks_recurrence() {
        let nodes: Vec<_> = (0..=160).map(|i| i as f64 / 2.).collect();
        let mut g = ReachGrid::new(&nodes).unwrap();
        for i in 0..160 {
            g.add(i, 7., 6., 1., 1.).unwrap();
        }
        let r = g.reachability(ZERO, ALL).unwrap();
        assert_eq!(r.status, Status::Ok);
        let mut exact = crate::grid::q(0.);
        for &v in &r.x {
            assert!((v - num_traits::ToPrimitive::to_f64(&exact).unwrap()).abs() < 1e-14);
            exact = (exact + crate::grid::q(1.)) / crate::grid::q(7.);
        }
    }

    #[test]
    fn representable_export_checks_both_accelerations() {
        let mut g = ReachGrid::new(&[0., 0.5, 1.]).unwrap();
        g.add(0, 10., 0., 0., 1.).unwrap();
        let r = g.reachability(ZERO, ZERO).unwrap();
        assert_eq!(r.status, Status::Ok);
        assert_eq!(r.x[1], 0.1);
        assert_eq!(r.u[0], r.x[1]);
        g.add(0, 10., 0., 1., 1.).unwrap();
        let r = g.reachability(ZERO, ZERO).unwrap();
        assert_eq!(r.status, Status::Ok);
        assert_eq!(10. * r.u[0], 1.);
    }

    #[test]
    fn vertex_between_floats_allows_an_interior_predecessor() {
        let mut g = ReachGrid::new(&[0., 0.5]).unwrap();
        g.add(0, 3., 3., f64::NEG_INFINITY, 1.).unwrap();
        g.add(0, 3., 0., -2., f64::INFINITY).unwrap();
        let unit = Interval::new(0., 1.).unwrap();
        let r = g.reachability(unit, unit).unwrap();
        assert_eq!(r.status, Status::Ok);
        assert_eq!(r.controllable[0].unwrap().hi, 1.);
        assert!(r.x[0] <= 1. && r.x[0] >= 1f64.next_down().next_down());
        for u in [r.u[0], r.x[1] - r.x[0]] {
            assert!(3. * (u + r.x[0]) <= 1. + 1e-14 && 3. * u >= -2. - 1e-14);
        }
    }

    #[test]
    fn one_sided_terminal_and_intervals() {
        let mut g = ReachGrid::new(&[0., 0.5, 1.]).unwrap();
        for i in 0..2 {
            g.add(i, -1., 0., -1., f64::INFINITY).unwrap();
            g.add(i, -1., 0., f64::NEG_INFINITY, 1.).unwrap();
        }
        g.add(2, 0., -2., -1., 0.).unwrap();
        let r = g
            .reachability(
                Interval::new(0., 0.5).unwrap(),
                Interval::new(0.25, 2.).unwrap(),
            )
            .unwrap();
        assert_eq!(r.status, Status::Ok);
        assert_eq!(r.feasible[2].unwrap().hi, 0.5);
        assert_eq!(r.controllable[0].unwrap().hi, 2.5);
        assert_eq!(r.reachable[1].unwrap().hi, 1.5);
        assert_eq!(r.x, [0.5, 1.5, 0.5]);
        assert!(r.active_ties && r.monotone_successor);
    }

    #[test]
    fn thin_gap_and_invalid_terminal() {
        let mut g = ReachGrid::new(&[0., 0.5]).unwrap();
        assert!(g.add(1, 1., 0., 0., 1.).is_err());
        assert!(g.add(0, 0., 1., f64::NAN, 1.).is_err());
        assert!(Interval::new(1., 0.).is_err());
        g.add(0, 3., 0., 1., 1.).unwrap();
        let y = Interval::new(1. / 3., 1. / 3.).unwrap();
        let r = g.reachability(ZERO, y).unwrap();
        assert_eq!(r.status, Status::Ok);
        assert_eq!(3. * r.u[0], 1.);
        assert_eq!(r.reachable[1].unwrap().hi, y.hi);
    }

    #[test]
    fn greedy_stop_and_unbounded() {
        let mut g = ReachGrid::new(&[0., 1.]).unwrap();
        let r = g.reachability(ZERO, ZERO).unwrap();
        assert_eq!(
            (r.status, r.greedy_stop_stage),
            (Status::GreedyStop, Some(0))
        );
        let all = Interval::new(0., f64::INFINITY).unwrap();
        assert_eq!(g.reachability(ZERO, all).unwrap().status, Status::Unbounded);
        assert_eq!(g.add(0, 0., 0., 1., 1.), Err(Error::Infeasible));
    }

    #[test]
    fn subnormal_witness_requires_faithful_export() {
        let m = f64::from_bits(1);
        let start = Interval::new(0., 1.).unwrap();
        for k in 1..=4 {
            let mut g = ReachGrid::new(&[0., 0.5]).unwrap();
            g.add(0, 0., 2., 0., k as f64 * m).unwrap();
            let r = g.reachability(start, ZERO).unwrap();
            if k % 2 == 0 {
                let x = (k / 2) as f64 * m;
                assert_eq!(r.status, Status::Ok);
                assert_eq!(r.x, [x, 0.]);
                assert_eq!(r.u, [-x]);
                assert_eq!(r.seconds, Some(1. / x.sqrt()));
            } else {
                assert_eq!(r.status, Status::UnresolvedPredicate);
                assert_eq!(r.unresolved_predicates, 1);
                assert!(r.x.is_empty() && r.seconds.is_none());
            }
        }
        let mut g = ReachGrid::new(&[0., 1.]).unwrap();
        g.add(0, 0., 1., 0., 3. * m).unwrap();
        assert_eq!(
            g.reachability(start, ZERO).unwrap().status,
            Status::UnresolvedPredicate
        );
        assert_eq!(segment_seconds(2. * m, 1., 1.), Ok(m));
        assert_eq!(segment_seconds(2. * m, 1., 0.25), Err(Error::Numerical));
    }
}
