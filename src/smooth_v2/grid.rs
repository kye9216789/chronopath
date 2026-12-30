use super::{Interval, Layout, Options, Result, Status, products_batch};
use crate::{
    cone::ConeGrid,
    grid::{Endpoint, Grid},
};

#[derive(Debug)]
pub struct PreparedBounded {
    layout: Layout,
    p: Vec<f64>,
    state: Vec<f64>,
    y: Vec<f64>,
}
impl PreparedBounded {
    pub fn output(&self) -> &[f64] {
        &self.y
    }
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
    pub fn parameters(&self) -> &[f64] {
        &self.p
    }
    pub fn state(&self) -> &[f64] {
        &self.state
    }
    fn product(&self, mode: i32, seed: &[f64]) -> Result<Vec<f64>> {
        let result = products_batch(&self.layout, &self.p, &self.state, &[0], mode, seed)?;
        if result.product_status[0] != 0 {
            return Err(Status::NumericalFailure);
        }
        Ok(result.out)
    }
    pub fn jvp(&self, seed: &[f64]) -> Result<Vec<f64>> {
        self.product(1, seed)
    }
    pub fn vjp(&self, seed: &[f64]) -> Result<Vec<f64>> {
        self.product(2, seed)
    }
}

impl Grid {
    pub fn prepare_bounded(
        &self,
        start: Interval,
        end: Interval,
        options: Options,
    ) -> Result<PreparedBounded> {
        let last = self.spans.len();
        if self.fixed[1..last].iter().any(Option::is_some)
            || [(0, start), (last, end)]
                .iter()
                .any(|&(i, r)| self.fixed[i].is_some_and(|v| v != r.lo || v != r.hi))
        {
            return Err(Status::InvalidInput);
        }
        ConeGrid {
            spans: self.spans.clone(),
            linear: self
                .stages
                .iter()
                .map(|stage| stage.iter().map(|a| (a.at, a.row)).collect())
                .collect(),
            stages: vec![],
        }
        .prepare_bounded(start, end, options)
    }
}
impl ConeGrid {
    pub fn prepare_bounded(
        &self,
        start: Interval,
        end: Interval,
        options: Options,
    ) -> Result<PreparedBounded> {
        let mut rows = vec![];
        let mut p = vec![start.lo, start.hi, end.lo, end.hi];
        let side = |i, at| {
            if i == self.spans.len() {
                2
            } else {
                i32::from(matches!(at, Endpoint::Right))
            }
        };
        for (i, stage) in self.linear.iter().enumerate() {
            let mut sorted = stage.clone();
            sorted.sort_by_key(|&(at, _)| side(i, at));
            for (at, r) in sorted {
                rows.push([i as i32, side(i, at), 0, 0]);
                p.extend([r.a, r.b, r.bounds.lower, r.bounds.upper])
            }
        }
        let m = rows.len();
        let mut matrix = vec![];
        for (i, stage) in self.stages.iter().enumerate() {
            let mut sorted: Vec<_> = stage.iter().collect();
            sorted.sort_by_key(|(at, _)| side(i, *at));
            for (at, r) in sorted {
                rows.push([
                    i as i32,
                    side(i, *at),
                    i32::try_from(matrix.len() / 3).map_err(|_| Status::InvalidInput)?,
                    i32::try_from(r.p.len()).map_err(|_| Status::InvalidInput)?,
                ]);
                p.extend([r.a, r.b, r.rhs]);
                matrix.extend(r.p.iter().flatten().copied())
            }
        }
        p.extend(matrix);
        let mut layout = Layout::new(&self.spans, m, &rows, options)?;
        layout.squared = true;
        let (y, state) = super::Problem::new(&layout, &p)?.solve()?;
        Ok(PreparedBounded {
            layout,
            p,
            state,
            y,
        })
    }
}
