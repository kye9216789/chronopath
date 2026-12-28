use crate::{
    Error, finite,
    physical::{Bounds, Row},
};

pub(crate) fn q(v: f64) -> num_rational::BigRational {
    num_rational::BigRational::from_float(v).expect("finite stage input")
}

#[derive(Debug, Clone, Copy)]
pub enum Endpoint {
    Left,
    Right,
}

#[derive(Debug, Clone, Copy)]
pub struct Adjacent {
    pub(crate) row: Row,
    pub(crate) at: Endpoint,
    span: f64,
}
impl Adjacent {
    pub fn value(&self, left: f64, right: f64) -> Result<f64, Error> {
        if !left.is_finite() || !right.is_finite() || left < 0. || right < 0. {
            return Err(Error::InvalidInput);
        }
        let x = match self.at {
            Endpoint::Left => left,
            Endpoint::Right => right,
        };
        if self.row.a == 0. {
            return finite(self.row.b * x);
        }
        finite(
            self.row
                .a
                .mul_add((right - left) / self.span, self.row.b * x),
        )
    }
    pub fn bounds(&self) -> Bounds {
        self.row.bounds
    }
    pub fn coefficients(&self) -> Result<(f64, f64), Error> {
        let slope = finite(self.row.a / self.span)?;
        if self.row.a != 0. && slope == 0. {
            return Err(Error::Numerical);
        }
        let (l, r) = match self.at {
            Endpoint::Left => (finite(self.row.b - slope)?, slope),
            Endpoint::Right => (-slope, finite(self.row.b + slope)?),
        };
        if self.row.b != 0. && l + r == 0. {
            return Err(Error::Numerical);
        }
        Ok((l, r))
    }
}

#[derive(Debug, Clone)]
pub struct Grid {
    pub(crate) spans: Vec<f64>,
    pub(crate) fixed: Vec<Option<f64>>,
    pub(crate) stages: Vec<Vec<Adjacent>>,
}
impl Grid {
    pub fn new(nodes: &[f64], fixed: &[Option<f64>]) -> Result<Self, Error> {
        if nodes.len() < 2
            || nodes.len() != fixed.len()
            || nodes.iter().any(|x| !x.is_finite())
            || fixed.iter().flatten().any(|&x| !x.is_finite() || x < 0.)
        {
            return Err(Error::InvalidInput);
        }
        let mut spans = Vec::new();
        for w in nodes.windows(2) {
            if w[1] <= w[0] {
                return Err(Error::InvalidInput);
            }
            spans.push(finite(2. * (w[1] - w[0]))?);
        }
        if fixed.windows(2).any(|w| w == [Some(0.), Some(0.)]) {
            return Err(Error::Infeasible);
        }
        Ok(Self {
            stages: vec![vec![]; spans.len()],
            spans,
            fixed: fixed.to_vec(),
        })
    }
    pub fn add(&mut self, i: usize, at: Endpoint, row: Row) -> Result<(), Error> {
        let span = *self.spans.get(i).ok_or(Error::InvalidInput)?;
        let row = Row::new(row.a, row.b, row.bounds)?;
        let c = Adjacent { row, at, span };
        if let (Some(l), Some(r)) = (self.fixed[i], self.fixed[i + 1]) {
            let bounds = row.bounds;
            let inside = c
                .row_enclosure(l, r, span)
                .and_then(|(_, lo, hi)| {
                    if lo >= bounds.lower && hi <= bounds.upper {
                        Some(true)
                    } else if hi < bounds.lower || lo > bounds.upper {
                        Some(false)
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| {
                    let state = match at {
                        Endpoint::Left => l,
                        Endpoint::Right => r,
                    };
                    let value = q(row.a) * ((q(r) - q(l)) / q(span)) + q(row.b) * q(state);
                    q(bounds.lower) <= value && value <= q(bounds.upper)
                });
            if !inside {
                return Err(Error::Infeasible);
            }
        }
        self.stages[i].push(c);
        Ok(())
    }
    pub fn stage(&self, i: usize) -> Option<&[Adjacent]> {
        self.stages.get(i).map(Vec::as_slice)
    }
    pub fn expand(&self, free: &[f64]) -> Result<Vec<f64>, Error> {
        if free.iter().any(|&v| !v.is_finite() || v < 0.)
            || free.len() != self.fixed.iter().filter(|x| x.is_none()).count()
        {
            return Err(Error::InvalidInput);
        }
        let mut values = free.iter().copied();
        self.fixed
            .iter()
            .map(|v| v.or_else(|| values.next()).ok_or(Error::InvalidInput))
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct ReachGrid {
    pub(crate) spans: Vec<f64>,
    pub(crate) stages: Vec<Vec<Row>>,
}

impl ReachGrid {
    pub fn new(nodes: &[f64]) -> Result<Self, Error> {
        let grid = Grid::new(nodes, &vec![None; nodes.len()])?;
        Ok(Self {
            spans: grid.spans,
            stages: vec![vec![]; nodes.len()],
        })
    }

    pub fn from_rows(nodes: &[f64], stages: Vec<Vec<[f64; 4]>>) -> Result<Self, Error> {
        if nodes.len() != stages.len() {
            return Err(Error::InvalidInput);
        }
        let mut grid = Self::new(nodes)?;
        for (stage, rows) in stages.into_iter().enumerate() {
            for row in rows {
                let row = grid.stage_row(stage, row)?;
                grid.stages[stage].push(row);
            }
        }
        Ok(grid)
    }

    fn stage_row(&self, stage: usize, [a, b, lower, upper]: [f64; 4]) -> Result<Row, Error> {
        if stage >= self.nodes() || (stage == self.spans.len() && a != 0.) {
            return Err(Error::InvalidInput);
        }
        Row::extended(a, b, Bounds::extended(lower, upper)?)
    }

    pub fn add(
        &mut self,
        stage: usize,
        a: f64,
        b: f64,
        lower: f64,
        upper: f64,
    ) -> Result<(), Error> {
        let row = self
            .stage_row(stage, [a, b, lower, upper])?
            .check_constant()?;
        self.stages[stage].push(row);
        Ok(())
    }

    pub fn nodes(&self) -> usize {
        self.stages.len()
    }
}
