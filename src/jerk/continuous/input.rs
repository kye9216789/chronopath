use super::*;
#[derive(Clone, Debug)]
pub struct Spec {
    pub(super) grid: Vec<f64>,
    pub(super) breaks: Vec<f64>,
    pub(super) d: usize,
    pub(super) degree: usize,
    pub(super) mu: f64,
    pub(super) fraction: f64,
    pub(super) stops: Vec<usize>,
    pub(super) spans: Vec<Span>,
    pub(super) width: usize,
}
#[derive(Clone, Debug)]
pub(super) struct Span {
    pub l: f64,
    pub r: f64,
    pub h: usize,
    pub ids: [Option<usize>; 5],
    pub pieces: std::ops::RangeInclusive<usize>,
}
impl Spec {
    pub fn new(
        grid: &[f64],
        breaks: &[f64],
        d: usize,
        degree: usize,
        mu: f64,
    ) -> Result<Self, JerkError> {
        let valid = |x: &[f64]| {
            x.first() == Some(&0.) && x.last() == Some(&1.) && x.windows(2).all(|p| p[0] < p[1])
        };
        if grid.len() < 3
            || !valid(grid)
            || !valid(breaks)
            || d == 0
            || !(1..=3).contains(&degree)
            || !mu.is_finite()
            || mu <= 0.
        {
            return Err(JerkError::InvalidInput("grid, geometry, or barrier"));
        }
        let bound = (isize::MAX as usize) / 4096;
        if grid
            .len()
            .checked_add(breaks.len())
            .and_then(|n| n.checked_mul(d))
            .is_none_or(|n| n > bound)
        {
            return Err(JerkError::InvalidInput("size overflow"));
        }
        let mut s = Self {
            grid: grid.to_vec(),
            breaks: breaks.to_vec(),
            d,
            degree,
            mu,
            fraction: 0.37,
            stops: vec![],
            spans: vec![],
            width: 0,
        };
        s.layout();
        Ok(s)
    }
    pub fn with_stops(mut self, stops: &[usize]) -> Result<Self, JerkError> {
        if stops.iter().any(|&i| i == 0 || i >= self.grid.len() - 1)
            || stops.windows(2).any(|x| x[0] >= x[1])
        {
            return Err(JerkError::InvalidInput("stop indices"));
        }
        self.stops = stops.to_vec();
        self.layout();
        Ok(self)
    }
    pub fn with_fraction(mut self, f: f64) -> Result<Self, JerkError> {
        if !(0.0..=1.).contains(&f) {
            return Err(JerkError::InvalidInput("sample fraction"));
        }
        self.fraction = f;
        Ok(self)
    }
    fn layout(&mut self) {
        self.spans.clear();
        let mut h = 0;
        let mut stop = self.stops.iter().copied().peekable();
        let mut prev = None;
        let mut first = 0;
        for (i, g) in self.grid.windows(2).enumerate() {
            let fixed = i + 2 == self.grid.len() || stop.next_if_eq(&(i + 1)).is_some();
            let next = (!fixed).then_some(h + 1);
            while self.breaks[first + 1] <= g[0] {
                first += 1
            }
            let mut last = first;
            while self.breaks[last + 1] < g[1] {
                last += 1
            }
            self.spans.push(Span {
                l: g[0],
                r: g[1],
                h,
                ids: [
                    prev,
                    prev.map(|j| j + 1),
                    Some(h),
                    next,
                    next.map(|j| j + 1),
                ],
                pieces: first..=last,
            });
            prev = next;
            h += if fixed { 1 } else { 3 };
        }
        self.width = h;
    }
    pub fn grid(&self) -> &[f64] {
        &self.grid
    }
    pub fn breaks(&self) -> &[f64] {
        &self.breaks
    }
    pub fn axes(&self) -> usize {
        self.d
    }
    pub fn degree(&self) -> usize {
        self.degree
    }
    pub fn fraction(&self) -> f64 {
        self.fraction
    }
    pub fn mu(&self) -> f64 {
        self.mu
    }
    pub fn samples(&self) -> usize {
        2 * (self.grid.len() / 2 + 1)
    }
    pub fn param_len(&self) -> usize {
        3 * self.d + 4 + 4 * self.d * (self.breaks.len() - 1)
    }
    pub fn output_len(&self) -> usize {
        1 + (2 + self.d) * self.samples() + self.d
    }
    pub(super) fn coeff(&self, k: usize, j: usize) -> [usize; 4] {
        std::array::from_fn(|i| 3 * self.d + 4 + (4 * k + i) * self.d + j)
    }
    pub(super) fn boundary(&self, i: usize, t: usize) -> Option<usize> {
        match t {
            0 | 1 if i == 0 => Some(3 * self.d + t),
            3 | 4 if i + 1 == self.spans.len() => Some(3 * self.d + t - 1),
            _ => None,
        }
    }
    pub(super) fn local(&self, i: usize, x: &[f64], z: &[f64]) -> [f64; 5] {
        std::array::from_fn(|t| {
            self.spans[i].ids[t].map_or_else(|| self.boundary(i, t).map_or(0., |p| x[p]), |j| z[j])
        })
    }
    pub(super) fn validate(&self, x: &[f64]) -> Result<(), Status> {
        if x.len() != self.param_len() || !finite(x) || x[..3 * self.d].iter().any(|&l| l <= 0.) {
            return Err(Status::InvalidInput);
        }
        for k in 0..self.breaks.len() - 1 {
            for j in 0..self.d {
                let c = self.coeff(k, j).map(|p| x[p]);
                if c[self.degree + 1..].iter().any(|&v| v != 0.) {
                    return Err(Status::InvalidInput);
                }
                if k > 0 {
                    let a = self.coeff(k - 1, j).map(|p| x[p]);
                    let t = self.breaks[k] - self.breaks[k - 1];
                    let diff = [
                        ((a[3] * t + a[2]) * t + a[1]) * t + a[0] - c[0],
                        (3. * a[3] * t + 2. * a[2]) * t + a[1] - c[1],
                        6. * a[3] * t + 2. * (a[2] - c[2]),
                    ];
                    if !finite(&diff) || norm(&diff) > 1e-10 {
                        return Err(Status::InvalidInput);
                    }
                }
            }
        }
        Ok(())
    }
    pub fn prepare(&self, x: &[f64], backward: bool) -> Result<Prepared, JerkError> {
        self.validate(x)
            .map_err(|_| JerkError::InvalidInput("packed parameters or geometry continuity"))?;
        let public =
            self.stops.is_empty()
                && self.grid.len() % 2 == 1
                && self.grid.iter().enumerate().all(|(i, &s)| {
                    (s - i as f64 / self.spans.len() as f64).abs() <= 8. * f64::EPSILON
                });
        Ok(solve::run(self, x, backward, public))
    }
}
