use super::{JerkError, JerkError::InvalidInput, Model, Status};
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub model: Model,
    pub mu: f64,
    pub fraction: f64,
    pub beta: f64,
    pub tolerance: Option<f64>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            model: Model::A,
            mu: 0.01,
            fraction: 0.37,
            beta: 0.05,
            tolerance: None,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Inputs<'a> {
    pub params: &'a [f64],
    pub accelerations: [f64; 2],
    pub c2: bool,
}
impl<'a> Inputs<'a> {
    pub fn new(params: &'a [f64], c2: bool) -> Self {
        Self {
            params,
            accelerations: [0.; 2],
            c2,
        }
    }
    pub(super) fn validate(self, s: &Spec) -> Result<(), JerkError> {
        if self.params.len() != s.param_len() {
            return Err(InvalidInput("packed width"));
        }
        if !self
            .params
            .iter()
            .chain(&self.accelerations)
            .all(|a| a.is_finite())
        {
            return Err(InvalidInput("nonfinite input"));
        }
        if self.params[..3 * s.d].iter().any(|&v| v <= 0.) {
            return Err(InvalidInput("nonpositive limit"));
        }
        Ok(())
    }
}
#[derive(Debug, Clone)]
pub struct Spec {
    pub(super) s: Vec<f64>,
    pub(super) d: usize,
    pub(super) free: Vec<Option<usize>>,
    pub(super) count: usize,
    pub(super) options: Options,
}
impl Spec {
    pub fn new(s: &[f64], d: usize, stops: &[usize], options: Options) -> Result<Self, JerkError> {
        let n = s.len();
        if n < 3
            || d == 0
            || s[0] != 0.
            || s[n - 1] != 1.
            || s.windows(2).any(|w| !w[0].is_finite() || w[1] <= w[0])
        {
            return Err(InvalidInput("grid or joint count"));
        }
        if n.checked_mul(d)
            .is_none_or(|v| v > isize::MAX as usize / 128)
        {
            return Err(InvalidInput("shape overflow"));
        }
        if stops.iter().any(|&i| i == 0 || i >= n - 1) || stops.windows(2).any(|w| w[1] <= w[0]) {
            return Err(InvalidInput("stops"));
        }
        if !options.mu.is_finite()
            || options.mu <= 0.
            || !options.beta.is_finite()
            || options.beta <= 0.
            || !(0.0..=1.).contains(&options.fraction)
            || options.tolerance.is_some_and(|t| !(t > 0. && t < 1e-9))
        {
            return Err(InvalidInput("solver options"));
        }
        let mut free = vec![None; n];
        let mut count = 0;
        let mut stop = stops.iter().peekable();
        for (i, idx) in free.iter_mut().enumerate().take(n - 1).skip(1) {
            if stop.next_if_eq(&&i).is_none() {
                *idx = Some(count);
                count += 1;
            }
        }
        Ok(Self {
            s: s.to_vec(),
            d,
            free,
            count,
            options,
        })
    }
    pub fn n(&self) -> usize {
        self.s.len()
    }
    pub fn param_len(&self) -> usize {
        3 * self.d * (1 + self.n()) + 2
    }
    pub fn output_len(&self) -> usize {
        2 * self.n() + 1 + (self.n() - 2) * self.d
    }
    pub fn free_indices(&self) -> &[Option<usize>] {
        &self.free
    }
    pub(super) fn span(&self, i: usize) -> f64 {
        2. * (self.s[i + 1] - self.s[i])
    }
    pub(super) fn jet(&self, i: usize, j: usize) -> [usize; 3] {
        std::array::from_fn(|k| 3 * self.d + 2 + (k * self.n() + i) * self.d + j)
    }
    pub(super) fn boundary(&self, i: usize) -> Option<usize> {
        if i == 0 {
            Some(3 * self.d)
        } else if i == self.n() - 1 {
            Some(3 * self.d + 1)
        } else {
            None
        }
    }
    pub(super) fn speed(&self, p: &[f64], x: &[f64], i: usize) -> f64 {
        self.boundary(i).map_or_else(|| x[i].sqrt(), |k| p[k])
    }
    pub(super) fn check(&self, input: Inputs) -> Result<(), (Status, &'static str)> {
        if !input.c2 {
            return Err((Status::Unresolved, "path is not C2"));
        }
        if input.accelerations != [0.; 2] {
            return Err((Status::Unresolved, "endpoint acceleration"));
        }
        if self.free.windows(2).any(|w| w == [None, None]) {
            return Err((Status::Unresolved, "adjacent fixed nodes"));
        }
        let p = input.params;
        let mut equality = false;
        for i in [0, self.n() - 1] {
            let v = p[self.boundary(i).unwrap()];
            if v < 0. {
                return Err((Status::Infeasible, "negative speed"));
            }
            for j in 0..self.d {
                let qv = p[self.jet(i, j)[0]].abs() * v;
                if qv > p[j] {
                    return Err((Status::Infeasible, "endpoint velocity"));
                }
                equality |= qv == p[j];
            }
        }
        if equality {
            return Err((Status::Unresolved, "no strict endpoint velocity slack"));
        }
        let mut intervals = Vec::with_capacity(self.n());
        for i in 0..self.n() {
            let bounds = if self.free[i].is_none() {
                let x = self.boundary(i).map_or(0., |k| p[k] * p[k]);
                if !x.is_finite() {
                    return Err((Status::InsufficientAccuracy, "endpoint square"));
                }
                [lower(x).max(0.), upper(x)]
            } else {
                let mut cap = f64::INFINITY;
                for j in 0..self.d {
                    let q = p[self.jet(i, j)[0]].abs();
                    if q > 0. {
                        cap = cap.min(upper((p[j] / q).powi(2)));
                    }
                }
                [0., cap]
            };
            intervals.push(bounds);
        }
        for reverse in [false, true] {
            for k in 0..self.n() - 1 {
                let i = if reverse { self.n() - 2 - k } else { k };
                let src = i + usize::from(reverse);
                let dst = i + usize::from(!reverse);
                for node in [i, i + 1] {
                    for j in 0..self.d {
                        let [q, r, _] = self.jet(node, j);
                        let a = p[q] / self.span(i);
                        let coeff = |idx| {
                            let b = if idx == i { -a } else { a };
                            let c = if idx == node { p[r] } else { 0. };
                            let err = margin(b.abs() + c.abs());
                            [b + c - err, b + c + err]
                        };
                        let [al, ah] = coeff(src);
                        let [bl, bh] = coeff(dst);
                        let [lo, hi] = intervals[src];
                        let bound = p[self.d + j];
                        let min = lower(al * if al < 0. { hi } else { lo });
                        let max = upper(ah * if ah > 0. { hi } else { lo });
                        let range = &mut intervals[dst];
                        if min.is_finite() {
                            intersect(range, bl, upper(bound - min))?;
                        }
                        if max.is_finite() {
                            intersect(range, -bh, upper(bound + max))?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
fn margin(x: f64) -> f64 {
    32. * f64::EPSILON * x.abs() + f64::MIN_POSITIVE
}
fn lower(x: f64) -> f64 {
    x - margin(x)
}
fn upper(x: f64) -> f64 {
    x + margin(x)
}
fn intersect(range: &mut [f64; 2], a: f64, b: f64) -> Result<(), (Status, &'static str)> {
    if !a.is_finite() || !b.is_finite() {
        return Ok(());
    }
    if a > 0. {
        range[1] = range[1].min(upper(b / a))
    }
    if a < 0. {
        range[0] = range[0].max(lower(b / a))
    }
    if range[1] < range[0] || (a == 0. && b < 0.) {
        return Err((Status::Infeasible, "acceleration strip"));
    }
    Ok(())
}
