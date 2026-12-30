use super::{JerkError, JerkError::InvalidInput, Model, Status};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum EndpointKind {
    #[default]
    Fixed,
    Box,
    Lower,
    Free,
}
impl EndpointKind {
    pub fn width(self) -> usize {
        match self {
            Self::Fixed | Self::Lower => 1,
            Self::Box => 2,
            Self::Free => 0,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum VelocityLayout {
    #[default]
    Constant,
    Node,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub endpoints: [EndpointKind; 2],
    pub velocity: VelocityLayout,
}
impl Layout {
    pub fn flags(self) -> u32 {
        self.endpoints[0] as u32 | (self.endpoints[1] as u32) << 2 | (self.velocity as u32) << 4
    }
    pub fn from_flags(flags: u32) -> Result<Self, JerkError> {
        if flags & !31 != 0 {
            return Err(InvalidInput("reserved layout flags"));
        }
        use EndpointKind::*;
        let kinds = [Fixed, Box, Lower, Free];
        Ok(Self {
            endpoints: [
                kinds[(flags & 3) as usize],
                kinds[((flags >> 2) & 3) as usize],
            ],
            velocity: if flags & 16 == 0 {
                VelocityLayout::Constant
            } else {
                VelocityLayout::Node
            },
        })
    }
    pub fn packing(self, n: usize, d: usize) -> Result<Packing, JerkError> {
        if n < 3
            || d == 0
            || n.checked_mul(d)
                .is_none_or(|v| v > isize::MAX as usize / 128)
        {
            return Err(InvalidInput("shape overflow"));
        }
        let a = if self.velocity == VelocityLayout::Node {
            n * d
        } else {
            d
        };
        let start = a + 2 * d;
        let end = start + self.endpoints[0].width();
        let jets = end + self.endpoints[1].width();
        Ok(Packing {
            layout: self,
            n,
            d,
            a,
            ends: [start, end],
            jets,
        })
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Packing {
    layout: Layout,
    n: usize,
    d: usize,
    a: usize,
    ends: [usize; 2],
    jets: usize,
}
impl Packing {
    pub fn layout(self) -> Layout {
        self.layout
    }
    pub fn param_len(self) -> usize {
        self.jets + 3 * self.n * self.d
    }
    pub fn output_len(self) -> usize {
        2 * self.n + 1 + (self.n - 2) * self.d
    }
    pub fn velocity(self, i: usize, j: usize) -> usize {
        if self.layout.velocity == VelocityLayout::Node {
            i * self.d + j
        } else {
            j
        }
    }
    pub fn acceleration(self, j: usize) -> usize {
        self.a + j
    }
    pub fn jerk(self, j: usize) -> usize {
        self.a + self.d + j
    }
    pub fn endpoints(self) -> [usize; 2] {
        self.ends
    }
    pub fn jet(self, i: usize, j: usize) -> [usize; 3] {
        std::array::from_fn(|k| self.jets + (k * self.n + i) * self.d + j)
    }
}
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
        if self.params[..s.pack.ends[0]].iter().any(|&v| v <= 0.) {
            return Err(InvalidInput("nonpositive limit"));
        }
        for (kind, k) in s.pack.layout.endpoints.into_iter().zip(s.pack.ends) {
            if matches!(kind, EndpointKind::Box | EndpointKind::Lower)
                && (self.params[k] < 0.
                    || kind == EndpointKind::Box && self.params[k + 1] < self.params[k])
            {
                return Err(InvalidInput("invalid endpoint bounds"));
            }
        }
        Ok(())
    }
}
#[derive(Debug, Clone)]
pub struct Spec {
    pub(super) pack: Packing,
    pub(super) s: Vec<f64>,
    pub(super) d: usize,
    pub(super) free: Vec<Option<usize>>,
    pub(super) count: usize,
    pub(super) options: Options,
}
impl Spec {
    pub fn new(s: &[f64], d: usize, stops: &[usize], options: Options) -> Result<Self, JerkError> {
        Self::with_layout(s, d, stops, options, Layout::default())
    }
    pub fn with_layout(
        s: &[f64],
        d: usize,
        stops: &[usize],
        options: Options,
        layout: Layout,
    ) -> Result<Self, JerkError> {
        let n = s.len();
        let pack = layout.packing(n, d)?;
        if s[0] != 0. || s[n - 1] != 1. || s.windows(2).any(|w| !w[0].is_finite() || w[1] <= w[0]) {
            return Err(InvalidInput("grid or joint count"));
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
        let mut free = vec![Some(0); n];
        for &i in stops {
            free[i] = None
        }
        for (i, kind) in [0, n - 1].into_iter().zip(layout.endpoints) {
            if kind == EndpointKind::Fixed {
                free[i] = None
            }
        }
        let count = number(&mut free);
        Ok(Self {
            pack,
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
        self.pack.param_len()
    }
    pub fn output_len(&self) -> usize {
        self.pack.output_len()
    }
    pub fn free_indices(&self) -> &[Option<usize>] {
        &self.free
    }
    pub(super) fn span(&self, i: usize) -> f64 {
        2. * (self.s[i + 1] - self.s[i])
    }
    pub(super) fn jet(&self, i: usize, j: usize) -> [usize; 3] {
        self.pack.jet(i, j)
    }
    pub fn packing(&self) -> Packing {
        self.pack
    }
    pub(super) fn endpoint(&self, i: usize) -> Option<(EndpointKind, usize)> {
        let side = if i == 0 {
            0
        } else if i == self.n() - 1 {
            1
        } else {
            return None;
        };
        Some((self.pack.layout.endpoints[side], self.pack.ends[side]))
    }
    pub(super) fn fixed_ends(&self) -> bool {
        self.free[0].is_none() && self.free[self.n() - 1].is_none()
    }
    pub(super) fn center(&self, i: usize) -> bool {
        i > 0 && i + 1 < self.n() && self.free[i].is_some()
    }
    pub(super) fn boundary(&self, i: usize) -> Option<usize> {
        self.endpoint(i)
            .filter(|_| self.free[i].is_none())
            .map(|(_, k)| k)
    }
    pub(super) fn bounds(&self, p: &[f64], i: usize) -> [f64; 2] {
        match self.endpoint(i) {
            Some((EndpointKind::Box, k)) => [p[k], p[k + 1]],
            Some((EndpointKind::Lower, k)) => [p[k], f64::INFINITY],
            _ => [0., f64::INFINITY],
        }
    }
    pub(super) fn resolve(&mut self, p: &[f64]) {
        for i in [0, self.n() - 1] {
            if let Some((EndpointKind::Box, k)) = self.endpoint(i) {
                if p[k] == p[k + 1] {
                    self.free[i] = None
                }
            }
        }
        self.count = number(&mut self.free);
    }
    pub(super) fn speed(&self, p: &[f64], x: &[f64], i: usize) -> f64 {
        self.boundary(i).map_or_else(|| x[i].sqrt(), |k| p[k])
    }
    pub(super) fn check(&self, input: Inputs) -> Result<Vec<[f64; 2]>, (Status, &'static str)> {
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
        if p[..self.pack.ends[0]].iter().any(|v| !square_ok(*v)) {
            return Err((Status::InsufficientAccuracy, "limit square"));
        }
        let mut equality = false;
        for i in [0, self.n() - 1] {
            let Some(k) = self.boundary(i) else { continue };
            let v = p[k];
            if v < 0. {
                return Err((Status::Infeasible, "negative speed"));
            }
            if !square_ok(v) {
                return Err((Status::InsufficientAccuracy, "endpoint square"));
            }
            for j in 0..self.d {
                let qv = p[self.jet(i, j)[0]].abs() * v;
                if qv > p[self.pack.velocity(i, j)] {
                    return Err((Status::Infeasible, "endpoint velocity"));
                }
                equality |= qv == p[self.pack.velocity(i, j)];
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
                let [lo, hi] = self.bounds(p, i);
                if !square_ok(lo)
                    || hi.is_finite()
                        && (!square_ok(hi) || successor(lo) >= hi || successor(lo * lo) >= hi * hi)
                {
                    return Err((Status::InsufficientAccuracy, "endpoint interior"));
                }
                let mut cap = upper(hi * hi);
                for j in 0..self.d {
                    let q = p[self.jet(i, j)[0]].abs();
                    if q > 0. {
                        cap = cap.min(upper((p[self.pack.velocity(i, j)] / q).powi(2)));
                    }
                }
                let low = lower(lo * lo).max(0.);
                if low > cap {
                    return Err((Status::Infeasible, "empty velocity range"));
                }
                [low, cap]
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
                        let bound = p[self.pack.acceleration(j)];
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
        Ok(intervals)
    }
}
fn number(free: &mut [Option<usize>]) -> usize {
    let mut count = 0;
    for k in free.iter_mut().flatten() {
        *k = count;
        count += 1
    }
    count
}
fn successor(x: f64) -> f64 {
    f64::from_bits(x.abs().to_bits() + 1)
}
fn square_ok(x: f64) -> bool {
    (x * x).is_finite() && (x == 0. || x * x > 0.)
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
