use super::{Model, Spec};
use crate::pentadiag::{Bands, norm};

pub(super) type Triple = [f64; 3];
pub(super) const E: Triple = [0., 1., 0.];
pub(super) fn combine(a: f64, x: Triple, b: f64, y: Triple) -> Triple {
    std::array::from_fn(|k| a * x[k] + b * y[k])
}
#[derive(Clone, Default)]
pub(super) struct Sum {
    pub value: f64,
    error: f64,
}
impl Sum {
    pub fn add(&mut self, x: f64) {
        let y = x - self.error;
        let t = self.value + y;
        self.error = (t - self.value) - y;
        self.value = t;
    }
}
#[derive(Clone, Copy)]
pub(super) struct Stencil {
    left: f64,
    right: f64,
}
impl Stencil {
    pub fn new(s: &Spec, i: usize) -> Self {
        Self {
            left: s.span(i - 1),
            right: s.span(i),
        }
    }
    pub fn basis(&self, x: Triple) -> Triple {
        let l = (x[1] - x[0]) / self.left;
        let r = (x[2] - x[1]) / self.right;
        let w = self.left + self.right;
        [
            4. * (r - l) / w,
            3. * (self.right * l + self.left * r) / w,
            x[1],
        ]
    }
    pub fn coefficients(&self, jet: Triple) -> Triple {
        std::array::from_fn(|k| {
            let mut unit = [0.; 3];
            unit[k] = 1.;
            dot(self.basis(unit), jet)
        })
    }
}
pub(super) fn dot(x: Triple, y: Triple) -> f64 {
    x[0].mul_add(y[0], x[1].mul_add(y[1], x[2] * y[2]))
}
#[derive(Clone, Copy)]
pub(super) enum Stage<'a> {
    Cap,
    Exact,
    Frozen(&'a [f64]),
    Restore(&'a [f64]),
}
impl Stage<'_> {
    pub fn target(m: Model) -> Self {
        if m == Model::A {
            Self::Cap
        } else {
            Self::Exact
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct Point<'a> {
    pub s: &'a Spec,
    pub p: &'a [f64],
    pub x: &'a [f64],
    pub stage: Stage<'a>,
}
struct Slack {
    start: usize,
    value: f64,
    c: Triple,
    scale: f64,
}
impl Slack {
    fn affine(start: usize, value: f64, c: Triple, scale: f64) -> Self {
        Self {
            start,
            value,
            c,
            scale,
        }
    }
}
#[derive(Debug)]
pub(super) struct System {
    pub value: f64,
    pub g: Vec<f64>,
    pub h: Bands,
    pub minimum: f64,
}
impl System {
    pub fn residual(&self) -> f64 {
        norm(&self.g)
    }
}
impl Point<'_> {
    pub fn speed(self, i: usize) -> f64 {
        self.s.speed(self.p, self.x, i)
    }
    pub fn cap(self, i: usize) -> (f64, usize, bool) {
        let mut peak = 0.;
        let mut winner = 0;
        let mut tie = false;
        for j in 0..self.s.d {
            let ratio = self.p[self.s.jet(i, j)[0]].abs() / self.p[j];
            if ratio > peak {
                peak = ratio;
                winner = j;
                tie = false
            } else if ratio == peak {
                tie = true
            }
        }
        (peak, winner, tie)
    }
    fn slacks(self, mut visit: impl FnMut(Slack)) {
        let Self { s, p, x, stage } = self;
        for i in 0..s.n() {
            let t = x[i];
            if s.free[i].is_some() {
                visit(Slack::affine(i, t, [1., 0., 0.], 1.));
            }
            for j in 0..s.d {
                let q = p[s.jet(i, j)[0]];
                let bound = p[j] * p[j];
                visit(Slack::affine(i, bound - q * q * t, [-q * q, 0., 0.], bound));
            }
            if i + 1 < s.n() {
                let h = s.span(i);
                let u = (x[i + 1] - t) / h;
                for k in [i, i + 1] {
                    for j in 0..s.d {
                        let [q, r, _] = s.jet(k, j).map(|a| p[a]);
                        let bound = p[s.d + j];
                        let a = q * u + r * x[k];
                        let mut coeff = [-q / h, q / h, 0.];
                        coeff[k - i] += r;
                        for sign in [-1., 1.] {
                            visit(Slack::affine(
                                i,
                                bound + sign * a,
                                coeff.map(|c| sign * c),
                                bound,
                            ));
                        }
                    }
                }
            }
            if s.free[i].is_none() {
                continue;
            }
            let st = Stencil::new(s, i);
            let basis = st.basis([x[i - 1], t, x[i + 1]]);
            let alpha = match stage {
                Stage::Cap => self.cap(i).0,
                Stage::Frozen(y) => 1. / y[i].sqrt(),
                Stage::Restore(_) => 1. / t.sqrt(),
                Stage::Exact => 0.,
            };
            for j in 0..s.d {
                let jet = s.jet(i, j).map(|a| p[a]);
                let a = dot(jet, basis);
                let l = st.coefficients(jet);
                let limit = p[2 * s.d + j];
                {
                    let bound = limit * alpha * (3. - t * alpha * alpha) * 0.5;
                    for sign in [-1., 1.] {
                        visit(Slack::affine(
                            i - 1,
                            bound + sign * a,
                            combine(-0.5 * limit * alpha.powi(3), E, sign, l),
                            if let Stage::Restore(y) = stage {
                                limit / y[i].sqrt()
                            } else {
                                limit * alpha
                            },
                        ));
                    }
                }
            }
        }
    }
    pub fn fraction(self, step: &[f64]) -> f64 {
        let mut fraction = 1.0_f64;
        let point = if matches!(self.stage, Stage::Exact) {
            Self {
                stage: Stage::Frozen(self.x),
                ..self
            }
        } else {
            self
        };
        point.slacks(|r| {
            let change: f64 =
                r.c.iter()
                    .zip(&point.s.free[r.start..])
                    .filter_map(|(v, k)| k.map(|i| v * step[i]))
                    .sum();
            if !change.is_finite() || r.value <= 0. {
                fraction = 0.;
            } else if change < 0. {
                fraction = fraction.min(-0.995 * r.value / change);
            }
        });
        fraction
    }
    pub fn value(self, merit: Option<f64>) -> Option<f64> {
        let mut g = vec![0.; self.s.count];
        self.assemble(merit, &mut g, |_, _, _| {})
            .map(|(value, _)| value)
    }
    pub fn system(self, merit: Option<f64>, mut bands: Bands) -> Option<System> {
        let mut g = vec![0.; self.s.count];
        bands.reset(g.len());
        let result = self.assemble(merit, &mut g, |i, j, v| bands.0[i][i - j] += v)?;
        if !bands.0.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        Some(System {
            value: result.0,
            g,
            h: bands,
            minimum: result.1,
        })
    }
    pub fn apply(self, merit: Option<f64>, shift: f64, x: &[f64], out: &mut [f64]) {
        let mut g = vec![0.; x.len()];
        if self
            .assemble(merit, &mut g, |i, j, v| {
                out[i] = v.mul_add(x[j], out[i]);
                if i != j {
                    out[j] = v.mul_add(x[i], out[j]);
                }
            })
            .is_none()
        {
            out.fill(f64::NAN);
        }
        for (v, q) in out.iter_mut().zip(x) {
            *v += shift * q;
        }
    }
    fn assemble(
        self,
        merit: Option<f64>,
        g: &mut [f64],
        mut entry: impl FnMut(usize, usize, f64),
    ) -> Option<(f64, f64)> {
        let Self { s, x, .. } = self;
        let mut value = Sum::default();
        let mut minimum = f64::INFINITY;
        let mut valid = true;
        if merit.is_none() {
            for i in 0..s.n() - 1 {
                let w = self.speed(i) + self.speed(i + 1);
                let dt = s.span(i) / w;
                if !(dt > 0. && dt.is_finite()) {
                    return None;
                }
                value.add(dt);
                for (k, &state) in x.iter().enumerate().skip(i).take(2) {
                    if let Some(row) = s.free[k] {
                        let grad = -dt / (2. * self.speed(k) * w);
                        g[row] += grad;
                        entry(row, row, -grad / (2. * state));
                        for l in i..=k {
                            if let Some(col) = s.free[l] {
                                entry(row, col, -grad / (self.speed(l) * w));
                            }
                        }
                    }
                }
            }
        }
        self.slacks(|r| {
            let a = r.value;
            if !a.is_finite() || !r.c.iter().all(|v| v.is_finite()) {
                valid = false;
                return;
            }
            minimum = minimum.min(a);
            let (first, second) = if let Some(delta) = merit {
                let error = a / r.scale - delta;
                if !error.is_finite() {
                    valid = false;
                    return;
                }
                if error >= 0. {
                    return;
                }
                value.add(0.5 * error * error);
                (error / r.scale, 1. / r.scale.powi(2))
            } else {
                if a <= 0. {
                    valid = false;
                    return;
                }
                value.add(-s.options.mu * a.ln());
                let first = -s.options.mu / a;
                (first, -first / a)
            };
            let local = &s.free[r.start..];
            for (k, &row) in local.iter().take(3).enumerate() {
                let Some(row) = row else { continue };
                g[row] += first * r.c[k];
                for (l, &col) in local.iter().take(k + 1).enumerate() {
                    let Some(col) = col else { continue };
                    let h = second * r.c[k] * r.c[l];

                    entry(row, col, h);
                }
            }
        });
        (valid && value.value.is_finite() && norm(g).is_finite()).then_some((value.value, minimum))
    }
}
