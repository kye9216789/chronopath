use super::{rows::*, *};
use JerkError::{InvalidInput, Product};

#[derive(Clone, Copy)]
enum Source {
    Free(usize),
    Param(usize),
}
impl Point<'_> {
    pub(super) fn mixed(self, mut emit: impl FnMut(usize, usize, f64)) {
        let Self { s, p, x, stage } = self;
        let mu = s.options.mu;
        for i in 0..s.n() - 1 {
            let w = self.speed(i) + self.speed(i + 1);
            for k in [i, i + 1] {
                if let Some(row) = s.free[k] {
                    for l in [i, i + 1] {
                        if let Some(param) = s.boundary(l) {
                            emit(row, param, s.span(i) / (self.speed(k) * w.powi(3)));
                        }
                    }
                }
            }
        }
        let mut slack = |start: usize, value: f64, c: Triple, param: usize, ds: f64, dc: Triple| {
            for (k, &idx) in s.free[start..].iter().take(3).enumerate() {
                if let Some(row) = idx {
                    emit(row, param, mu / value * (c[k] * (ds / value) - dc[k]));
                }
            }
        };
        for i in 0..s.n() {
            let t = x[i];
            if s.free[i].is_some() {
                if let Some((kind, k)) = s.endpoint(i) {
                    if matches!(kind, EndpointKind::Lower | EndpointKind::Box) {
                        slack(i, t - p[k].powi(2), [1., 0., 0.], k, -2. * p[k], [0.; 3]);
                    }
                    if kind == EndpointKind::Box {
                        slack(
                            i,
                            p[k + 1].powi(2) - t,
                            [-1., 0., 0.],
                            k + 1,
                            2. * p[k + 1],
                            [0.; 3],
                        );
                    }
                }
                for j in 0..s.d {
                    let q = s.jet(i, j)[0];
                    let vel = s.pack.velocity(i, j);
                    let v = p[vel] * p[vel] - p[q] * p[q] * t;
                    let c = [-p[q] * p[q], 0., 0.];
                    slack(i, v, c, vel, 2. * p[vel], [0.; 3]);
                    slack(i, v, c, q, -2. * p[q] * t, [-2. * p[q], 0., 0.]);
                }
            }
            if i + 1 < s.n() {
                let h = s.span(i);
                let u = (x[i + 1] - t) / h;
                let d = [-1. / h, 1. / h, 0.];
                for k in [i, i + 1] {
                    let mut e = [0.; 3];
                    e[k - i] = 1.;
                    for j in 0..s.d {
                        let [q, r, _] = s.jet(k, j);
                        let limit = s.pack.acceleration(j);
                        for sign in [-1., 1.] {
                            let a = p[limit] + sign * (p[q] * u + p[r] * x[k]);
                            let c = combine(sign * p[q], d, sign * p[r], e);
                            slack(i, a, c, limit, 1., [0.; 3]);
                            slack(i, a, c, q, sign * u, d.map(|v| v * sign));
                            slack(i, a, c, r, sign * x[k], e.map(|v| v * sign));
                            for l in [i, i + 1] {
                                if let Some(b) = s.boundary(l) {
                                    slack(i, a, c, b, c[l - i] * 2. * p[b], [0.; 3]);
                                }
                            }
                        }
                    }
                }
            }
            if !s.center(i) {
                continue;
            }
            let st = Stencil::new(s, i);
            let basis = st.basis([x[i - 1], t, x[i + 1]]);
            let (alpha, winner, _) = self.cap(i);
            let alpha = if let Stage::Frozen(y) = stage {
                1. / y[i].sqrt()
            } else {
                alpha
            };
            let q = s.jet(i, winner)[0];
            let winner = s.pack.velocity(i, winner);
            for j in 0..s.d {
                let indices = s.jet(i, j);
                let jet = indices.map(|k| p[k]);
                let a = dot(jet, basis);
                let l = st.coefficients(jet);
                let limit = s.pack.jerk(j);
                let mut column = |param: usize, da: f64, dl: Triple, dj: f64, dalpha: f64| {
                    if matches!(stage, Stage::Exact) {
                        let c = combine(-a * a, E, -2. * t * a, l);
                        let dc = combine(
                            -2. * a * da,
                            E,
                            1.,
                            combine(-2. * t * da, l, -2. * t * a, dl),
                        );
                        slack(
                            i - 1,
                            p[limit].powi(2) - t * a * a,
                            c,
                            param,
                            2. * p[limit] * dj - 2. * t * a * da,
                            dc,
                        );
                    } else {
                        let shape = 0.5 * alpha * (3. - t * alpha * alpha);
                        let db = shape * dj + 1.5 * p[limit] * (1. - t * alpha * alpha) * dalpha;
                        let dc = -0.5 * alpha.powi(2) * (alpha * dj + 3. * p[limit] * dalpha);
                        for sign in [-1., 1.] {
                            slack(
                                i - 1,
                                p[limit] * shape + sign * a,
                                combine(-0.5 * p[limit] * alpha.powi(3), E, sign, l),
                                param,
                                db + sign * da,
                                combine(dc, E, sign, dl),
                            );
                        }
                    }
                };
                column(limit, 0., [0.; 3], 1., 0.);
                for k in 0..3 {
                    let mut e = [0.; 3];
                    e[k] = 1.;
                    column(indices[k], basis[k], st.coefficients(e), 0., 0.);
                    if let Some(b) = s.boundary(i - 1 + k) {
                        column(b, l[k] * 2. * p[b], [0.; 3], 0., 0.);
                    }
                }
                if matches!(stage, Stage::Cap) {
                    column(q, 0., [0.; 3], 0., p[q].signum() / p[winner]);
                    column(winner, 0., [0.; 3], 0., -alpha / p[winner]);
                }
            }
        }
    }
    fn outputs(self, y: &[f64], mut emit: impl FnMut(usize, Source, f64)) {
        let Self { s, p, x, .. } = self;
        let n = s.n();
        let sample = y.len() - 1;
        let (segment, tau) = self.sample(y[0]);
        let speed = self.speed(segment) + y[n + 1 + segment] * tau;
        let dx = |i: usize| {
            s.free[i]
                .map(|k| (Source::Free(k), 1.))
                .or_else(|| s.boundary(i).map(|k| (Source::Param(k), 2. * p[k])))
        };
        let dv = |i: usize| {
            s.free[i]
                .map(|k| (Source::Free(k), 0.5 / self.speed(i)))
                .or_else(|| s.boundary(i).map(|k| (Source::Param(k), 1.)))
        };
        for i in 0..n {
            if let Some((src, v)) = dx(i) {
                emit(1 + i, src, v)
            }
            if i + 1 < n {
                let w = self.speed(i) + self.speed(i + 1);
                for k in [i, i + 1] {
                    if let Some((src, v)) = dv(k) {
                        let dt = -s.span(i) / w / w * v;
                        emit(0, src, dt);
                        emit(
                            sample,
                            src,
                            speed * (s.options.fraction - f64::from(i < segment)) * dt,
                        );
                    }
                    if let Some((src, v)) = dx(k) {
                        let du = if k == i { -v } else { v } / s.span(i);
                        emit(n + 1 + i, src, du);
                        if i == segment {
                            emit(sample, src, 0.5 * tau * tau * du)
                        }
                    }
                }
            }
            if i == segment {
                if let Some((src, v)) = dv(i) {
                    emit(sample, src, tau * v)
                }
            }
            if !s.center(i) {
                continue;
            }
            let st = Stencil::new(s, i);
            let basis = st.basis([x[i - 1], x[i], x[i + 1]]);
            for j in 0..s.d {
                let row = 2 * n + (i - 1) * s.d + j;
                let indices = s.jet(i, j);
                let jet = indices.map(|k| p[k]);
                let l = st.coefficients(jet);
                if let Some((src, v)) = dv(i) {
                    emit(row, src, v * dot(basis, jet))
                }
                for k in 0..3 {
                    emit(row, Source::Param(indices[k]), self.speed(i) * basis[k]);
                    if let Some((src, v)) = dx(i - 1 + k) {
                        emit(row, src, self.speed(i) * l[k] * v)
                    }
                }
            }
        }
    }
}
impl Prepared {
    pub fn jvp(&self, direction: &[f64], out: &mut [f64]) -> Result<f64, JerkError> {
        self.product(direction, out, false)
    }
    pub fn vjp(&self, weights: &[f64], out: &mut [f64]) -> Result<f64, JerkError> {
        self.product(weights, out, true)
    }
    fn product(&self, seed: &[f64], out: &mut [f64], transpose: bool) -> Result<f64, JerkError> {
        let s = &self.spec;
        let (p, y) = (s.param_len(), s.output_len());
        if (seed.len(), out.len()) != if transpose { (y, p) } else { (p, y) } {
            return Err(InvalidInput("product width"));
        }
        out.fill(0.);
        let Some(x) = self.x() else { return Ok(0.) };
        let factor = self
            .factor
            .as_ref()
            .ok_or(Product("sensitivities unavailable"))?;
        if !seed.iter().all(|v| v.is_finite()) {
            return Err(Product("nonfinite seed"));
        }
        let ties = [0, s.n() - 1].map(|i| {
            s.boundary(i)
                .filter(|_| matches!(s.endpoint(i), Some((EndpointKind::Box, _))))
        });
        let tangent = |k: usize| {
            if ties.contains(&Some(k)) {
                0.5 * seed[k] + 0.5 * seed[k + 1]
            } else {
                seed[k]
            }
        };
        let point = Point {
            s,
            p: &self.params,
            x,
            stage: Stage::target(s.options.model),
        };
        let mut b = vec![Sum::default(); s.count];
        let mut result = vec![Sum::default(); out.len()];
        let y = &self.result.output;
        if transpose {
            point.outputs(y, |i, src, v| match src {
                Source::Free(k) => b[k].add(seed[i] * v),
                Source::Param(k) => result[k].add(seed[i] * v),
            });
        } else {
            point.mixed(|i, k, v| b[i].add(-v * tangent(k)));
        }
        let rhs = b.iter().map(|a| a.value).collect::<Vec<_>>();
        let (solution, res) = factor
            .solve(&rhs, |v, out| point.apply(None, 0., v, out))
            .ok_or(Product("linear residual"))?;
        if transpose {
            point.mixed(|i, k, v| result[k].add(-solution[i] * v));
        } else {
            point.outputs(y, |i, src, v| {
                result[i].add(
                    v * match src {
                        Source::Free(k) => solution[k],
                        Source::Param(k) => tangent(k),
                    },
                )
            });
        }
        if !result.iter().all(|a| a.value.is_finite()) {
            return Err(Product("nonfinite product"));
        }
        for (v, a) in out.iter_mut().zip(result) {
            *v = a.value;
        }
        if transpose {
            for k in ties.into_iter().flatten() {
                out[k] *= 0.5;
                out[k + 1] = out[k]
            }
        }
        Ok(res)
    }
}
