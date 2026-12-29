use super::{Equilibrated, Failure, Options, System};
use crate::{
    cone::{ConeGrid, ConeRow},
    grid::Endpoint,
};

struct Evaluation {
    h: System,
    time: Vec<f64>,
    slacks: Vec<f64>,
    margin: f64,
    mixed: Vec<(usize, [f64; 2])>,
    cross: [f64; 2],
}

pub struct PreparedCone {
    pub x: Vec<f64>,
    pub u: Vec<f64>,
    pub seconds: f64,
    pub min_cone_margin: f64,
    pub residual_inf: f64,
    pub scaled_residual: f64,
    spans: Vec<f64>,
    eval: Evaluation,
    factor: Equilibrated,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(crate) device: Option<crate::cuda::ConeFactors>,
}

struct Local {
    t: f64,
    z: Vec<f64>,
    dt: [f64; 2],
    dz: Vec<[f64; 2]>,
    weight: f64,
    v: [f64; 2],
    basis: [f64; 3],
    derivative: [[f64; 2]; 3],
}
impl Local {
    fn mixed(&self, j: usize, k: usize) -> [f64; 2] {
        let (a, b) = if j == 0 {
            (self.t, self.dt)
        } else {
            (-self.z[j - 1], self.dz[j - 1].map(|x| -x))
        };
        let p = self.basis[k];
        std::array::from_fn(|l| {
            self.weight * (2. * self.v[l] * a * p - b[l] * p - a * self.derivative[k][l])
        })
    }
}

impl Evaluation {
    fn face(
        &mut self,
        i: usize,
        mut r: ConeRow,
        at: Endpoint,
        x: &[f64],
        span: f64,
        mu: f64,
    ) -> Result<Local, Failure> {
        let normalization = r.normalize();
        let left = matches!(at, Endpoint::Left);
        let basis = [(x[i + 1] - x[i]) / span, x[i + usize::from(!left)], 1.];
        let derivative = [
            [-1. / span, 1. / span],
            if left { [1., 0.] } else { [0., 1.] },
            [0., 0.],
        ];
        let grad =
            |a: f64, b: f64| std::array::from_fn(|j| a * derivative[0][j] + b * derivative[1][j]);
        let t = r.rhs - r.a * basis[0] - r.b * basis[1];
        let dt = grad(-r.a, -r.b);
        let z: Vec<_> =
            r.p.iter()
                .map(|p| p[0] * basis[0] + p[1] * basis[1] + p[2])
                .collect();
        let dz: Vec<_> = r.p.iter().map(|p| grad(p[0], p[1])).collect();
        let n = z.iter().copied().fold(0., f64::hypot);
        let lo = t - n;
        let hi = t + n;
        if lo <= 0. || !hi.is_finite() || !lo.is_normal() {
            return Err(Failure::Numerical);
        }
        self.slacks.push(lo);
        let degree = if z.is_empty() {
            1.
        } else {
            self.margin = self.margin.min(lo / normalization);
            self.slacks.push(hi);
            2.
        };
        let weight = mu * degree / lo / hi;
        let v: [f64; 2] = std::array::from_fn(|j| {
            (t * dt[j] - z.iter().zip(&dz).map(|(a, b)| a * b[j]).sum::<f64>()) / lo / hi
        });
        let h = |j: usize, k: usize| {
            2. * degree * mu * v[j] * v[k]
                - weight * (dt[j] * dt[k] - dz.iter().map(|d| d[j] * d[k]).sum::<f64>())
        };
        for (j, &a) in v.iter().enumerate() {
            self.h.accumulate(i + j, -degree * mu * a, h(j, j))
        }
        self.h.off[i] += h(0, 1);
        Ok(Local {
            t,
            z,
            dt,
            dz,
            weight: weight * normalization,
            v,
            basis,
            derivative,
        })
    }
    fn change(&self, new: &Self, mu: f64, x: &[f64], y: &[f64], spans: &[f64]) -> f64 {
        let mut d = 0.;
        for (i, &s) in spans.iter().enumerate() {
            let a = x[i].sqrt() + x[i + 1].sqrt();
            let b = y[i].sqrt() + y[i + 1].sqrt();
            for j in i..=i + 1 {
                if y[j] != x[j] {
                    d += s / a / b * ((x[j] - y[j]) / (x[j].sqrt() + y[j].sqrt()))
                }
            }
        }
        for (&a, &b) in self.slacks.iter().zip(&new.slacks) {
            d -= mu * ((b - a) / a).ln_1p()
        }
        d
    }
}

impl ConeGrid {
    fn evaluate(&self, x: &[f64], mu: f64, retain: bool) -> Result<Evaluation, Failure> {
        let n = x.len();
        let mut e = Evaluation {
            h: System {
                g: vec![0.; n],
                diag: vec![0.; n],
                off: vec![0.; n - 1],
                scale: vec![0.; n],
                seconds: 0.,
            },
            time: vec![0.; n],
            slacks: vec![],
            margin: f64::INFINITY,
            mixed: vec![],
            cross: [0.; 2],
        };
        for (i, &a) in x.iter().enumerate().take(n - 1).skip(1) {
            if a <= 0. {
                return Err(Failure::Numerical);
            }
            e.slacks.push(a);
            e.h.accumulate(i, -mu / a, mu / a / a)
        }
        for (i, &s) in self.spans.iter().enumerate() {
            let v = [x[i].sqrt(), x[i + 1].sqrt()];
            let sum = v[0] + v[1];
            let time = s / sum;
            e.h.seconds += time;
            for (k, &a) in v.iter().enumerate() {
                let j = i + k;
                if a == 0. {
                    continue;
                }
                let g = 0.5 * time / sum / a;
                e.time[j] -= g;
                e.h.accumulate(j, -g, g * (0.5 / x[j] + 1. / a / sum))
            }
            if v[0] * v[1] > 0. {
                e.h.off[i] = 0.5 * time / sum / sum / v[0] / v[1]
            }
            let mut faces = self.faces(i);
            for _ in &self.linear[i] {
                let (at, l) = faces.next().unwrap();
                let (_, u) = faces.next().unwrap();
                let lo = e.face(i, l, at, x, s, mu)?;
                let hi = e.face(i, u, at, x, s, mu)?;
                if retain {
                    for k in 0..2 {
                        let a = lo.mixed(0, k);
                        let b = hi.mixed(0, k);
                        e.mixed.push((i, [a[0] - b[0], a[1] - b[1]]))
                    }
                    e.mixed.push((i, lo.mixed(0, 2).map(|a| -a)));
                    e.mixed.push((i, hi.mixed(0, 2)))
                }
            }
            for (at, r) in faces {
                let f = e.face(i, r, at, x, s, mu)?;
                if retain {
                    for j in 0..=f.z.len() {
                        for k in 0..3 {
                            let sign = if j == 0 && k < 2 { -1. } else { 1. };
                            e.mixed.push((i, f.mixed(j, k).map(|a| a * sign)))
                        }
                    }
                }
            }
        }
        for (_, f) in self.faces(n - 1) {
            let f = e.face(n - 2, f, Endpoint::Right, x, self.spans[n - 2], mu)?;
            if retain {
                e.mixed.extend(std::iter::repeat_n(
                    (n - 2, [0.; 2]),
                    if f.z.is_empty() { 2 } else { 3 + 3 * f.z.len() },
                ))
            }
        }
        for (k, j) in [0, n - 1].into_iter().enumerate() {
            e.h.g[j] = 0.;
            e.h.diag[j] = 1.;
            e.h.scale[j] = 0.;
            let a = if k == 0 { 0 } else { n - 2 };
            e.cross[k] = e.h.off[a];
            e.h.off[a] = 0.
        }
        if !e.h.seconds.is_finite()
            || e.h
                .g
                .iter()
                .chain(&e.h.diag)
                .chain(&e.h.off)
                .chain(&e.h.scale)
                .any(|a| !a.is_finite())
        {
            return Err(Failure::Numerical);
        }
        Ok(e)
    }
    pub(crate) fn finish_cone(
        &self,
        x: Vec<f64>,
        mu: f64,
        tol: f64,
    ) -> Result<PreparedCone, Failure> {
        let eval = self.evaluate(&x, mu, true)?;
        let (residual_inf, scaled_residual) = eval.h.residual();
        if scaled_residual > tol
            || x.windows(2)
                .enumerate()
                .any(|(i, w)| !self.certify(i, w[0], w[1], true))
            || !self.certify(x.len() - 1, x[x.len() - 1], x[x.len() - 1], true)
        {
            return Err(Failure::Numerical);
        }
        let factor = Equilibrated::new(&eval.h)?;
        let u = x
            .windows(2)
            .zip(&self.spans)
            .map(|(w, s)| (w[1] - w[0]) / s)
            .collect();
        Ok(PreparedCone {
            x,
            u,
            seconds: eval.h.seconds,
            min_cone_margin: eval.margin,
            residual_inf,
            scaled_residual,
            spans: self.spans.clone(),
            eval,
            factor,
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            device: None,
        })
    }
    pub fn prepare(&self, start: f64, end: f64, options: Options) -> Result<PreparedCone, Failure> {
        if !options.mu.is_normal()
            || options.mu <= 0.
            || !options.tolerance.is_finite()
            || options.tolerance <= 0.
            || options.max_iterations == 0
        {
            return Err(Failure::InvalidOptions);
        }
        let mut x = self.phase_one(start, end)?;
        let mut mu = if options.mu < 1e-3 {
            (options.mu * 16384.).min(0.02)
        } else {
            options.mu
        };
        for _ in 0..options.max_iterations {
            let e = self.evaluate(&x, mu, false)?;
            let res = e.h.residual().1;
            if mu > options.mu && res <= 0.05 {
                mu = (mu * 0.125).max(options.mu);
                continue;
            }
            if mu == options.mu && res <= options.tolerance {
                return self.finish_cone(x, mu, options.tolerance);
            }
            let d = super::direction(&e.h)?.direction;
            let mut a = 1.;
            let mut accepted = false;
            for _ in 0..64 {
                let y: Vec<_> = x.iter().zip(&d).map(|(v, b)| v + a * b).collect();
                let slope =
                    e.h.g
                        .iter()
                        .zip(&x)
                        .zip(&y)
                        .map(|((g, b), c)| g * (c - b))
                        .sum::<f64>();
                if slope < 0. {
                    if let Ok(next) = self.evaluate(&y, mu, false) {
                        if e.change(&next, mu, &x, &y, &self.spans) <= 1e-4 * slope
                            || res < 1e-5 && next.h.residual().1 < res * 0.5
                        {
                            x = y;
                            accepted = true;
                            break;
                        }
                    }
                }
                a *= 0.5
            }
            if !accepted {
                return Err(Failure::Numerical);
            }
        }
        Err(Failure::Numerical)
    }
}

impl PreparedCone {
    pub fn parameters(&self) -> usize {
        2 + self.eval.mixed.len()
    }
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(crate) fn refine(self, grid: &ConeGrid, mu: f64) -> Self {
        let rhs: Vec<_> = self.eval.h.g.iter().map(|g| -g).collect();
        if let Ok(step) = self.factor.solve(&rhs) {
            let x = self
                .x
                .iter()
                .zip(step.direction)
                .map(|(x, d)| x + d)
                .collect();
            if let Ok(candidate) = grid.finish_cone(x, mu, self.scaled_residual) {
                if candidate.scaled_residual < self.scaled_residual {
                    return candidate;
                }
            }
        }
        self
    }
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(crate) fn accepts_factors(&self, factors: &[f64], epsilon: f64) -> bool {
        let h = &self.eval.h;
        let (diag, sub) = factors.split_at(h.diag.len());
        let tolerance = epsilon.sqrt() / self.factor.condition;
        let mut correction = 0.;
        for (i, &pivot) in diag.iter().enumerate() {
            if !pivot.is_normal()
                || pivot <= 0.
                || ((pivot + correction) / h.diag[i] - 1.).abs() > tolerance
            {
                return false;
            }
            if i < h.off.len() {
                let off = pivot * sub[i];
                let error = (off - h.off[i]) / self.factor.scale[i] / self.factor.scale[i + 1];
                if !error.is_finite() || error.abs() > tolerance {
                    return false;
                }
                correction = off * sub[i];
            }
        }
        true
    }
    fn solve(&self, mut b: Vec<f64>) -> Result<Vec<f64>, Failure> {
        b[0] = 0.;
        *b.last_mut().unwrap() = 0.;
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if let Some(device) = &self.device {
            return device.solve(&b).map_err(|_| Failure::Numerical);
        }
        self.factor.cone_sensitivity(&b)
    }
    fn check(&self, d: &[f64], n: usize) -> Result<(), Failure> {
        if d.len() != n || d.iter().any(|a| !a.is_finite()) {
            return Err(Failure::InvalidInput);
        }
        Ok(())
    }
    pub fn jvp(&self, d: &[f64]) -> Result<Vec<f64>, Failure> {
        self.check(d, self.parameters())?;
        let n = self.x.len();
        let mut b = vec![0.; n];
        for k in 0..2 {
            if self.x[k * (n - 1)] == 0. && d[k] != 0. {
                return Err(Failure::InvalidInput);
            }
            b[if k == 0 { 1 } else { n - 2 }] -= self.eval.cross[k] * d[k]
        }
        for (&(i, c), v) in self.eval.mixed.iter().zip(&d[2..]) {
            b[i] -= c[0] * v;
            b[i + 1] -= c[1] * v
        }
        let mut dx = self.solve(b)?;
        dx[0] = d[0];
        dx[n - 1] = d[1];
        let dt = dx.iter().zip(&self.eval.time).map(|(a, b)| a * b).sum();
        let du: Vec<_> = dx
            .windows(2)
            .zip(&self.spans)
            .map(|(w, s)| (w[1] - w[0]) / s)
            .collect();
        dx.extend(du);
        dx.push(dt);
        self.check(&dx, 2 * n)?;
        Ok(dx)
    }
    pub fn vjp(&self, w: &[f64]) -> Result<Vec<f64>, Failure> {
        let n = self.x.len();
        self.check(w, 2 * n)?;
        let mut b: Vec<_> = self
            .eval
            .time
            .iter()
            .zip(w)
            .map(|(a, c)| c + a * w[2 * n - 1])
            .collect();
        for (i, s) in self.spans.iter().enumerate() {
            b[i] -= w[n + i] / s;
            b[i + 1] += w[n + i] / s
        }
        let mut out = vec![b[0], b[n - 1]];
        let z = self.solve(b)?;
        out[0] -= self.eval.cross[0] * z[1];
        out[1] -= self.eval.cross[1] * z[n - 2];
        if self.x[0] == 0. {
            out[0] = 0.
        }
        if self.x[n - 1] == 0. {
            out[1] = 0.
        }
        out.extend(
            self.eval
                .mixed
                .iter()
                .map(|&(i, c)| -c[0] * z[i] - c[1] * z[i + 1]),
        );
        self.check(&out, self.parameters())?;
        Ok(out)
    }
}
