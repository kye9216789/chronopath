use super::{
    Face, INF, Interval, Layout, POS, Result,
    Status::{
        BoundaryOnly, Infeasible, InvalidInput, NonConverged, NumericalFailure, Unbounded,
        Unresolved,
    },
    projection::{Stage, checked, middle},
    terminal, value,
};
use crate::ldlt::Ldlt;

pub(super) struct Problem<'a> {
    layout: &'a Layout,
    p: &'a [f64],
    windows: Vec<Interval>,
    stages: Vec<Vec<Face>>,
    terminal: Vec<Face>,
    regular: bool,
}

fn window(lo: f64, hi: f64, squared: bool) -> Result<Interval> {
    if !lo.is_finite() || lo < 0. || hi.is_nan() || hi < lo {
        return Err(InvalidInput);
    }
    let convert = |v: f64| {
        if squared || v == INF {
            return Ok(v);
        }
        let x = v * v;
        if !x.is_finite() || v > 0. && x == 0. {
            return Err(InvalidInput);
        }
        Ok(x)
    };
    let r = Interval {
        lo: convert(lo)?,
        hi: convert(hi)?,
    };
    if lo != hi && r.lo == r.hi {
        return Err(InvalidInput);
    }
    Ok(r)
}
fn pinned(w: Interval) -> bool {
    w.lo == w.hi
}

impl<'a> Problem<'a> {
    pub(super) fn new(layout: &'a Layout, p: &'a [f64]) -> Result<Self> {
        let last = layout.h.len();
        let mut windows = vec![POS; last + 1];
        windows[0] = window(p[0], p[1], layout.squared)?;
        windows[last] = window(p[2], p[3], layout.squared)?;
        let mut stages = vec![vec![]; last];
        let mut terminal = vec![];
        for (j, &[i, s, _, _]) in layout.rows.iter().enumerate() {
            let target = if s == 3 {
                &mut terminal
            } else {
                &mut stages[(i as usize).min(last - 1)]
            };
            if j < layout.m {
                let row = &p[4 + 4 * j..];
                if !row[0].is_finite()
                    || !row[1].is_finite()
                    || s == 2 && row[0] != 0.
                    || row[2].is_nan()
                    || row[3].is_nan()
                    || row[2] > row[3]
                    || row[2] == INF
                    || row[3] == -INF
                {
                    return Err(InvalidInput);
                }
                if row[2] != -INF {
                    target.push(Face::from_row(layout, p, j, 1.)?)
                }
                if row[3] != INF {
                    target.push(Face::from_row(layout, p, j, -1.)?)
                }
            } else {
                target.push(Face::from_row(layout, p, j, -1.)?)
            }
        }
        if last == 1 && windows[0].hi == 0. && windows[1].hi == 0. {
            return Err(Infeasible);
        }
        let regular = if pinned(windows[last]) {
            terminal::witness(&terminal, windows[last].lo)?;
            true
        } else {
            terminal::project(&terminal, &mut stages[last - 1])?
        };
        for (i, stage) in stages.iter_mut().enumerate() {
            for f in std::mem::take(stage) {
                let varies =
                    |v: &super::Affine| (0..2).any(|k| !pinned(windows[i + k]) && v[k] != 0.);
                let active = std::iter::once(&f.t).chain(&f.z).any(varies);
                if active {
                    stage.push(f)
                } else {
                    let (t, _, norm) = f.eval(windows[i].lo, windows[i + 1].lo);
                    if !t.is_finite() || !norm.is_finite() {
                        return Err(Unresolved);
                    }
                    if t < norm {
                        return Err(Infeasible);
                    }
                    if t > norm && f.partials.iter().any(|(_, _, v)| varies(v)) {
                        stage.push(f)
                    }
                }
            }
        }
        Ok(Self {
            layout,
            p,
            windows,
            stages,
            terminal,
            regular,
        })
    }
    fn seed(&self, margin: f64) -> Result<Vec<f64>> {
        let mut k = self.windows.clone();
        let last = k.len() - 1;
        for r in &mut k {
            if !pinned(*r) && margin > 0. {
                let width = if r.hi.is_finite() {
                    r.hi - r.lo
                } else {
                    r.lo.max(1.)
                };
                r.lo = (r.lo + margin * width).next_up();
                if r.hi.is_finite() {
                    r.hi = (r.hi - margin * width).next_down()
                }
                checked(*r)?;
            }
        }
        let stages: Vec<_> = self
            .stages
            .iter()
            .map(|v| Stage::new(v, false, margin))
            .collect();
        for i in (0..last).rev() {
            k[i] = stages[i].project(k[i], k[i + 1])?;
        }
        for i in 0..last {
            k[i + 1] = Stage::new(&self.stages[i], true, margin).project(k[i + 1], k[i])?;
        }
        let mut x = vec![middle(k[0])];
        for (i, stage) in stages.iter().enumerate() {
            let r = checked(stage.slice(x[i], k[i + 1])?).map_err(|_| Unresolved)?;
            x.push(middle(r));
        }
        if k.iter()
            .zip(&self.windows)
            .any(|(r, w)| pinned(*r) && !pinned(*w))
        {
            return Err(BoundaryOnly);
        }
        if self.stages.iter().flatten().any(|f| f.equality)
            || stages.iter().any(|stage| stage.opposing)
        {
            return Err(BoundaryOnly);
        }
        self.verify(&x)?;
        if k.iter().any(|v| v.hi == INF) {
            return Err(Unbounded);
        }
        Ok(x)
    }
    fn verify(&self, x: &[f64]) -> Result<()> {
        let mut boundary = false;
        for (i, (&v, &r)) in x.iter().zip(&self.windows).enumerate() {
            if !v.is_finite()
                || if pinned(r) {
                    v != r.lo
                } else {
                    v <= r.lo || v >= r.hi
                }
            {
                return Err(Unresolved);
            }
            if let Some(stage) = self.stages.get(i) {
                for f in stage {
                    let (t, _, norm) = f.eval(v, x[i + 1]);
                    if !t.is_finite() || !norm.is_finite() || t < norm {
                        return Err(Unresolved);
                    }
                    if t == norm && !boundary {
                        if !Stage::new(stage, false, 0.).forces_boundary() {
                            return Err(Unresolved);
                        }
                        boundary = true;
                    }
                }
            }
        }
        terminal::witness(&self.terminal, x[x.len() - 1])?;
        if boundary {
            return Err(BoundaryOnly);
        }
        Ok(())
    }
    fn phase_one(&self) -> Result<Vec<f64>> {
        let first = self.seed(0.);
        if !matches!(first, Err(Unresolved | BoundaryOnly)) {
            return first;
        }
        let mut margin = 0.5;
        for _ in 0..64 {
            match self.seed(margin) {
                Ok(x) => return Ok(x),
                Err(Unbounded) => return Err(Unbounded),
                _ => margin *= 0.5,
            }
        }
        first
    }
    fn assemble(&self, x: &[f64], mu: f64, ad: bool) -> Result<System> {
        let mut sys = System::new(x.len());
        for (i, &h) in self.layout.h.iter().enumerate() {
            let roots = [x[i].sqrt(), x[i + 1].sqrt()];
            let sum = roots[0] + roots[1];
            let time = h / sum;
            sys.times.push(time);
            for (k, &r) in roots.iter().enumerate() {
                if r == 0. {
                    continue;
                }
                let j = i + k;
                let b = 0.5 * time / r / sum;
                sys.tx[j] -= b;
                sys.add(j, -b);
                sys.diag[j] += b * (0.5 / x[j] + 1. / r / sum);
                if k == 0 && roots[1] > 0. {
                    sys.off[i] += b / sum / roots[1]
                }
            }
            for f in &self.stages[i] {
                sys.face(f, i, x, mu, ad)?
            }
        }
        for (j, &r) in self.windows.iter().enumerate() {
            if pinned(r) {
                continue;
            }
            for (k, sign) in [(0, 1.), (1, -1.)] {
                if k == 1 && r.hi == INF {
                    continue;
                }
                let slack = if k == 0 { x[j] - r.lo } else { r.hi - x[j] };
                if slack <= 0. {
                    return Err(Unresolved);
                }
                sys.logs.push(slack);
                let g = mu / slack;
                sys.add(j, -sign * g);
                sys.diag[j] += g / slack;
                if ad && (j == 0 || j + 1 == x.len()) {
                    let slot = if j == 0 { k } else { 2 + k };
                    let scale = if self.layout.squared {
                        1.
                    } else {
                        2. * self.p[slot]
                    };
                    sys.mixed.push((j, slot, -g / slack * scale));
                }
            }
        }
        if !sys
            .g
            .iter()
            .chain(&sys.diag)
            .chain(&sys.off)
            .chain(&sys.times)
            .chain(&sys.logs)
            .chain(&sys.magnitude)
            .all(|v| v.is_finite())
        {
            return Err(NumericalFailure);
        }
        Ok(sys)
    }
    pub(super) fn solve(&self) -> Result<(Vec<f64>, Vec<f64>)> {
        let mut x = self.phase_one()?;
        let opts = self.layout.options;
        let mut mu = if self.windows.iter().copied().all(pinned) {
            opts.mu
        } else {
            opts.mu.max(1e-3)
        };
        let n = x.len();
        for _ in 0..opts.max_iterations {
            let mut sys = self.assemble(&x, mu, false)?;
            let mut scale = vec![1.; n];
            let mut converged = true;
            for (j, &r) in self.windows.iter().enumerate() {
                if pinned(r) {
                    sys.diag[j] = 1.;
                    sys.g[j] = 0.;
                    if j > 0 {
                        sys.off[j - 1] = 0.
                    }
                    if j + 1 < n {
                        sys.off[j] = 0.
                    }
                } else {
                    let round = 4. * f64::EPSILON * sys.diag[j] * x[j];
                    let tol = if mu == opts.mu { opts.tolerance } else { 1e-3 };
                    let target = tol * sys.magnitude[j];
                    if sys.g[j].abs() > target.max(round.min(1e-7 * sys.magnitude[j])) {
                        converged = false
                    }
                    scale[j] = 1. / sys.diag[j].sqrt();
                    sys.diag[j] = 1.;
                }
            }
            for (i, a) in sys.off.iter_mut().enumerate() {
                *a = *a * scale[i] * scale[i + 1]
            }
            if !scale.iter().all(|v| v.is_normal()) {
                return Err(NumericalFailure);
            }
            let factor = Ldlt::factor(&sys.diag, &sys.off).map_err(|_| NumericalFailure)?;
            if converged {
                if mu > opts.mu {
                    mu = (mu * 0.05).max(opts.mu);
                    continue;
                }
                self.verify(&x)?;
                let mut y = x.clone();
                for (pair, h) in x.windows(2).zip(&self.layout.h) {
                    y.push((pair[1] - pair[0]) / h)
                }
                y.push(sys.times.iter().sum());
                if !y.iter().all(|v| v.is_finite()) {
                    return Err(NumericalFailure);
                }
                let mut state = x;
                state.extend_from_slice(factor.pivots());
                state.extend_from_slice(factor.multipliers());
                state.extend(scale);
                state.extend(sys.tx);
                return Ok((y, state));
            }
            let rhs: Vec<_> = sys.g.iter().zip(&scale).map(|(g, s)| -g * s).collect();
            let mut dx = factor.solve(&rhs).map_err(|_| NumericalFailure)?;
            for (v, s) in dx.iter_mut().zip(&scale) {
                *v *= s
            }
            let slope = dot(&sys.g, &dx);
            if !slope.is_finite() || slope >= 0. {
                return Err(NumericalFailure);
            }
            let mut step = 1.;
            loop {
                let trial: Vec<_> = x
                    .iter()
                    .zip(&dx)
                    .map(|(&a, b)| b.mul_add(step, a))
                    .collect();
                if trial == x {
                    return Err(NonConverged);
                }
                if let Ok(next) = self.assemble(&trial, mu, false) {
                    let dt: f64 = next.times.iter().zip(&sys.times).map(|(a, b)| a - b).sum();
                    let dl: f64 = next
                        .logs
                        .iter()
                        .zip(&sys.logs)
                        .map(|(a, b)| ((a - b) / b).ln_1p())
                        .sum();
                    let noise = 16.
                        * f64::EPSILON
                        * (sys.times.iter().sum::<f64>() + mu * sys.logs.len() as f64);
                    if dt - mu * dl <= 0.01 * step * slope + noise {
                        x = trial;
                        break;
                    }
                }
                step *= 0.5;
                if step < f64::EPSILON {
                    return Err(NonConverged);
                }
            }
        }
        Err(NonConverged)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(u, v)| u * v).sum()
}
struct System {
    g: Vec<f64>,
    magnitude: Vec<f64>,
    diag: Vec<f64>,
    off: Vec<f64>,
    tx: Vec<f64>,
    times: Vec<f64>,
    logs: Vec<f64>,
    mixed: Vec<(usize, usize, f64)>,
}
impl System {
    fn new(n: usize) -> Self {
        Self {
            g: vec![0.; n],
            magnitude: vec![0.; n],
            diag: vec![0.; n],
            off: vec![0.; n - 1],
            tx: vec![0.; n],
            times: vec![],
            logs: vec![],
            mixed: vec![],
        }
    }
    fn add(&mut self, j: usize, v: f64) {
        self.g[j] += v;
        self.magnitude[j] += v.abs()
    }
    fn face(&mut self, f: &Face, i: usize, x: &[f64], mu: f64, ad: bool) -> Result<()> {
        let (t, z, norm) = f.eval(x[i], x[i + 1]);
        if t <= norm || !t.is_finite() {
            return Err(Unresolved);
        }
        let gap = t - norm;
        self.logs.push(gap);
        if f.soc {
            self.logs.push(t + norm)
        }
        let ratio = |v: f64| {
            if f.soc {
                2. * (v / (t + norm)) / gap
            } else {
                v / t
            }
        };
        let grad = |k: usize| {
            ratio(
                f.z.iter()
                    .zip(&z)
                    .fold(t * f.t[k], |s, (a, b)| (-a[k]).mul_add(*b, s)),
            )
        };
        let g = if f.soc {
            [grad(0), grad(1)]
        } else {
            [f.t[0] / t, f.t[1] / t]
        };
        for k in 0..2 {
            self.add(i + k, -mu * g[k]);
            for l in k..2 {
                let second = if f.soc {
                    ratio(
                        f.z.iter()
                            .fold(f.t[k] * f.t[l], |s, v| (-v[k]).mul_add(v[l], s)),
                    )
                } else {
                    0.
                };
                let h = mu * g[k].mul_add(g[l], -second);
                if k == l {
                    self.diag[i + k] += h
                } else {
                    self.off[i] += h
                }
            }
        }
        if ad {
            for &(slot, j, v) in &f.partials {
                let dv = value(v, x[i], x[i + 1]);
                let (a, b) = if j == 0 {
                    (t, f.t)
                } else {
                    (-z[j - 1], f.z[j - 1].map(|c| -c))
                };
                let gp = if f.soc { ratio(a * dv) } else { dv / t };
                for k in 0..2 {
                    let mixed = if f.soc {
                        ratio(a * v[k] + b[k] * dv)
                    } else {
                        v[k] / t
                    };
                    self.mixed
                        .push((i + k, slot, mu * g[k].mul_add(gp, -mixed)))
                }
            }
        }
        Ok(())
    }
}

impl Problem<'_> {
    pub(super) fn product(&self, state: &[f64], mode: i32, seed: &[f64]) -> Result<Vec<f64>> {
        if !self.regular || !seed.iter().chain(state).all(|v| v.is_finite()) {
            return Err(NumericalFailure);
        }
        let n = self.windows.len();
        let (x, state) = state.split_at(n);
        let (d, state) = state.split_at(n);
        let (l, state) = state.split_at(n - 1);
        let (scale, tx) = state.split_at(n);
        if d.iter().chain(scale).any(|v| *v <= 0. || !v.is_normal()) {
            return Err(NumericalFailure);
        }
        self.verify(x)?;
        let mut sys = self.assemble(x, self.layout.options.mu, true)?;
        let mut direct = vec![];
        for (j, slot, neighbor, h) in [
            (0, 0, 1, self.layout.h[0]),
            (n - 1, 2, n - 2, self.layout.h[n - 2]),
        ] {
            if !pinned(self.windows[j]) {
                continue;
            }
            let speed = self.p[slot];
            if speed == 0. && self.layout.squared {
                continue;
            }
            for a in slot..slot + 2 {
                if speed == 0. {
                    let r = x[neighbor].sqrt();
                    direct.push((a, -0.5 * h / x[neighbor]));
                    sys.mixed.push((neighbor, a, 0.5 * h / r / r / r / r))
                } else {
                    let ds = if self.layout.squared { 0.5 } else { speed };
                    direct.push((a, tx[j] * ds));
                    sys.mixed.push((neighbor, a, sys.off[j.min(neighbor)] * ds))
                }
            }
        }
        let solve = |mut rhs: Vec<f64>| {
            for i in 0..n {
                rhs[i] = if pinned(self.windows[i]) {
                    0.
                } else {
                    rhs[i] * scale[i]
                };
                if i > 0 {
                    rhs[i] = (-l[i - 1]).mul_add(rhs[i - 1], rhs[i])
                }
            }
            for i in (0..n).rev() {
                rhs[i] /= d[i];
                if i + 1 < n {
                    rhs[i] = (-l[i]).mul_add(rhs[i + 1], rhs[i])
                }
            }
            for i in 0..n {
                rhs[i] *= scale[i]
            }
            rhs
        };
        let point = |slot: usize| {
            if self.layout.squared {
                if self.p[slot] == 0. { 0. } else { 0.5 }
            } else {
                self.p[slot]
            }
        };
        let out = if mode == 1 {
            let mut rhs = vec![0.; n];
            for (i, j, b) in sys.mixed {
                rhs[i] -= b * seed[j]
            }
            let mut dx = solve(rhs);
            let mut dt = dot(&dx, tx);
            for (slot, b) in direct {
                dt += b * seed[slot]
            }
            for (i, j) in [(0, 0), (n - 1, 2)] {
                if pinned(self.windows[i]) {
                    dx[i] = point(j) * seed[j] + point(j) * seed[j + 1]
                }
            }
            for (i, h) in self.layout.h.iter().enumerate() {
                dx.push((dx[i + 1] - dx[i]) / h)
            }
            dx.push(dt);
            dx
        } else {
            let wt = seed[2 * n - 1];
            let mut rhs = seed[..n].to_vec();
            for (i, h) in self.layout.h.iter().enumerate() {
                rhs[i] -= seed[n + i] / h;
                rhs[i + 1] += seed[n + i] / h
            }
            let mut out = vec![0.; self.p.len()];
            for (i, j) in [(0, 0), (n - 1, 2)] {
                if pinned(self.windows[i]) {
                    out[j] = point(j) * rhs[i];
                    out[j + 1] = out[j]
                }
            }
            for (slot, b) in direct {
                out[slot] += wt * b
            }
            for i in 0..n {
                rhs[i] += wt * tx[i]
            }
            let lambda = solve(rhs);
            for (i, j, b) in sys.mixed {
                out[j] -= b * lambda[i]
            }
            out
        };
        if out.iter().all(|v| v.is_finite()) {
            Ok(out)
        } else {
            Err(NumericalFailure)
        }
    }
}
