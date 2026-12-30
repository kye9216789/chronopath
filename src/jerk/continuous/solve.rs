use super::{
    band::Band,
    bernstein::{Clock, index},
    implicit::{Products, Row},
    *,
};
pub(super) struct System {
    pub value: f64,
    pub g: Vec<f64>,
    pub h: Band,
    pub mixed: Vec<Row>,
    slack: f64,
}
impl System {
    fn new(n: usize) -> Self {
        Self {
            value: 0.,
            g: vec![0.; n],
            h: Band(vec![[0.; 5]; n]),
            mixed: vec![Row::default(); n],
            slack: 1.,
        }
    }
    fn span(
        &mut self,
        s: &Spec,
        x: &[f64],
        z: &[f64],
        i: usize,
        mu: f64,
        mixed: bool,
    ) -> Option<()> {
        let p = &s.spans[i];
        let local = s.local(i, x, z);
        let [v, a, h, w, b] = local;
        if h <= 0. || !finite(&local) {
            return None;
        }
        let clock = Clock::new(local, p.r - p.l, s.degree);
        for (t, u) in clock.u.iter().enumerate() {
            let fixed = match t {
                0 => p.ids[0].is_none(),
                1 => p.ids[0].is_none() && v == 0. && a == 0.,
                3 => p.ids[3].is_none() && w == 0. && b == 0.,
                4 => p.ids[3].is_none(),
                _ => false,
            };
            if !u.v.is_finite() || u.v < 0. || (!fixed && u.v == 0.) {
                return None;
            }
        }
        self.value += h;
        self.g[p.h] += 1.;
        let count = p.pieces.end() - p.pieces.start() + 1;
        let slots = if s.breaks.len() == 2 { 1 } else { count.max(2) };
        let rho =
            10. * mu / (s.spans.len() * (5 * s.degree) * slots) as f64 * (slots / count) as f64;
        if !rho.is_finite() || rho <= 0. {
            return None;
        }
        for k in p.pieces.clone() {
            for j in 0..s.d {
                let ids = s.coeff(k, j);
                let offset = p.l - s.breaks[k];
                let rows = clock.rows(s.degree, offset, ids.map(|r| x[r]));
                let basis: Vec<_> = if mixed {
                    (1..=s.degree)
                        .map(|t| {
                            let mut c = [0.; 4];
                            c[t] = 1.;
                            clock.rows(s.degree, offset, c)
                        })
                        .collect()
                } else {
                    vec![]
                };
                for (order, row) in rows.iter().enumerate() {
                    let limit = order * s.d + j;
                    let l = x[limit];
                    for (r, c) in row.iter().enumerate() {
                        let lo = l - c.v;
                        let hi = l + c.v;
                        if lo <= 0. || hi <= 0. || !lo.is_finite() || !hi.is_finite() {
                            return None;
                        }
                        self.slack = self.slack.min(lo.min(hi) / l);
                        self.value -= rho * (lo.ln() + hi.ln());
                        let alpha = rho * (lo.recip() - hi.recip());
                        let beta = rho * (lo.recip().powi(2) + hi.recip().powi(2));
                        let dl = rho * (hi.recip().powi(2) - lo.recip().powi(2));
                        for (t, id) in p.ids.iter().enumerate() {
                            let Some(u) = *id else { continue };
                            self.g[u] += alpha * c.g[t];
                            for (f, other) in p.ids.iter().enumerate() {
                                let val = alpha * c.h[index(t, f)] + beta * c.g[t] * c.g[f];
                                if let Some(y) = *other {
                                    if u >= y {
                                        self.h.0[u][u - y] += val
                                    }
                                } else if mixed {
                                    if let Some(q) = s.boundary(i, f) {
                                        self.mixed[u].add(q, val)
                                    }
                                }
                            }
                            if mixed {
                                self.mixed[u].add(limit, dl * c.g[t]);
                                for (m, d) in basis.iter().enumerate() {
                                    let dc = d[order][r];
                                    self.mixed[u]
                                        .add(ids[m + 1], alpha * dc.g[t] + beta * dc.v * c.g[t])
                                }
                            }
                        }
                    }
                }
            }
        }
        Some(())
    }
    pub fn evaluate(s: &Spec, x: &[f64], z: &[f64], mu: f64, mixed: bool) -> Option<Self> {
        let mut sys = Self::new(s.width);
        for i in 0..s.spans.len() {
            sys.span(s, x, z, i, mu, mixed)?
        }
        (sys.value.is_finite() && finite(&sys.g) && sys.h.0.iter().all(|a| finite(a)))
            .then_some(sys)
    }
    fn residual(&self) -> f64 {
        self.h
            .scale()
            .iter()
            .zip(&self.g)
            .map(|(e, g)| (e * g).abs())
            .fold(0., f64::max)
    }
}
fn seed(s: &Spec, x: &[f64]) -> Result<Vec<f64>, Status> {
    let mut base = 0f64;
    for k in 0..s.breaks.len() - 1 {
        for j in 0..s.d {
            let [_, a, b, c] = s.coeff(k, j).map(|i| x[i]);
            let end = s.breaks[k + 1] - s.breaks[k];
            let slope = |t: f64| (a + t * (2. * b + 3. * t * c)).abs();
            let mut q = a.abs().max(slope(end));
            if c != 0. {
                let critical = -b / (3. * c);
                if (0.0..end).contains(&critical) {
                    q = q.max(slope(critical))
                }
            }
            let r = (2. * b).abs().max((2. * b + 6. * end * c).abs());
            let k = 6. * c.abs();
            let v = 1.875;
            let u = 10. / 3f64.sqrt();
            base = base
                .max(v * q / x[j])
                .max(((u * q + v * v * r) / x[s.d + j]).sqrt())
                .max(((60. * q + 3. * v * u * r + v * v * v * k) / x[2 * s.d + j]).cbrt());
        }
    }
    if !base.is_finite() || base == 0. {
        return Err(Status::InsufficientAccuracy);
    }
    let mut z = vec![0.; s.width];
    let mut start = 0;
    for end in s.stops.iter().copied().chain([s.spans.len()]) {
        let [v, a, ..] = s.local(start, x, &z);
        let [.., w, b] = s.local(end - 1, x, &z);
        let l = s.grid[start];
        let ds = s.grid[end] - l;
        let t0 = 1.2 * base * ds.cbrt();
        let mut found = false;
        for mult in [1., 1.15, 1.35, 1.65, 2., 2.5]
            .into_iter()
            .chain((1..=100).map(|i| 0.97f64.powi(i)))
        {
            let time = t0 * mult;
            let curve = Clock::new([v, a, time, w, b], ds, 1);
            if curve.u.iter().any(|c| c.v < 0.) {
                continue;
            }
            let mut prev = 0.;
            for i in start..end {
                let p = &s.spans[i];
                let mut lo = prev;
                let mut hi = 1.;
                if i + 1 < end {
                    for _ in 0..60 {
                        let mid = (lo + hi) * 0.5;
                        if curve.displacement(mid) < p.r - l {
                            lo = mid
                        } else {
                            hi = mid
                        }
                    }
                    let state = curve.state(hi, l);
                    z[p.h + 1] = state[1].v;
                    z[p.h + 2] = state[2].v;
                }
                z[p.h] = (hi - prev) * time;
                prev = hi;
            }
            let mut check = System::new(s.width);
            if (start..end).all(|i| check.span(s, x, &z, i, s.mu, false).is_some()) {
                found = true;
                break;
            }
        }
        if !found {
            return Err(Status::Unresolved);
        }
        start = end;
    }
    Ok(z)
}
fn optimize(s: &Spec, x: &[f64], diag: &mut Diagnostics) -> Result<Vec<f64>, Status> {
    let mut z = seed(s, x)?;
    for mu in [0.05, 0.015, 0.005, 0.0015, 0.0005, 0.00015]
        .into_iter()
        .filter(|&m| m > s.mu)
        .chain([s.mu])
    {
        let mut sys = System::evaluate(s, x, &z, mu, false).ok_or(Status::InsufficientAccuracy)?;
        'stage: for iter in 0..=120 {
            let residual = sys.residual();
            let record = |diag: &mut Diagnostics| {
                diag.residual = norm(&sys.g);
                diag.scaled_residual = residual;
                diag.objective = sys.value;
                diag.min_slack = sys.slack;
            };
            let mut accepted = None;
            for shift in [0., 1e-6, 1e-4, 0.01, 0.1, 1., 10., 100., 1e4] {
                let Some(f) = sys.h.factor(shift, None) else {
                    continue;
                };
                let step = if shift == 0. {
                    let (y, error) = f
                        .refined(&sys.h, &sys.g)
                        .ok_or(Status::InsufficientAccuracy)?;
                    diag.linear_residual = error;
                    let scale = 1. + norm(&z);
                    let converged = if mu > s.mu {
                        residual < 1e-7 && norm(&y) < 1e-8 * scale
                    } else {
                        residual < 1e-9 && norm(&y) < 2e-13 * scale
                    };
                    if converged {
                        record(diag);
                        break 'stage;
                    }
                    y
                } else {
                    diag.shifts += 1;
                    f.solve(&sys.g, false)
                };
                let decrease = step.iter().zip(&sys.g).map(|(a, b)| a * b).sum::<f64>();
                if decrease <= 0. || !decrease.is_finite() {
                    continue;
                }
                let mut scale = 1f64;
                for _ in 0..=55 {
                    let trial: Vec<_> = z
                        .iter()
                        .zip(&step)
                        .map(|(&v, &d)| (-scale).mul_add(d, v))
                        .collect();
                    if let Some(next) = System::evaluate(s, x, &trial, mu, false) {
                        let gain = scale * decrease;
                        let floor =
                            64. * f64::EPSILON * (1. + sys.value.abs()) * s.spans.len() as f64;
                        if gain <= floor
                            && shift == 0.
                            && mu == s.mu
                            && residual < 1e-9
                            && norm(&step) <= 1e-11 * (1. + norm(&z))
                            && next.residual() >= residual
                        {
                            record(diag);
                            break 'stage;
                        }
                        if (gain > floor && next.value <= sys.value - 1e-4 * gain)
                            || (gain <= floor
                                && next.value <= sys.value + floor
                                && next.residual() < residual)
                        {
                            accepted = Some((trial, next));
                            break;
                        }
                    }
                    scale *= 0.5;
                    diag.backtracks += 1;
                }
                if accepted.is_some() {
                    break;
                }
            }
            if let Some((next, system)) = accepted {
                if iter == 120 {
                    return Err(Status::Unresolved);
                }
                z = next;
                sys = system;
                diag.iterations += 1;
                if mu > s.mu {
                    diag.warm_iterations += 1
                }
            } else {
                return Err(Status::Unresolved);
            }
        }
    }
    Ok(z)
}
pub(super) fn run(s: &Spec, x: &[f64], backward: bool, enabled: bool) -> Prepared {
    let mut p = Prepared {
        spec: s.clone(),
        params: x.to_vec(),
        z: vec![0.; s.width],
        products: None,
        status: Status::Unresolved,
        diagnostics: Diagnostics::default(),
        output: vec![0.; s.output_len()],
        trajectory: None,
    };
    if !enabled {
        return p;
    }
    let result = (|| {
        verify::necessary(s, x)?;
        let z = optimize(s, x, &mut p.diagnostics)?;
        let (traj, y, rows) = implicit::outputs(s, x, &z);
        if !finite(&y) || !verify(s, x, y[0], &traj) {
            return Err(Status::InsufficientAccuracy);
        }
        if backward {
            p.products = Products::build(s, x, &z, rows, &mut p.diagnostics);
            if p.products.is_none() {
                p.diagnostics.sensitivity_error = Some("unreliable factor or partials")
            }
        }
        p.z = z;
        p.trajectory = Some(traj);
        p.output = y;
        Ok(())
    })();
    p.status = result.err().unwrap_or(Status::Ok);
    p
}
