use super::*;
#[derive(Clone)]
pub(super) struct Band(pub Vec<[f64; 5]>);
pub(super) struct Pivot {
    pub i: usize,
    pub d: f64,
    pub edges: Vec<(usize, f64)>,
}
pub(super) struct Factor {
    pub scale: Vec<f64>,
    pub pivots: Vec<Pivot>,
    pub reduced: usize,
    original: f64,
    scaled: f64,
}
impl Band {
    pub fn scale(&self) -> Vec<f64> {
        self.0
            .iter()
            .map(|r| 1. / r[0].abs().max(f64::MIN_POSITIVE).sqrt())
            .collect()
    }
    pub fn residual(&self, b: &[f64], x: &[f64]) -> Vec<f64> {
        let mut r = b.to_vec();
        for (i, row) in self.0.iter().enumerate() {
            for (k, &a) in row.iter().take(i + 1).enumerate() {
                r[i] = (-a).mul_add(x[i - k], r[i]);
                if k > 0 {
                    r[i - k] = (-a).mul_add(x[i], r[i - k])
                }
            }
        }
        r
    }
    pub fn factor(&self, shift: f64, cyclic: Option<&Spec>) -> Option<Factor> {
        let n = self.0.len();
        let e = self.scale();
        let mut adj = vec![Vec::with_capacity(8); n];
        let mut diag = vec![shift; n];
        let mut orig = vec![0.; n];
        let mut scaled = vec![0.; n];
        for (i, row) in self.0.iter().enumerate() {
            for (k, &a) in row.iter().take(i + 1).enumerate() {
                let j = i - k;
                let v = a * e[i] * e[j];
                orig[i] += a.abs();
                scaled[i] += v.abs();
                if k == 0 {
                    diag[i] += v
                } else if v != 0. {
                    orig[j] += a.abs();
                    scaled[j] += v.abs();
                    adj[i].push((j, v));
                    adj[j].push((i, v));
                }
            }
        }
        if !finite(&orig) || !finite(&scaled) {
            return None;
        }
        let mut order = Vec::with_capacity(n);
        let mut reduced = 0;
        if let Some(s) = cyclic {
            order.extend(s.spans.iter().map(|p| p.h));
            let mut nodes: Vec<_> = s.spans.iter().filter_map(|p| p.ids[0]).collect();
            for _ in 0..2 {
                for &i in nodes.iter().step_by(2) {
                    order.extend([i, i + 1])
                }
                nodes = nodes.into_iter().skip(1).step_by(2).collect();
            }
            reduced = order.len();
            for i in nodes {
                order.extend([i, i + 1])
            }
        } else {
            order.extend(0..n)
        }
        let mut pivots = Vec::with_capacity(n);
        for i in order {
            let d = diag[i];
            if !d.is_finite() || d <= 32. * f64::EPSILON * (1. + shift) {
                return None;
            }
            let mut edges = std::mem::take(&mut adj[i]);
            for (k, &(j, a)) in edges.iter().enumerate() {
                adj[j].retain(|&(t, _)| t != i);
                let l = a / d;
                diag[j] = (-l).mul_add(a, diag[j]);
                for &(t, b) in &edges[..k] {
                    for (u, v) in [(j, t), (t, j)] {
                        if let Some((_, z)) = adj[u].iter_mut().find(|(r, _)| *r == v) {
                            *z = (-l).mul_add(b, *z)
                        } else {
                            adj[u].push((v, -l * b))
                        }
                    }
                }
            }
            for (_, v) in &mut edges {
                *v /= d
            }
            pivots.push(Pivot { i, d, edges });
        }
        Some(Factor {
            scale: e,
            pivots,
            reduced,
            original: norm(&orig),
            scaled: norm(&scaled),
        })
    }
}
pub(super) trait SolveValue: Copy {
    fn add_scaled(self, x: Self, scale: f64) -> Self;
    fn divide(self, d: f64) -> Self;
}
impl SolveValue for f64 {
    fn add_scaled(self, x: Self, scale: f64) -> Self {
        scale.mul_add(x, self)
    }
    fn divide(self, d: f64) -> Self {
        self / d
    }
}
impl Factor {
    pub fn solve_tail<T: SolveValue>(&self, x: &mut [T], start: usize) {
        for p in &self.pivots[start..] {
            for &(j, l) in &p.edges {
                x[j] = x[j].add_scaled(x[p.i], -l)
            }
            x[p.i] = x[p.i].divide(p.d);
        }
        for p in self.pivots[start..].iter().rev() {
            for &(j, l) in &p.edges {
                x[p.i] = x[p.i].add_scaled(x[j], -l)
            }
        }
    }
    pub fn solve(&self, b: &[f64], scaled: bool) -> Vec<f64> {
        let mut x = b.to_vec();
        let scale = |x: &mut [f64]| {
            if !scaled {
                for (v, e) in x.iter_mut().zip(&self.scale) {
                    *v *= e
                }
            }
        };
        scale(&mut x);
        self.solve_tail(&mut x, 0);
        scale(&mut x);
        x
    }
    pub fn error(&self, b: &[f64], x: &[f64], r: &[f64]) -> Option<f64> {
        if !finite(x) || !finite(r) || !finite(b) {
            return None;
        }
        let den = self.original * norm(x) + norm(b);
        if den == 0. {
            return (norm(r) == 0.).then_some(0.);
        }
        den.is_finite().then(|| norm(r) / den)
    }
    pub fn refined(&self, h: &Band, b: &[f64]) -> Option<(Vec<f64>, f64)> {
        let mut x = self.solve(b, false);
        for _ in 0..3 {
            let r = h.residual(b, &x);
            let error = self.error(b, &x, &r)?;
            if error <= 64. * f64::EPSILON {
                return Some((x, error));
            }
            for (t, dx) in x.iter_mut().zip(self.solve(&r, false)) {
                *t += dx
            }
        }
        None
    }
    pub fn condition(&self, scaled: bool) -> f64 {
        let n = self.scale.len();
        let mut x = vec![1. / n as f64; n];
        let mut est = 0.;
        for _ in 0..8 {
            let y = self.solve(&x, scaled);
            let next = y.iter().map(|t| t.abs()).sum::<f64>();
            if !next.is_finite() {
                return f64::INFINITY;
            }
            if next <= est {
                break;
            }
            est = next;
            let sign: Vec<_> = y.iter().map(|t| t.signum()).collect();
            let z = self.solve(&sign, scaled);
            let i = (0..n)
                .max_by(|&i, &j| z[i].abs().total_cmp(&z[j].abs()))
                .unwrap();
            if z[i].abs() <= z.iter().zip(&x).map(|(a, b)| a * b).sum() {
                break;
            }
            x.fill(0.);
            x[i] = 1.;
        }
        for (i, t) in x.iter_mut().enumerate() {
            *t = if i % 2 == 0 { 1. } else { -1. } * (1. + i as f64 / (n - 1) as f64)
        }
        let alt =
            self.solve(&x, scaled).iter().map(|a| a.abs()).sum::<f64>() * 2. / (3. * n as f64);
        if !alt.is_finite() {
            return f64::INFINITY;
        }
        est.max(alt) * if scaled { self.scaled } else { self.original }
    }
}
