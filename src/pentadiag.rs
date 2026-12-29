#[derive(Default, Debug)]
pub(crate) struct Bands(pub Vec<[f64; 3]>);

pub(crate) fn norm(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |a, v| {
        if v.is_finite() {
            a.max(v.abs())
        } else {
            f64::INFINITY
        }
    })
}

impl Bands {
    pub fn reset(&mut self, n: usize) {
        self.0.resize(n, [0.; 3]);
        self.0.fill([0.; 3]);
    }
    pub fn row_norm(&self, i: usize) -> f64 {
        self.0[i].iter().map(|x| x.abs()).sum::<f64>()
            + (1..=2)
                .filter_map(|k| self.0.get(i + k).map(|r| r[k].abs()))
                .sum::<f64>()
    }
    pub fn norm(&self) -> f64 {
        (0..self.0.len())
            .map(|i| self.row_norm(i))
            .fold(0., f64::max)
    }
    pub fn factor(mut self, shift: f64) -> Option<Factor> {
        let n = self.0.len();
        let mut scale = Vec::with_capacity(n);
        for r in &mut self.0 {
            r[0] += shift;
            if r[0] <= 0. || !r.iter().all(|v| v.is_finite()) {
                return None;
            }
            scale.push(1. / r[0].sqrt());
        }
        let original = self.norm();
        for (i, r) in self.0.iter_mut().enumerate() {
            for k in 0..=i.min(2) {
                r[k] = r[k] * scale[i] * scale[i - k];
            }
        }
        let scaled = self.norm();
        if !original.is_finite() || !scaled.is_finite() {
            return None;
        }
        let a = &mut self.0;
        let mut pivot = f64::INFINITY;
        for i in 0..n {
            let [diag, mut l1, mut l2] = a[i];
            let mut d = diag;
            let mut bound = diag.abs();
            if i >= 2 {
                l1 = (-l2).mul_add(a[i - 1][1], l1);
                l2 /= a[i - 2][0];
                d = (-l2).mul_add(a[i][2], d);
                bound += (l2 * a[i][2]).abs();
            }
            if i >= 1 {
                let num = l1;
                l1 /= a[i - 1][0];
                d = (-l1).mul_add(num, d);
                bound += (l1 * num).abs();
            }
            if !d.is_finite() || d <= 32. * f64::EPSILON * bound {
                return None;
            }
            a[i] = [d, l1, l2];
            pivot = pivot.min(d);
        }
        Some(Factor {
            bands: self,
            scale,
            original,
            scaled,
            pivot,
        })
    }
}
#[derive(Debug)]
pub(crate) struct Factor {
    bands: Bands,
    scale: Vec<f64>,
    original: f64,
    scaled: f64,
    pub pivot: f64,
}
impl Factor {
    pub fn into_bands(self) -> Bands {
        self.bands
    }
    fn substitute(&self, x: &mut [f64], scaled: bool) {
        let a = &self.bands.0;
        for i in 0..x.len() {
            if !scaled {
                x[i] *= self.scale[i];
            }
            for k in 1..=i.min(2) {
                x[i] = (-a[i][k]).mul_add(x[i - k], x[i]);
            }
        }
        for i in (0..x.len()).rev() {
            x[i] /= a[i][0];
            for k in 1..=(x.len() - 1 - i).min(2) {
                x[i] = (-a[i + k][k]).mul_add(x[i + k], x[i]);
            }
        }
        if !scaled {
            for (v, s) in x.iter_mut().zip(&self.scale) {
                *v *= s;
            }
        }
    }
    pub fn condition(&self, scaled: bool) -> f64 {
        let n = self.scale.len();
        let mut x = vec![1. / n as f64; n];
        let mut estimate = 0.;
        for _ in 0..5 {
            self.substitute(&mut x, scaled);
            let next = x.iter().map(|v| v.abs()).sum::<f64>();
            if !next.is_finite() {
                return f64::INFINITY;
            }
            if next <= estimate {
                break;
            }
            estimate = next;
            for v in &mut x {
                *v = v.signum()
            }
            self.substitute(&mut x, scaled);
            let peak = norm(&x);
            if !peak.is_finite() {
                return f64::INFINITY;
            }
            let i = x.iter().position(|v| v.abs() == peak).unwrap();
            x.fill(0.);
            x[i] = 1.;
        }
        if n > 1 {
            for (i, v) in x.iter_mut().enumerate() {
                *v = if i % 2 == 0 { 1. } else { -1. } * (1. + i as f64 / (n - 1) as f64);
            }
            self.substitute(&mut x, scaled);
            if !norm(&x).is_finite() {
                return f64::INFINITY;
            }
            estimate =
                estimate.max(x.iter().map(|v| v.abs()).sum::<f64>() * (2. / (3. * n as f64)));
        }
        estimate * if scaled { self.scaled } else { self.original }
    }
    pub fn solve(
        &self,
        b: &[f64],
        mut apply: impl FnMut(&[f64], &mut [f64]),
    ) -> Option<(Vec<f64>, f64)> {
        let mut x = b.to_vec();
        let bn = norm(b);
        if bn == 0. {
            return Some((x, 0.));
        }
        self.substitute(&mut x, false);
        let mut r = vec![0.; x.len()];
        for pass in 0..=2 {
            r.fill(0.);
            apply(&x, &mut r);
            for (ri, bi) in r.iter_mut().zip(b) {
                *ri = bi - *ri;
            }
            let den = self.original * norm(&x) + bn;
            if !den.is_finite() {
                return None;
            }
            let rel = norm(&r) / den;
            if rel <= 128. * f64::EPSILON {
                return Some((x, rel));
            }
            if pass < 2 {
                self.substitute(&mut r, false);
                for (v, d) in x.iter_mut().zip(&r) {
                    *v += d;
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn inverse(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let n = a.len();
        let mut m = a.to_vec();
        let mut inv = vec![vec![0.; n]; n];
        for (i, row) in inv.iter_mut().enumerate() {
            row[i] = 1.;
        }
        for i in 0..n {
            let pivot = m[i][i];
            assert!(pivot > 0.);
            for k in 0..n {
                m[i][k] /= pivot;
                inv[i][k] /= pivot;
            }
            for j in 0..n {
                if i != j {
                    let f = m[j][i];
                    for k in 0..n {
                        m[j][k] -= f * m[i][k];
                        inv[j][k] -= f * inv[i][k];
                    }
                }
            }
        }
        inv
    }
    fn one(a: &[Vec<f64>]) -> f64 {
        a.iter()
            .map(|r| r.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0., f64::max)
    }
    #[test]
    fn dense_parity_and_estimate() {
        for n in [1, 2, 3, 5, 17, 64] {
            let mut bands = Bands::default();
            bands.reset(n);
            let mut a = vec![vec![0.; n]; n];
            for i in 0..n {
                for k in 0..=i.min(2) {
                    let value = [4. + (i as f64).sin(), -0.75, 0.4][k];
                    bands.0[i][k] = value;
                    a[i][i - k] = value;
                    a[i - k][i] = value;
                }
            }
            let inv = inverse(&a);
            let f = bands.factor(0.).unwrap();
            assert!(f.pivot > 0.);
            let exact = one(&a) * one(&inv);
            let est = f.condition(false);
            println!("dense n={n} condition={exact} estimate={est}");
            assert!(est >= 0.5 * exact && est <= exact * (1. + 1e-13));
            let b = (0..n).map(|i| (i as f64).cos()).collect::<Vec<_>>();
            let apply = |x: &[f64], y: &mut [f64]| {
                for (v, row) in y.iter_mut().zip(&a) {
                    *v = row.iter().zip(x).map(|(a, b)| a * b).sum();
                }
            };
            let (x, res) = f.solve(&b, apply).unwrap();
            assert!(res <= 128. * f64::EPSILON);
            for (v, row) in x.iter().zip(inv) {
                assert!((v - row.iter().zip(&b).map(|(a, b)| a * b).sum::<f64>()).abs() < 1e-14);
            }
            assert_eq!(f.solve(&vec![0.; n], apply).unwrap(), (vec![0.; n], 0.));
        }
    }
    #[test]
    fn reject_bad_pivots_and_refine() {
        for off in [1., 2., 1. - f64::EPSILON] {
            assert!(
                Bands(vec![[1., 0., 0.], [1., off, 0.]])
                    .factor(0.)
                    .is_none()
            )
        }
        let mut f = Bands(vec![[1e-8, 0., 0.], [1e8, 0., 0.]])
            .factor(0.)
            .unwrap();
        assert!(f.condition(false) > 1e15 && f.condition(true) < 1.01);
        f.bands.0[0][0] += 1e-5;
        let mut calls = 0;
        let (_, res) = f
            .solve(&[1., 0.], |x, y| {
                calls += 1;
                y[0] = x[0] * 1e-8;
                y[1] = x[1] * 1e8;
            })
            .unwrap();
        assert!(res <= 128. * f64::EPSILON);
        let mut f = Bands(vec![[1., 0., 0.]]).factor(0.).unwrap();
        f.bands.0[0][0] += 1e-5;
        calls = 0;
        let (x, _) = f
            .solve(&[1.], |x, y| {
                calls += 1;
                y.copy_from_slice(x)
            })
            .unwrap();
        assert_eq!(calls, 3);
        assert!((x[0] - 1.).abs() < 1e-14);
        assert!(f.solve(&[1.], |_, _| {}).is_none());
    }
}
