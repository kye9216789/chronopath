use std::ops::{Add, Mul, Sub};
#[derive(Clone, Copy, Default)]
pub(super) struct Jet {
    pub v: f64,
    pub g: [f64; 5],
    pub h: [f64; 15],
}
pub(super) fn index(i: usize, j: usize) -> usize {
    i.max(j) * (i.max(j) + 1) / 2 + i.min(j)
}
impl Jet {
    pub fn constant(v: f64) -> Self {
        Self {
            v,
            ..Self::default()
        }
    }
    pub fn variables(x: [f64; 5]) -> [Self; 5] {
        std::array::from_fn(|i| {
            let mut a = Self::constant(x[i]);
            a.g[i] = 1.;
            a
        })
    }
    pub fn inv(self) -> Self {
        let v = self.v.recip();
        let mut r = Self::constant(v);
        for i in 0..5 {
            r.g[i] = -v * v * self.g[i];
            for j in 0..=i {
                let k = index(i, j);
                r.h[k] = -v * v * (self.h[k] - 2. * v * self.g[i] * self.g[j]);
            }
        }
        r
    }
}
impl Add for Jet {
    type Output = Self;
    fn add(mut self, b: Self) -> Self {
        self.v += b.v;
        for i in 0..5 {
            self.g[i] += b.g[i]
        }
        for i in 0..15 {
            self.h[i] += b.h[i]
        }
        self
    }
}
impl Sub for Jet {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + b * (-1.)
    }
}
impl Mul<f64> for Jet {
    type Output = Self;
    fn mul(mut self, b: f64) -> Self {
        self.v *= b;
        for x in &mut self.g {
            *x *= b
        }
        for x in &mut self.h {
            *x *= b
        }
        self
    }
}
impl Mul for Jet {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        let mut r = Self::constant(self.v * b.v);
        for i in 0..5 {
            r.g[i] = self.v * b.g[i] + self.g[i] * b.v;
            for j in 0..=i {
                let k = index(i, j);
                r.h[k] =
                    self.v * b.h[k] + self.h[k] * b.v + self.g[i] * b.g[j] + self.g[j] * b.g[i];
            }
        }
        r
    }
}
pub(super) fn speed([v, a, h, w, b]: [Jet; 5], ds: f64) -> [Jet; 5] {
    [
        v,
        v + h * a * 0.25,
        h.inv() * (5. * ds) - (v + w) * 2. + h * (b - a) * 0.25,
        w - h * b * 0.25,
        w,
    ]
}
fn delta(p: &[Jet], inv: Jet) -> Vec<Jet> {
    p.windows(2)
        .map(|x| (x[1] - x[0]) * inv * ((p.len() - 1) as f64))
        .collect()
}
pub(super) fn choose(n: usize, k: usize) -> f64 {
    let mut c = 1;
    for i in 0..k.min(n - k) {
        c = c * (n - i) / (i + 1)
    }
    c as f64
}
fn product(a: &[Jet], b: &[Jet]) -> Vec<Jet> {
    let (m, n) = (a.len() - 1, b.len() - 1);
    let mut out = vec![Jet::default(); m + n + 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] = out[i + j] + x * y * (choose(m, i) * choose(n, j) / choose(m + n, i + j));
        }
    }
    out
}
fn add(mut a: Vec<Jet>, b: &[Jet], scale: f64) -> Vec<Jet> {
    for (x, &y) in a.iter_mut().zip(b) {
        *x = *x + y * scale
    }
    a
}
pub(super) struct Clock {
    time: f64,
    pub u: [Jet; 5],
    pub w: Vec<Jet>,
    pub k: Vec<Jet>,
    s: [Jet; 6],
    uu: Vec<Jet>,
    uw: Vec<Jet>,
    uuu: Vec<Jet>,
}
impl Clock {
    pub fn new(x: [f64; 5], ds: f64, degree: usize) -> Self {
        let vars = Jet::variables(x);
        let [v, a, h, w, b] = vars;
        let u = speed(vars, ds);
        let end = Jet::constant(ds);
        let s = [
            Jet::default(),
            h * v * 0.2,
            h * v * 0.4 + h * h * a * 0.05,
            end - h * w * 0.4 + h * h * b * 0.05,
            end - h * w * 0.2,
            end,
        ];
        let w = delta(&u, h.inv());
        let k = delta(&w, h.inv());
        let (uu, uw, uuu) = if degree > 1 {
            let uu = product(&u, &u);
            let uuu = if degree == 3 {
                product(&uu, &u)
            } else {
                vec![]
            };
            (uu, product(&u, &w), uuu)
        } else {
            (vec![], vec![], vec![])
        };
        Self {
            time: h.v,
            u,
            w,
            k,
            s,
            uu,
            uw,
            uuu,
        }
    }
    pub fn rows(&self, degree: usize, offset: f64, c: [f64; 4]) -> [Vec<Jet>; 3] {
        let a = Jet::constant(c[1]);
        let b = Jet::constant(2. * c[2]);
        let s = self.s.map(|x| x + Jet::constant(offset));
        let (q, r) = match degree {
            1 => (vec![a], vec![]),
            2 => (s.map(|x| a + x * b).to_vec(), vec![b]),
            _ => {
                let r = s.map(|x| b + x * (6. * c[3]));
                let q = add(product(&s, &s.map(|x| b + x * (3. * c[3]))), &[a; 11], 1.);
                (q, r.to_vec())
            }
        };
        let v = product(&q, &self.u);
        let mut acc = product(&q, &self.w);
        let mut jerk = product(&q, &self.k);
        if degree > 1 {
            acc = add(acc, &product(&r, &self.uu), 1.);
            jerk = add(jerk, &product(&r, &self.uw), 3.);
            if degree == 3 {
                jerk = add(jerk, &self.uuu, 6. * c[3])
            }
        }
        [v, acc, jerk]
    }
    pub fn displacement(&self, r: f64) -> f64 {
        self.s
            .iter()
            .enumerate()
            .map(|(i, y)| y.v * (choose(5, i) * r.powi(i as i32) * (1. - r).powi((5 - i) as i32)))
            .sum()
    }
    pub fn state(&self, r: f64, l: f64) -> [Jet; 5] {
        let eval = |p: &[Jet]| {
            let mut z = Jet::default();
            for (i, &y) in p.iter().enumerate() {
                let n = p.len() - 1;
                z = z + y * (choose(n, i) * r.powi(i as i32) * (1. - r).powi((n - i) as i32))
            }
            z
        };
        [
            eval(&self.s) + Jet::constant(l),
            eval(&self.u),
            eval(&self.w),
            eval(&self.k),
            eval(&delta(&self.k, Jet::constant(1. / self.time))),
        ]
    }
}
