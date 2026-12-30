use chronopath::jerk::continuous::*;
fn spec(d: usize, degree: usize, mu: f64) -> Spec {
    Spec::new(
        &(0..=12).map(|i| i as f64 / 12.).collect::<Vec<_>>(),
        &[0., 1.],
        d,
        degree,
        mu,
    )
    .unwrap()
}
fn line(l: [f64; 3]) -> Vec<f64> {
    [&l[..], &[0.; 4], &[0., 1., 0., 0.]].concat()
}
fn curved(d: usize, moving: bool) -> (Spec, Vec<f64>) {
    let mut x = vec![2.; d];
    x.extend(vec![3.; d]);
    x.extend(vec![20.; d]);
    x.extend(if moving {
        [0.08, 0.02, 0.09, -0.02]
    } else {
        [0.; 4]
    });
    for row in [
        [0.; 3],
        [1., 0.66, 0.15],
        [0., 0.21, 0.72],
        [0., 0.13, -0.07],
    ] {
        for i in 0..d {
            x.push(row[i % 3])
        }
    }
    (spec(d, 3, 0.01), x)
}
fn solve(s: &Spec, x: &[f64]) -> Prepared {
    let p = s.prepare(x, true).unwrap();
    assert_eq!(p.status(), Status::Ok, "{:?}", p.diagnostics());
    assert!(verify(s, x, p.duration(), p.trajectory().unwrap()));
    assert!(
        p.diagnostics().sensitivity_error.is_none(),
        "{:?}",
        p.diagnostics()
    );
    p
}
#[test]
fn regimes() {
    for (l, opt, times) in [
        ([3., 5., 4.], 2., [2.053854, 2.000599]),
        ([2., 1., 4.], (1. + 65f64.sqrt()) / 4., [2.416269, 2.357688]),
        ([0.5, 1., 4.], 2.75, [2.924164, 2.837482]),
        ([0.25, 3., 4.], 4.5, [4.724175, 4.634537]),
    ] {
        for (mu, time) in [0.01, 0.0001].into_iter().zip(times) {
            let p = solve(&spec(1, 1, mu), &line(l));
            let t = p.duration();
            println!(
                "{l:?} {mu} {t:.9} gap {:.5}% cond {:.3e} iterations {}",
                100. * (t / opt - 1.),
                p.diagnostics().condition,
                p.diagnostics().iterations
            );
            assert!(t >= opt - 1e-6 && t <= 1.4 * opt && (t - time).abs() < 1e-6)
        }
    }
}
#[test]
fn curves() {
    for d in [2, 3, 7] {
        for moving in [false, true] {
            let (s, x) = curved(d, moving);
            let p = solve(&s, &x);
            println!("axes {d} moving {moving} T {}", p.duration());
            if !moving && d <= 3 {
                assert!(p.duration() < [1.66158643, 1.73499974][d - 2] + 2e-6)
            }
        }
    }
}

fn spline() -> (Spec, Vec<f64>) {
    let mut x = vec![2., 2., 3., 3., 20., 20., 0., 0., 0., 0.];
    let breaks = [0., 0.31, 0.67, 1.];
    let mut c = [0., 0.66, 0.21, 0.13];
    for (i, b) in breaks.windows(2).enumerate() {
        c[3] = [0.13, -0.1, 0.15][i];
        x.extend([b[0], c[0], 1., c[1], 0., c[2], 0., c[3]]);
        let t = b[1] - b[0];
        c[0] += t * (c[1] + t * (c[2] + t * c[3]));
        c[1] += t * (2. * c[2] + 3. * t * c[3]);
        c[2] += 3. * t * c[3];
    }
    (
        Spec::new(spec(2, 3, 0.01).grid(), &breaks, 2, 3, 0.01).unwrap(),
        x,
    )
}
fn cases() -> Vec<(Spec, Vec<f64>)> {
    let mut cases = vec![
        curved(2, false),
        curved(2, true),
        curved(3, false),
        curved(3, true),
        spline(),
    ];
    let (s, mut x) = curved(2, false);
    x[..6].copy_from_slice(&[2., 0.5, 3., 1., 20., 5.]);
    cases.push((s, x));
    let (s, mut x) = curved(2, false);
    for t in x[10..].chunks_mut(2) {
        t[1] *= 0.03
    }
    cases.push((s, x));
    cases
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn draw(seed: &mut u64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (*seed >> 11) as f64 / (1u64 << 52) as f64 - 1.
        })
        .collect()
}
#[test]
fn products() {
    let mut seed = 103;
    for (case, (s, x)) in cases().into_iter().enumerate() {
        let p = solve(&s, &x);
        let mut error = 0f64;
        for _ in 0..6 {
            let v = draw(&mut seed, x.len());
            let w = draw(&mut seed, s.output_len());
            let e = (dot(&p.jvp(&v).unwrap(), &w) - dot(&p.vjp(&w).unwrap(), &v)).abs();
            error = error.max(e);
        }
        let mut v = draw(&mut seed, x.len());
        if x[3 * s.axes()] == 0. {
            v[3 * s.axes()..3 * s.axes() + 4].fill(0.)
        }
        if s.breaks().len() > 2 {
            v[3 * s.axes() + 4..].fill(0.)
        }
        let mag = dot(&v, &v).sqrt();
        for t in &mut v {
            *t /= mag
        }
        let shifted = |h: f64| {
            let xp: Vec<_> = x.iter().zip(&v).map(|(a, b)| a + h * b).collect();
            let r = s.prepare(&xp, false).unwrap();
            assert_eq!(r.status(), Status::Ok);
            r
        };
        let h = 2e-6;
        let a = shifted(h);
        let b = shifted(-h);
        let fd: Vec<_> = a
            .output()
            .iter()
            .zip(b.output())
            .map(|(a, b)| (a - b) / (2. * h))
            .collect();
        let jvp = p.jvp(&v).unwrap();
        let w = draw(&mut seed, s.output_len());
        let max = jvp
            .iter()
            .zip(&fd)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        let weighted = (dot(&p.vjp(&w).unwrap(), &v) - dot(&fd, &w)).abs();
        println!("case {case} adjoint {error:.3e} FD {max:.3e} weighted {weighted:.3e}");
        assert!(error < 1e-12 && max < 2e-6 && weighted < 2e-6);
    }
}
#[test]
fn permutations() {
    for axis in [[0.; 4], [0.25, -1., 1., 0.], [0., 0.03, 0., 0.]] {
        let (s, mut x) = curved(2, false);
        for (pair, c) in x[10..].chunks_mut(2).zip(axis) {
            pair[1] = c
        }
        let a = solve(&s, &x);
        for pair in x[10..].chunks_mut(2) {
            pair.swap(0, 1)
        }
        let b = solve(&s, &x);
        assert!((a.duration() - b.duration()).abs() <= 1e-10)
    }
}
#[test]
fn descent() {
    let (s, mut x) = curved(2, false);
    let mut p = solve(&s, &x);
    let initial = p.duration();
    let mut w = vec![0.; s.output_len()];
    w[0] = 1.;
    for _ in 0..7 {
        let g = p.vjp(&w).unwrap();
        for i in 0..2 {
            let step = 0.01 * (g[12 + i] - g[14 + i]);
            x[12 + i] -= step;
            x[14 + i] += step
        }
        let q = solve(&s, &x);
        assert!(q.duration() < p.duration());
        p = q
    }
    println!("descent {initial} to {}", p.duration())
}

#[test]
fn validation_and_status() {
    let s = spec(1, 1, 0.01);
    for (l, b) in [
        ([3., 5., 4.], [-0.1, 0., 0., 0.]),
        ([3., 5., 4.], [4., 0., 0., 0.]),
        ([3., 5., 4.], [0., 6., 0., 0.]),
        ([3., 5., 4.], [0., -0.1, 0., 0.]),
        ([3., 5., 4.], [0., 0., 0., 0.1]),
        ([3., 1., 40.], [2., 0., 0., 0.]),
        ([2., 3., 0.25], [1., 0., 0., 0.]),
        ([2., 3., 0.25], [0., 0., 1., 0.]),
    ] {
        let mut x = line(l);
        x[3..7].copy_from_slice(&b);
        let p = s.prepare(&x, true).unwrap();
        assert_eq!(p.status(), Status::Infeasible);
        assert_eq!(p.duration(), 0.);
        assert!(p.trajectory().is_none())
    }
    let x = line([3., 5., 4.]);
    for bad in [vec![0], vec![12], vec![5, 5], vec![8, 3]] {
        assert!(s.clone().with_stops(&bad).is_err())
    }
    for grid in [&[0., 0.5, 0.5, 1.][..], &[0., f64::NAN, 1.], &[0., 1.]] {
        assert!(Spec::new(grid, &[0., 1.], 1, 1, 0.01).is_err())
    }
    assert!(Spec::new(s.grid(), s.breaks(), usize::MAX, 3, 0.01).is_err());
    assert!(s.prepare(&x[1..], true).is_err());
    for (i, bad) in [
        (0, 0.),
        (1, -1.),
        (2, f64::NAN),
        (3, f64::INFINITY),
        (10, 1.),
    ] {
        let mut a = x.clone();
        a[i] = bad;
        assert!(s.prepare(&a, true).is_err())
    }
    let mut constant = x.clone();
    constant[8] = 0.;
    assert_eq!(
        s.prepare(&constant, true).unwrap().status(),
        Status::InsufficientAccuracy
    );
    for other in [
        s.clone().with_stops(&[6]).unwrap(),
        Spec::new(&[0., 0.4, 1.], s.breaks(), 1, 1, 0.01).unwrap(),
        Spec::new(&[0., 1. / 3., 2. / 3., 1.], s.breaks(), 1, 1, 0.01).unwrap(),
    ] {
        assert_eq!(
            other.prepare(&x, true).unwrap().status(),
            Status::Unresolved
        )
    }
    let (s, x) = spline();
    for j in [18, 20, 22] {
        let mut a = x.clone();
        a[j] += 1e-8;
        assert!(s.prepare(&a, true).is_err())
    }
}
#[test]
fn reduction() {
    let (s, x) = curved(2, true);
    let mut bad = x.clone();
    bad[6] = 3.;
    let w = vec![1.; s.output_len()];
    let nan = vec![f64::NAN; w.len()];
    let b = s.prepare_batch(&[&bad, &x, &bad], true).unwrap();
    let g = b.lanes()[1].vjp(&w).unwrap();
    let bad_seed = vec![f64::NAN; s.param_len()];
    let products = b.jvp(&[&bad_seed, &x, &bad_seed]).unwrap();
    assert_eq!(products[0], vec![0.; w.len()]);
    assert_eq!(products[1], b.lanes()[1].jvp(&x).unwrap());
    assert_eq!(products[2], products[0]);
    assert!(b.jvp(&[&x]).is_err());
    assert_eq!(b.batch_reduce(&[&nan, &w, &w]).unwrap(), g);
    assert_eq!(b.batch_reduce(&[&w, &w, &nan]).unwrap(), g);
    assert!(b.batch_reduce(&[&w, &nan, &w]).is_err());
    let failed = s.prepare_batch(&[&bad, &bad], true).unwrap();
    assert_eq!(failed.batch_reduce(&[&w, &nan]).unwrap(), vec![0.; x.len()]);
    assert!(failed.lanes()[0].output().iter().all(|&t| t == 0.));
    assert!(
        s.prepare_batch(&[&x], false)
            .unwrap()
            .batch_reduce(&[&w])
            .is_err()
    );
    assert!(s.prepare(&x, false).unwrap().jvp(&x).is_err());
}
#[test]
fn hidden_peak() {
    let s = Spec::new(&[0., 0.4, 1.], &[0., 1.], 1, 3, 0.01).unwrap();
    let mut x = vec![100., 100., 3., 0.6, 0.8, 1.4, 0.8, 0., 0., 1., -0.18];
    let tr = Trajectory {
        knots_t: vec![0., 0.5, 1.],
        velocity: vec![0.6, 1., 1.4],
        acceleration: vec![0.8; 3],
        local_seconds: vec![[0., 0.6, 0.4, 0., 0., 0.], [0.4, 1., 0.4, 0., 0., 0.]],
        sides: vec![],
    };
    assert!(verify(&s, &x, 1., &tr));
    x[2] = 2.9256567248849326;
    for i in 0..=64 {
        let t = i as f64 / 64.;
        let v = 0.6 + 0.8 * t;
        let q = t * (0.6 + 0.4 * t);
        assert!((3. * (2. - 1.08 * q) * v * 0.8 - 1.08 * v.powi(3)).abs() < x[2])
    }
    assert!(!verify(&s, &x, 1., &tr))
}
#[test]
fn mutants() {
    let s = spec(1, 1, 0.01);
    let x = line([3., 5., 4.]);
    let p = solve(&s, &x);
    for i in 0..5 {
        let mut tr = p.trajectory().unwrap().clone();
        match i {
            0 => tr.local_seconds[5][2] += 0.01,
            1 => tr.local_seconds[0][1] += 0.01,
            2 => tr.knots_t[5] = tr.knots_t[4],
            3 => tr.local_seconds[3][4] = f64::NAN,
            _ => tr.local_seconds[11][4] -= 1e-10,
        }
        assert!(!verify(&s, &x, p.duration(), &tr))
    }
    let k = 1. / (1. / 3. - 0.25 + 0.0525);
    let mid = k * (0.125 / 3. - 0.0625 + 0.02625);
    let s = Spec::new(&[0., mid, 1.], &[0., 1.], 1, 1, 0.01).unwrap();
    let mut x = line([100.; 3]);
    x[3..7].copy_from_slice(&[0.0525 * k, -0.5 * k, 0.5525 * k, 1.5 * k]);
    let tr = Trajectory {
        knots_t: vec![0., 0.5, 1.],
        velocity: vec![x[3], x[3], x[5]],
        acceleration: vec![x[4], 0.5 * k, x[6]],
        local_seconds: vec![
            [0., x[3], -0.25 * k, k / 3., 0., 0.],
            [mid, x[3], 0.25 * k, k / 3., 0., 0.],
        ],
        sides: vec![],
    };
    assert!(!verify(&s, &x, 1., &tr))
}

mod dense {
    use super::*;
    use std::ops::{Add, Mul, Sub};
    #[derive(Clone, Copy, Default)]
    struct D(f64, f64, f64, f64);
    fn c(x: f64) -> D {
        D(x, 0., 0., 0.)
    }
    impl Add for D {
        type Output = Self;
        fn add(self, b: D) -> D {
            D(self.0 + b.0, self.1 + b.1, self.2 + b.2, self.3 + b.3)
        }
    }
    impl Sub for D {
        type Output = Self;
        fn sub(self, b: D) -> D {
            D(self.0 - b.0, self.1 - b.1, self.2 - b.2, self.3 - b.3)
        }
    }
    impl Mul for D {
        type Output = Self;
        fn mul(self, b: D) -> D {
            D(
                self.0 * b.0,
                self.1 * b.0 + self.0 * b.1,
                self.2 * b.0 + self.0 * b.2,
                self.3 * b.0 + self.0 * b.3 + self.1 * b.2 + self.2 * b.1,
            )
        }
    }
    impl D {
        fn inv(self) -> D {
            let v = 1. / self.0;
            D(
                v,
                -v * v * self.1,
                -v * v * self.2,
                v * v * (2. * v * self.1 * self.2 - self.3),
            )
        }
        fn log_cross(self) -> f64 {
            self.3 / self.0 - self.1 * self.2 / (self.0 * self.0)
        }
    }
    fn bin(n: usize, k: usize) -> f64 {
        (1..=k).fold(1., |a, i| a * (n + 1 - i) as f64 / i as f64)
    }
    fn convolution(a: &[D], b: &[D]) -> Vec<D> {
        let n = a.len() - 1;
        let m = b.len() - 1;
        (0..=n + m)
            .map(|k| {
                (k.saturating_sub(m)..=k.min(n)).fold(c(0.), |v, i| {
                    v + a[i] * b[k - i] * c(bin(n, i) * bin(m, k - i) / bin(n + m, k))
                })
            })
            .collect()
    }
    fn local_ids(p: &Prepared, i: usize) -> [usize; 5] {
        let h = 3 * i;
        let n = p.variables().len();
        let boundary = n + 3 * p.spec().axes();
        [
            if i == 0 { boundary } else { h - 2 },
            if i == 0 { boundary + 1 } else { h - 1 },
            h,
            if h + 1 == n { boundary + 2 } else { h + 1 },
            if h + 1 == n { boundary + 3 } else { h + 2 },
        ]
    }
    fn clock([v, a, h, w, b]: [D; 5], l: f64, r: f64) -> [Vec<D>; 4] {
        let u = vec![
            v,
            v + h * a * c(0.25),
            c(5. * (r - l)) * h.inv() + h * (b - a) * c(0.25) - (v + w) * c(2.),
            w - h * b * c(0.25),
            w,
        ];
        let pos = vec![
            c(l),
            c(l) + v * h * c(0.2),
            c(l) + h * (v * c(0.4) + h * a * c(0.05)),
            c(r) + h * (h * b * c(0.05) - w * c(0.4)),
            c(r) - w * h * c(0.2),
            c(r),
        ];
        let diff = |p: &[D]| {
            p.windows(2)
                .map(|s| (s[1] - s[0]) * c((p.len() - 1) as f64) * h.inv())
                .collect::<Vec<_>>()
        };
        let a = diff(&u);
        let j = diff(&a);
        [pos, u, a, j]
    }
    fn mixed(y: [Vec<D>; 4], q: [D; 4], limit: [D; 3]) -> f64 {
        let [s, v, a, k] = y;
        let ss = convolution(&s, &s);
        let q1: Vec<_> = convolution(&s, &[c(1.); 6])
            .iter()
            .zip(ss)
            .map(|(&t, t2)| q[1] + q[2] * c(2.) * t + q[3] * c(3.) * t2)
            .collect();
        let q2: Vec<_> = s.iter().map(|&t| q[2] * c(2.) + q[3] * c(6.) * t).collect();
        let vv = convolution(&v, &v);
        let y1 = convolution(&v, &q1);
        let y2: Vec<_> = convolution(&a, &q1)
            .into_iter()
            .zip(convolution(&vv, &q2))
            .map(|(u, v)| u + v)
            .collect();
        let y3: Vec<_> = convolution(&k, &q1)
            .into_iter()
            .zip(convolution(&convolution(&v, &a), &q2))
            .zip(convolution(&vv, &v))
            .map(|((u, v), w)| u + v * c(3.) + w * q[3] * c(6.))
            .collect();
        [y1, y2, y3]
            .into_iter()
            .zip(limit)
            .map(|(row, l)| {
                row.into_iter()
                    .map(|v| ((l + v) * (l - v)).log_cross())
                    .sum::<f64>()
            })
            .sum()
    }
    fn tangent_matrix(p: &Prepared) -> Vec<Vec<f64>> {
        let spec = p.spec();
        let d = spec.axes();
        let n = p.variables().len();
        let vals = [p.variables(), p.parameters()].concat();
        let mut h = vec![vec![0.; vals.len()]; n];
        for (i, g) in spec.grid().windows(2).enumerate() {
            let ids = local_ids(p, i);
            let pieces: Vec<_> = spec
                .breaks()
                .windows(2)
                .enumerate()
                .filter(|(_, b)| b[0] < g[1] && b[1] > g[0])
                .collect();
            let rho = 10. * spec.mu() / (15 * (spec.grid().len() - 1) * pieces.len()) as f64;
            for (piece, b) in pieces {
                for j in 0..d {
                    let limits: [usize; 3] = std::array::from_fn(|k| n + j + d * k);
                    let coeff: [usize; 4] =
                        std::array::from_fn(|k| n + 3 * d + 4 + d * (4 * piece + k) + j);
                    for row in ids.into_iter().filter(|&i| i < n) {
                        for col in ids.into_iter().chain(limits).chain(coeff) {
                            let get =
                                |i: usize| D(vals[i], f64::from(i == row), f64::from(i == col), 0.);
                            let y = clock(ids.map(get), g[0] - b[0], g[1] - b[0]);
                            h[row][col] -= rho * mixed(y, coeff.map(get), limits.map(get));
                        }
                    }
                }
            }
        }
        for k in 0..n {
            let pivot = (k..n)
                .max_by(|&i, &j| h[i][k].abs().total_cmp(&h[j][k].abs()))
                .unwrap();
            h.swap(k, pivot);
            let a = h[k][k];
            assert!(a.abs() > 1e-14);
            for x in &mut h[k] {
                *x /= a
            }
            let pivot = h[k].clone();
            for (i, r) in h.iter_mut().enumerate() {
                if i != k {
                    let a = r[k];
                    for (x, b) in r.iter_mut().zip(&pivot) {
                        *x -= a * b
                    }
                }
            }
        }
        h
    }
    fn column(p: &Prepared, h: &[Vec<f64>], col: usize) -> Vec<f64> {
        let spec = p.spec();
        let n = h.len();
        let d = spec.axes();
        let m = spec.samples();
        let mut inputs: Vec<_> = p
            .variables()
            .iter()
            .enumerate()
            .map(|(i, &v)| D(v, -h[i][n + col], 0., 0.))
            .collect();
        inputs.extend(
            p.parameters()
                .iter()
                .enumerate()
                .map(|(i, &v)| D(v, f64::from(i == col), 0., 0.)),
        );
        let mut times = vec![c(0.)];
        for i in (0..n).step_by(3) {
            times.push(*times.last().unwrap() + inputs[i])
        }
        let total = *times.last().unwrap();
        let mut y = vec![0.; spec.output_len()];
        y[0] = total.1;
        for t in 0..=m {
            let f = if t == m {
                spec.fraction()
            } else {
                (t - usize::from(t >= m / 2)) as f64 / (m - 2) as f64
            };
            let time = total * c(f);
            let left = t + 1 == m / 2 || t + 1 == m;
            let i = times
                .partition_point(|v| v.0 < time.0 || (!left && v.0 == time.0))
                .saturating_sub(1)
                .min(times.len() - 2);
            let r = (time - times[i]) * inputs[3 * i].inv();
            let values = clock(
                local_ids(p, i).map(|k| inputs[k]),
                spec.grid()[i],
                spec.grid()[i + 1],
            );
            let [s, v, a, k] = values.map(|mut b| {
                for count in (1..b.len()).rev() {
                    for i in 0..count {
                        b[i] = b[i] + r * (b[i + 1] - b[i])
                    }
                }
                b[0]
            });
            if t < m {
                y[1 + t] = (v * v).1;
                y[1 + m + t] = a.1
            }
            let piece = spec
                .breaks()
                .partition_point(|&x| x <= s.0)
                .saturating_sub(1)
                .min(spec.breaks().len() - 2);
            let u = s - c(spec.breaks()[piece]);
            for j in 0..d {
                let [q, b, e, f] =
                    std::array::from_fn(|k| inputs[n + 3 * d + 4 + (piece * 4 + k) * d + j]);
                let val = if t == m {
                    q + u * (b + u * (e + u * f))
                } else {
                    (b + u * (c(2.) * e + c(3.) * u * f)) * k
                        + c(3.) * (c(2.) * e + c(6.) * u * f) * v * a
                        + c(6.) * f * v * v * v
                };
                y[1 + 2 * m + t * d + j] = val.1;
            }
        }
        y
    }
    #[test]
    fn independent_dense() {
        for (case, (s, x)) in cases().into_iter().enumerate() {
            let p = solve(&s, &x);
            let h = tangent_matrix(&p);
            let columns: Vec<_> = (0..x.len()).map(|i| column(&p, &h, i)).collect();
            let mut forward = 0f64;
            let mut reverse = 0f64;
            for (i, col) in columns.iter().enumerate() {
                let mut e = vec![0.; x.len()];
                e[i] = 1.;
                for (t, u) in p.jvp(&e).unwrap().iter().zip(col) {
                    forward = forward.max((t - u).abs())
                }
            }
            for i in 0..s.output_len() {
                let mut e = vec![0.; s.output_len()];
                e[i] = 1.;
                for (t, col) in p.vjp(&e).unwrap().iter().zip(&columns) {
                    reverse = reverse.max((t - col[i]).abs())
                }
            }
            println!("dense {case} JVP {forward:.3e} VJP {reverse:.3e}");
            assert!(forward < 1e-8 && reverse < 1e-8)
        }
    }
}

#[test]
fn seven_axis_bspline() {
    let knots = [0., 0., 0., 0., 0.31, 0.64, 1., 1., 1., 1.];
    let mut params = [vec![2.; 7], vec![3.; 7], vec![20.; 7], vec![0.; 4]].concat();
    for span in 3..=5 {
        let mut coeff = [[0.; 7]; 4];
        for j in 0..7 {
            let mut row = [[0.; 4]; 4];
            for (i, a) in row.iter_mut().enumerate() {
                let index = span - 3 + i;
                let g = knots[index + 1..index + 4].iter().sum::<f64>() / 3.;
                a[0] = if j == 0 {
                    g
                } else {
                    (0.3 + 0.08 * (j - 1) as f64) * g + 0.025 * (j as f64 * g).sin()
                };
            }
            for r in 1..=3 {
                for i in (r..=3).rev() {
                    let t = span - 3 + i;
                    let inv = 1. / (knots[t + 4 - r] - knots[t]);
                    let f = (knots[span] - knots[t]) * inv;
                    for k in (0..=r).rev() {
                        let slope = if k == 0 {
                            0.
                        } else {
                            inv * (row[i][k - 1] - row[i - 1][k - 1])
                        };
                        row[i][k] = row[i - 1][k] + f * (row[i][k] - row[i - 1][k]) + slope;
                    }
                }
            }
            for (a, v) in coeff.iter_mut().zip(row[3]) {
                a[j] = v
            }
        }
        params.extend(coeff.into_iter().flatten())
    }
    let s = Spec::new(spec(7, 3, 0.01).grid(), &knots[3..=6], 7, 3, 0.01).unwrap();
    let p = solve(&s, &params);
    assert_eq!(p.x().unwrap().len(), 14);
    assert_eq!(p.u().unwrap().len(), 14);
    assert_eq!(p.j().unwrap().len(), 98);
    assert_eq!(p.sample().unwrap().len(), 7);
    println!("seven axis spline T {}", p.duration())
}
fn uniform(n: usize) -> Vec<f64> {
    (0..n).map(|i| i as f64 / (n - 1) as f64).collect()
}
fn coincident(cubics: &[f64], limits: [f64; 3]) -> (Spec, Vec<f64>) {
    let breaks = uniform(cubics.len() + 1);
    let mut x = [&limits[..], &[0.; 4]].concat();
    let mut c = [0., 1., 0., 0.];
    for (&k, b) in cubics.iter().zip(breaks.windows(2)) {
        c[3] = k;
        x.extend(c);
        let h = b[1] - b[0];
        c[0] += h * (c[1] + h * (c[2] + h * k));
        c[1] += h * (2. * c[2] + 3. * h * k);
        c[2] += 3. * h * k;
    }
    (Spec::new(&uniform(13), &breaks, 1, 3, 0.01).unwrap(), x)
}
fn exact() -> (Spec, Vec<f64>, Trajectory) {
    let grid = [0., 0.9, 1.];
    let h = 0.2074385283414626;
    let v = 0.5 - 1.25 * h * h;
    let a = -2.5 * h;
    (
        Spec::new(&grid, &grid, 1, 3, 0.01).unwrap(),
        vec![
            10., 10., 2.5, 0.5, 0., v, a, 0., 1., 0., 0., 0.9, 1., 0., 4.,
        ],
        Trajectory {
            knots_t: vec![0., 1.8, 1.8 + h],
            local_seconds: vec![[0., 0.5, 0., 0., 0., 0.], [0.9, 0.5, 0., -2.5 / 6., 0., 0.]],
            velocity: vec![0.5, 0.5, v],
            acceleration: vec![0., 0., a],
            sides: vec![],
        },
    )
}

#[test]
fn composed_joins() {
    let grid = uniform(3);
    let s = Spec::new(&grid, &[0., 0.47, 1.], 1, 2, 0.01).unwrap();
    let mut x = [
        12., 108., 4320., 0., 0., 0., 0., 0., 1., 0., 0., 0.47, 1., 4.5e-11, 0.,
    ];
    assert_eq!(
        s.prepare(&x, true).unwrap().status(),
        Status::InsufficientAccuracy
    );
    x[13] = 0.;
    solve(&s, &x);
    let mut t = Trajectory {
        knots_t: grid.clone(),
        local_seconds: vec![[0., 1., 0., 5e-10 / 3., 0., 0.], [0.5, 1., 0., 0., 0., 0.]],
        velocity: vec![1.; 3],
        acceleration: vec![0.; 3],
        sides: vec![],
    };
    let s = Spec::new(&grid, &[0., 1.], 1, 1, 0.01).unwrap();
    let x = [20., 20., 20., 1., 0., 1., 0., 0., 10., 0., 0.];
    assert!(!verify(&s, &x, 1., &t));
    t.local_seconds[0][3] = 0.;
    assert!(verify(&s, &x, 1., &t));
    let s = Spec::new(&grid, &grid, 1, 1, 0.01).unwrap();
    let x = [
        20.,
        20.,
        20.,
        1.,
        0.,
        1.,
        0.,
        1e8,
        0.2,
        0.,
        0.,
        100000000.1,
        0.2,
        0.,
        0.,
    ];
    assert!(s.prepare(&x, true).is_err());
    assert!(!verify(&s, &x, 1., &t));
}

#[test]
fn coincident_breaks() {
    let (s, x, mut t) = exact();
    assert!(verify(&s, &x, t.knots_t[2], &t));
    t.local_seconds[0][3] = 1e-11;
    assert!(!verify(&s, &x, t.knots_t[2], &t));
    for (s, x) in [
        coincident(&[4., -4., 4., -4.], [2., 3., 10.]),
        coincident(&[2., -2.], [5., 10., 10.]),
    ] {
        solve(&s, &x);
    }
}

#[test]
fn nearby_limits() {
    let s = spec(1, 1, 0.01);
    for l in [
        [3. - 1e-5, 5., 4.],
        [3., 5. + 1e-5, 4.],
        [3., 5., 4. - 1e-6],
    ] {
        solve(&s, &line(l));
    }
    for (k, h) in [(100, 1e-7), (25, 1e-6)] {
        for i in -k..=k {
            let p = s
                .prepare(&line([3., 5., 4. + f64::from(i) * h]), false)
                .unwrap();
            assert_eq!(p.status(), Status::Ok, "{i} {h} {:?}", p.diagnostics());
            assert!(p.diagnostics().scaled_residual < 1e-9);
        }
    }
}

#[test]
fn moving_adjoint() {
    for (n, d, mu) in [(49, 2, 0.01), (13, 3, 0.0001)] {
        let s = Spec::new(&uniform(n), &[0., 1.], d, 3, mu).unwrap();
        let (_, x) = curved(d, true);
        let p = solve(&s, &x);
        let mut seed = 419;
        let mut max = 0f64;
        for _ in 0..1024 {
            let v = draw(&mut seed, x.len());
            let w = draw(&mut seed, s.output_len());
            let e = (dot(&p.jvp(&v).unwrap(), &w) - dot(&p.vjp(&w).unwrap(), &v)).abs();
            assert!(e.is_finite());
            max = max.max(e);
        }
        println!("n={n} mu={mu} adjoint {max:.3e}");
        assert!(max < 1e-12);
    }
}
