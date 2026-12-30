use chronopath::{
    barrier::Options,
    cone::{ConeGrid, ConeRow},
    grid::{Endpoint, Grid},
    physical::{Bounds, Row},
    smooth_v2::{Interval, Layout, products_batch, solve_batch},
};
const INF: f64 = f64::INFINITY;
fn options(mu: f64) -> Options {
    Options {
        mu,
        tolerance: 2e-15,
        max_iterations: 160,
    }
}
fn layout(h: &[f64], m: usize, rows: &[[i32; 4]]) -> Layout {
    Layout::new(h, m, rows, options(0.04)).unwrap()
}
fn solve(l: &Layout, p: &[f64]) -> Vec<f64> {
    let b = solve_batch(l, p).unwrap();
    assert_eq!(b.status, [0], "{p:?}");
    b.y
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn audit(l: &Layout, p: &[f64], skip: &[usize]) {
    let y = solve(l, p);
    let b = solve_batch(l, p).unwrap();
    let w: Vec<_> = (1..=y.len()).map(|i| i as f64 / y.len() as f64).collect();
    let product = |mode, seed: &[f64]| {
        let o = products_batch(l, p, &b.state, &b.status, mode, seed).unwrap();
        assert_eq!(o.product_status, [0], "{p:?}");
        o.out
    };
    let pull = product(2, &w);
    let mut worst = [0f64; 3];
    for i in 0..p.len() {
        if !p[i].is_finite() || skip.contains(&i) {
            assert_eq!(pull[i], 0.);
            continue;
        }
        let mut v = vec![0.; p.len()];
        v[i] = 1.;
        if i < 4 && p[i] == p[i ^ 1] {
            assert_eq!(pull[i], pull[i ^ 1]);
            if i % 2 == 1 {
                continue;
            }
            v[i ^ 1] = 1.;
        }
        let dy = product(1, &v);
        let adj = (dot(&dy, &w) - dot(&pull, &v)).abs();
        assert!(adj < 1e-12, "{i} {adj}");
        worst[0] = worst[0].max(adj);
        let step = 0.00005;
        let eval = |a: f64| {
            let input: Vec<_> = p.iter().zip(&v).map(|(x, d)| x + a * step * d).collect();
            solve(l, &input)
        };
        let [a, b, c, d] = [-2., -1., 1., 2.].map(eval);
        for j in 0..dy.len() {
            let centered = (c[j] - b[j]) / (2. * step);
            let fourth = (8. * (c[j] - b[j]) - (d[j] - a[j])) / (12. * step);
            let err = (dy[j] - fourth).abs();
            assert!(err < 1e-10, "{i} {j}: {} {fourth} {err} {p:?}", dy[j]);
            worst[1] = worst[1].max((dy[j] - centered).abs());
            worst[2] = worst[2].max(err);
        }
    }
    println!("audit {:?} {worst:?}", &p[..4]);
    assert!(worst[1] < 1e-7);
}

#[test]
fn endpoints_and_matrices() {
    for family in 0..3 {
        let mut rows = vec![];
        let mut tail = vec![];
        if family != 1 {
            rows.extend([[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [2, 2, 0, 0]]);
            tail.extend([
                0.7, 0.2, -1.5, 1.5, 0., 1., -INF, 1.6, 0.7, 0.2, -1.5, 1.5, 0., 1., -INF, 1.25,
            ]);
        }
        let m = rows.len();
        if family != 0 {
            rows.extend([[0, 1, 0, 4], [1, 0, 4, 1], [2, 2, 5, 1]]);
            tail.extend([
                0.12, 0.4, 1.2, -0.1, 0.2, 1.8, 0., 0.5, 1.3, 0.02, 0.3, 0.1, 0.01, 0.4, 0., 0.1,
                -0.08, 0.04, 0.13, 0., -0.1, 0.03, 0.1, 0.12, 0., 0.2, 0.05,
            ]);
        }
        let l = layout(&[1., 1.2], m, &rows);
        for start in [[0.7, 0.7], [0.2, 1.1]] {
            for end in [[0.65, 0.65], [0.3, 1.05]] {
                let p = [&start[..], &end[..], &tail].concat();
                let mut skip = vec![];
                if m > 0 {
                    skip.push(16)
                }
                if family != 0 {
                    skip.extend([4 + 4 * m + 6, 4 + 4 * m + 9 + 15])
                }
                audit(&l, &p, &skip);
            }
        }
    }
}

#[test]
fn terminal_products() {
    let l = layout(&[1.], 2, &[[1, 3, 0, 0], [1, 3, 0, 0]]);
    audit(
        &l,
        &[0.2, 1.2, 0.3, INF, 1., -0.3, 0.1, INF, -1., -0.7, -1.5, INF],
        &[],
    );
    let l = layout(&[1.], 0, &[[1, 3, 0, 2]]);
    audit(
        &l,
        &[
            0.6, 0.6, 0.1, INF, 0.05, 0.2, 1.5, 1., 0.1, 0.2, 0.1, 0.9, -0.1,
        ],
        &[],
    );
    let l = layout(&[1.], 1, &[[1, 3, 0, 0], [1, 3, 0, 2]]);
    audit(
        &l,
        &[
            0.6, 0.6, 0.1, INF, 1., -0.1, 0.3, INF, 0.05, 0.2, 1.5, 1., 0.1, 0.2, 0.1, 0.9, -0.1,
        ],
        &[],
    );
}

#[test]
fn modes_two_nodes_and_stop() {
    for rows in [vec![], vec![[0, 1, 0, 1]]] {
        let l = layout(&[1.], 0, &rows);
        for start in [[0.6, 0.6], [0.15, 1.1]] {
            for end in [[0.7, 0.7], [0.2, 1.2]] {
                let mut p = [start, end].concat();
                if !rows.is_empty() {
                    p.extend([0.2, 0.1, 1.4, 0.1, 0.2, 0.1])
                }
                audit(&l, &p, &[]);
            }
        }
    }
    let l = layout(&[1.], 0, &[]);
    for end in [[0.7, 0.7], [0., 1.1]] {
        let p = [0., 0., end[0], end[1]];
        let b = solve_batch(&l, &p).unwrap();
        let o = products_batch(&l, &p, &b.state, &b.status, 1, &[1., 1., 0., 0.]).unwrap();
        assert_eq!(o.product_status, [0]);
        let h = 1e-5;
        let a = solve(&l, &[h, h, end[0], end[1]]);
        let c = solve(&l, &[2. * h, 2. * h, end[0], end[1]]);
        for j in 0..4 {
            assert!((o.out[j] - ((-3. * b.y[j] + 4. * a[j] - c[j]) / (2. * h))).abs() < 2e-9)
        }
    }
}

#[test]
fn nongreedy_and_caps() {
    for mu in [0.01, 0.0001, 1e-6, 1e-8] {
        let l = Layout::new(&[1.], 1, &[[0, 0, 0, 0]], options(mu)).unwrap();
        let y = solve(&l, &[0., INF, 0., INF, 1., 2., 0., 2.]);
        assert!((y[0] - y[1]).abs() < 1e-12);
        assert!((y[0] - 1.).abs() < 5. * mu);
        assert!(y[3] >= 0.5 && y[3] - 0.5 < 4. * mu);
        println!("mu {mu:e} dx {:e} dt {:e}", 1. - y[0], y[3] - 0.5);
    }
    for cap in [0.8, 1., 1.2] {
        let l = layout(&[1.], 1, &[[1, 2, 0, 0]]);
        let y = solve(&l, &[0.5, 0.5, 0., 1., 0., 1., -INF, cap]);
        let x = y[1];
        let r = x.sqrt();
        let g = -0.5 / r / (0.5 + r).powi(2) + 0.04 * (1. / (1. - x) + 1. / (cap - x) - 1. / x);
        assert!(g.abs() < 1e-12);
        println!("cap {cap} residual {:e}", g.abs())
    }
}
#[test]
fn invalid_and_failed_lanes() {
    for row in [
        [1, 0, 0, 0],
        [0, 2, 0, 0],
        [1, 4, 0, 0],
        [0, 0, 1, 1],
        [0, 0, 0, -1],
    ] {
        assert!(Layout::new(&[1.], 0, &[row], options(0.04)).is_err())
    }
    let l = layout(&[1.], 0, &[]);
    assert!(solve_batch(&l, &[0.; 5]).is_err());
    for lo in [-1., INF, f64::NAN, 1e200, 1e-200] {
        assert_eq!(solve_batch(&l, &[lo, INF, 0., 1.]).unwrap().status, [1])
    }
    let p = [
        0., 0., 0., 0., 0., INF, 0., INF, 1., 0., 0., 1., 0., 1., 0., 1.,
    ];
    let mut b = solve_batch(&l, &p).unwrap();
    assert_eq!(b.status, [2, 4, 1, 0]);
    for mode in [1, 2] {
        let mut seed = vec![f64::NAN; 16];
        seed[4] = INF;
        seed[8] = -INF;
        seed[12..].fill(1.);
        let o = products_batch(&l, &p, &b.state, &b.status, mode, &seed).unwrap();
        assert_eq!(o.product_status, b.status);
        assert_eq!(&o.out[..12], &[0.; 12]);
        seed[14] = f64::NAN;
        assert_eq!(
            products_batch(&l, &p, &b.state, &b.status, mode, &seed)
                .unwrap()
                .product_status[3],
            7
        )
    }
    b.state[29] = 0.;
    assert_eq!(
        products_batch(&l, &p, &b.state, &b.status, 1, &[1.; 16])
            .unwrap()
            .product_status[3],
        7
    );
    let l = layout(&[1.], 1, &[[0, 0, 0, 0]]);
    assert_eq!(
        solve_batch(
            &l,
            &[0., 0.1f64.sqrt(), 0.9f64.sqrt(), 1., 1., 0., -0.2, 0.2]
        )
        .unwrap()
        .status,
        [2]
    );
    assert_eq!(
        solve_batch(&l, &[0., 1., 0., 1., 0., 1., 0.5, 0.5])
            .unwrap()
            .status,
        [3]
    );
    let l = Layout::new(
        &[1.],
        0,
        &[],
        Options {
            max_iterations: 1,
            ..options(0.04)
        },
    )
    .unwrap();
    assert_eq!(solve_batch(&l, &[0., 1., 0., 1.]).unwrap().status, [6]);
}
#[test]
fn bounded_grid_units() {
    let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.25), None, Some(0.25)]).unwrap();
    let mut c = ConeGrid::new(&[0., 0.5, 1.]).unwrap();
    for i in 0..2 {
        let row = Row::new(1., 0., Bounds::new(-1., 1.).unwrap()).unwrap();
        g.add(i, Endpoint::Left, row).unwrap();
        c.add_linear(i, Endpoint::Left, row).unwrap()
    }
    let r = Interval { lo: 0.25, hi: 0.25 };
    let opts = options(0.04);
    let v1 = g.barrier(opts).unwrap();
    let a = g.prepare_bounded(r, r, opts).unwrap();
    let b = c.prepare_bounded(r, r, opts).unwrap();
    assert_eq!(a.output(), b.output());
    assert!((v1.x[1] - a.output()[1]).abs() < 1e-12);
    assert_eq!(a.jvp(&[1.; 12]).unwrap()[0], 1.);
    c.add(
        2,
        Endpoint::Left,
        ConeRow {
            a: 0.,
            b: 1.,
            rhs: 1.,
            p: vec![[0., 0., 0.1]],
        },
    )
    .unwrap();
    let free = Interval { lo: 0., hi: INF };
    assert!(g.prepare_bounded(r, free, opts).is_err());
    let d = c.prepare_bounded(r, free, opts).unwrap();
    assert!(d.output()[2] < 0.9)
}

#[test]
fn terminal_witness_and_ambiguous_products() {
    let l = layout(&[1.], 2, &[[1, 3, 0, 0], [1, 3, 0, 0]]);
    for end in [[1., 1.], [0.9, 1.2]] {
        let p = [0., 1., end[0], end[1], 1., -1., 0., INF, 1., 1., -INF, 1.5];
        assert_eq!(solve_batch(&l, &p).unwrap().status, [2])
    }
    let l = layout(&[1.], 0, &[[1, 3, 0, 2], [1, 3, 2, 2]]);
    let p = [
        0.6, 0.6, 0., INF, 0., 0., 1., 0., 0., 1., 1., 0., 0., 0., 1., 0., 1., 0., 0., 0., 1., 0.,
    ];
    let b = solve_batch(&l, &p).unwrap();
    assert_eq!(b.status, [0]);
    assert!(b.y[1] < 1.);
    assert_eq!(
        products_batch(&l, &p, &b.state, &b.status, 2, &[1.; 4])
            .unwrap()
            .product_status,
        [7]
    );
    let l = layout(&[1.], 0, &[[1, 3, 0, 1]]);
    let p = [0.5, 0.5, 0., INF, 0., 1., 1., 1., 0., 0.];
    let b = solve_batch(&l, &p).unwrap();
    assert_eq!(b.status, [0]);
    assert_eq!(
        products_batch(&l, &p, &b.state, &b.status, 2, &[1.; 4])
            .unwrap()
            .product_status,
        [7]
    );
}

#[test]
fn degeneracies() {
    let l = layout(&[1.], 0, &[]);
    let v = 1e-160f64;
    assert_eq!(
        solve_batch(&l, &[v, v.next_up(), 1., 1.]).unwrap().status,
        [1]
    );
    let v = 1.5000000000000002f64;
    assert_eq!(
        solve_batch(&l, &[v, v.next_up(), 1., 1.]).unwrap().status,
        [5]
    );
    let l = layout(&[1.], 1, &[[0, 0, 0, 0]]);
    assert_eq!(
        solve_batch(&l, &[0., 1., 0., 1., 1., 0., 0., 0.])
            .unwrap()
            .status,
        [3]
    );
    let l = layout(&[1.], 0, &[[1, 2, 0, 0]]);
    let y = solve(&l, &[0.5, 0.5, 0., INF, 0., 1., 1.]);
    let x = y[1];
    let g = -0.5 / x.sqrt() / (0.5 + x.sqrt()).powi(2) + 0.04 * (2. / (1. - x) - 1. / x);
    assert!(g.abs() < 1e-12);
    assert_eq!(
        solve_batch(&l, &[0.5, 0.5, 0., INF, 0.1, 1., 1.])
            .unwrap()
            .status,
        [1]
    );
    let l = layout(&[1.], 0, &[[1, 2, 0, 1]]);
    for scale in [1e-150, 1., 1e150] {
        let p = [0.5, 0.5, 0.2, INF, 0., scale, scale, 0., 0., 0.1 * scale];
        let x = solve(&l, &p)[1];
        let g = -0.5 / x.sqrt() / (0.5 + x.sqrt()).powi(2)
            + 0.04 * (1. / (0.9 - x) + 1. / (1.1 - x) - 1. / (x - 0.04));
        assert!(g.abs() < 1e-12)
    }
}

#[derive(Clone, Copy)]
struct C(f64, f64);
impl std::ops::Add for C {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1)
    }
}
impl std::ops::Sub for C {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1)
    }
}
impl std::ops::Mul for C {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self(self.0 * b.0 - self.1 * b.1, self.0 * b.1 + self.1 * b.0)
    }
}
impl std::ops::Div for C {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let d = b.0 * b.0 + b.1 * b.1;
        Self(
            (self.0 * b.0 + self.1 * b.1) / d,
            (self.1 * b.0 - self.0 * b.1) / d,
        )
    }
}
impl C {
    fn sqrt(self) -> Self {
        let r = ((self.0.hypot(self.1) + self.0) * 0.5).sqrt();
        Self(r, self.1 / (2. * r))
    }
}
fn scalar_stationarity(p: &[C], x: C) -> C {
    let one = C(1., 0.);
    let two = C(2., 0.);
    let v = (p[0] + p[1]) / two;
    let u = x - v * v;
    let y = p[4] * u + p[5] * v * v;
    let log_linear = p[4] / (y - p[6]) - p[4] / (p[7] - y);
    let t = p[14] - p[12] * u - p[13] * x;
    let mut det = t * t;
    let mut numerator = C(0., 0.) - t * (p[12] + p[13]);
    for z in p[18..30].chunks_exact(3) {
        let v = z[0] * u + z[1] * x + z[2];
        det = det - v * v;
        numerator = numerator - v * (z[0] + z[1])
    }
    let intercept = p[10] / p[8];
    let slope = C(0., 0.) - p[9] / p[8];
    let a = p[17] - p[15] * intercept;
    let b = C(0., 0.) - p[15] * slope - p[16];
    let mut q = [a * a, a * b, b * b];
    for z in p[30..].chunks_exact(3) {
        let c = z[0] * intercept + z[2];
        let d = z[0] * slope + z[1];
        q = [q[0] - c * c, q[1] - c * d, q[2] - d * d]
    }
    let upper = (C(0., 0.) - q[1] - (q[1] * q[1] - q[0] * q[2]).sqrt()) / q[2];
    let lower = (C(0., 0.) - q[1] + (q[1] * q[1] - q[0] * q[2]).sqrt()) / q[2];
    let r = x.sqrt();
    let logs = one / (x - p[2] * p[2]) - one / (p[3] * p[3] - x)
        + log_linear
        + two * numerator / det
        + one / (x - lower)
        - one / (upper - x);
    C(-0.5, 0.) / r / (v + r) / (v + r) - C(0.04, 0.) * logs
}
#[test]
fn independent_complex_resolve() {
    let l = layout(
        &[1.],
        2,
        &[[0, 0, 0, 0], [1, 3, 0, 0], [0, 1, 0, 4], [1, 3, 4, 2]],
    );
    let p = [
        0.6, 0.6, 0.1, 1.3, 0.7, 0.3, -1.5, 1.5, 1., -0.1, 0.3, INF, 0.12, 0.4, 1.2, 0.05, 0.2,
        1.5, 0.02, 0.3, 0.1, 0.01, 0.4, 0., 0.1, -0.08, 0.04, 0.13, 0., -0.1, 1., 0.1, 0.2, 0.1,
        0.9, -0.1,
    ];
    let b = solve_batch(&l, &p).unwrap();
    assert_eq!(b.status, [0]);
    let base = p.map(|v| C(v, 0.));
    let x = C(b.y[1], 0.);
    let residual = scalar_stationarity(&base, x).0.abs();
    assert!(residual < 1e-12, "{residual}");
    let h = 1e-22;
    let curvature = C(scalar_stationarity(&base, C(x.0, h)).1 / h, 0.);
    let mut worst = 0f64;
    for i in 0..p.len() {
        if !p[i].is_finite() {
            continue;
        }
        let mut v = [0.; 36];
        v[i] = 1.;
        let mut perturbed = base;
        perturbed[i].1 = h;
        let mut z = x;
        for _ in 0..4 {
            z = z - scalar_stationarity(&perturbed, z) / curvature
        }
        let speed = (perturbed[0] + perturbed[1]) / C(2., 0.);
        let y = [
            speed * speed,
            z,
            z - speed * speed,
            C(1., 0.) / (speed + z.sqrt()),
        ];
        let dy = products_batch(&l, &p, &b.state, &b.status, 1, &v).unwrap();
        assert_eq!(dy.product_status, [0]);
        for (a, r) in dy.out.iter().zip(y) {
            worst = worst.max((a - r.1 / h).abs())
        }
    }
    println!("complex max {worst:e} stationarity {residual:e}");
    assert!(worst < 1e-10)
}

#[test]
fn nonuniform_free_windows_against_analytic_maxima() {
    let free = [0., INF];
    let a = [0.7, 0.7];
    let b = [0.65, 0.65];
    let cases = [
        [a, free],
        [free, b],
        [free, free],
        [[0.2, 0.95], [0., 1.05]],
        [[0.4, 1.8], [0.3, 1.7]],
        [a, b],
        [[0.4, INF], free],
    ];
    for mu in [1e-2, 1e-4, 1e-6, 1e-8] {
        let mut worst = [0f64; 2];
        for cone in [false, true] {
            let mut rows = vec![
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [1, 0, 0, 0],
                [1, 0, 0, 0],
                [2, 2, 0, 0],
            ];
            if cone {
                rows.push([0, 1, 0, 2])
            }
            let l = Layout::new(&[1., 1.2], 5, &rows, options(mu)).unwrap();
            for [start, end] in cases {
                let mut p = [start, end].concat();
                p.extend([
                    0., 1., 0., 1.35, 0.7, 0.2, -1.5, 1.5, 0., 1., 0., 1.6, 0.7, 0.2, -1.5, 1.5,
                    0., 1., 0., 1.25,
                ]);
                if cone {
                    p.extend([0., 0.4, 1.2, 0., 0.3, 0.1, 0., 0.4, 0.])
                }
                let y = solve(&l, &p);
                let mid = if cone {
                    ((1.02f64.powi(2) + 0.36 * 1.43).sqrt() - 1.02) / 0.18
                } else {
                    1.6
                };
                let exact = [
                    1.35f64.min(start[1] * start[1]),
                    mid,
                    1.25f64.min(end[1] * end[1]),
                ];
                let t = 1. / (exact[0].sqrt() + mid.sqrt()) + 1.2 / (mid.sqrt() + exact[2].sqrt());
                for j in 0..3 {
                    assert!(y[j] <= exact[j] + 1e-14);
                    worst[0] = worst[0].max((exact[j] - y[j]).abs());
                }
                worst[1] = worst[1].max(y[5] - t);
                assert!(y[5] >= t - 1e-14);
            }
        }
        println!("analytic {mu:e} x {:e} duration {:e}", worst[0], worst[1]);
        assert!(worst[0] < 14. * mu && worst[1] < 4. * mu)
    }
}

#[test]
fn two_sided_terminal_ellipse() {
    let l = layout(&[1.], 0, &[[1, 3, 0, 2]]);
    audit(
        &l,
        &[
            0.5, 0.5, 0.1, INF, 0.05, 0.1, 0.7, 1., 0.1, 0.2, 0.1, 0.9, -1.1,
        ],
        &[],
    );
}

fn terminal_column(l: &Layout, p: &[f64], j: usize) -> f64 {
    let b = solve_batch(l, p).unwrap();
    assert_eq!(b.status, [0], "{p:?}");
    let mut v = vec![0.; p.len()];
    v[j] = 1.;
    let forward = products_batch(l, p, &b.state, &b.status, 1, &v).unwrap();
    let reverse = products_batch(l, p, &b.state, &b.status, 2, &[0., 1., 0., 0.]).unwrap();
    assert_eq!(forward.product_status, [0], "{p:?}");
    assert_eq!(reverse.product_status, [0], "{p:?}");
    let dx = forward.out[1];
    assert!((dx - reverse.out[j]).abs() <= 8. * f64::EPSILON * dx.abs().max(1.));
    let h = 1e-5;
    let [a, c, d, e] = [-2., -1., 1., 2.].map(|s| {
        let mut q = p.to_vec();
        q[j] += s * h;
        solve(l, &q)[1]
    });
    let fd = (8. * (d - c) - (e - a)) / (12. * h);
    assert!(
        (dx - fd).abs() < 2e-10 * dx.abs().max(1.),
        "{p:?} {j} {dx} {fd}"
    );
    dx
}

#[test]
fn mixed_columns_at_zero_free_slope() {
    for (side, a, b) in [(0, 0., 1.), (1, 1., -1.)] {
        let l = layout(&[1.], 1, &[[0, side, 0, 0]]);
        let p = [0.5, 0.5, 0., 1., a, b, -INF, 1.];
        assert!(terminal_column(&l, &p, 4) < 0.);
        terminal_column(&l, &p, 5);
    }
    let l = layout(&[1.], 1, &[[0, 0, 0, 0]]);
    solve(&l, &[0.5, 0.5, 0., 1., 0., 1., 0.25, 0.25]);
}

#[test]
fn parallel_terminal_columns() {
    let l = layout(&[1.], 2, &[[1, 3, 0, 0]; 2]);
    let p = [0.5, 0.5, 0., 1., 1., -0.25, 0., INF, 1., -0.25, -INF, 1.];
    for j in [4, 5, 6, 8, 9, 11] {
        terminal_column(&l, &p, j);
    }
}

#[test]
fn flat_terminal_extremum_rejects_products() {
    let l = layout(&[1.], 1, &[[1, 3, 0, 0], [1, 3, 0, 1]]);
    let p = [0.5, 0.5, 0., INF, 1., 0., -1., 2., 0., 1., 1.5, 0., 0., 0.5];
    let b = solve_batch(&l, &p).unwrap();
    assert_eq!(b.status, [0]);
    let mut v = [0.; 14];
    v[8] = 1.;
    for (mode, seed) in [(1, &v[..]), (2, &[0., 1., 0., 0.][..])] {
        let result = products_batch(&l, &p, &b.state, &b.status, mode, seed).unwrap();
        assert_eq!(result.product_status, [7]);
        assert!(result.out.iter().all(|x| *x == 0.));
    }
    let slopes = [-1e-6, 1e-6].map(|d| {
        let mut q = p;
        q[8] = d;
        (solve(&l, &q)[1] - b.y[1]) / d
    });
    assert!(slopes[0] < -1.7 && slopes[1] > 0.85);
}

#[test]
fn terminal_lower_bound_crosses_zero() {
    let l = layout(&[1.], 0, &[[1, 3, 0, 2]]);
    let circle = [0.5, 0.5, 0., INF, 0., 0., 1., 1., 0., 0., 0., 1., -1.];
    let tilted = [0.5, 0.5, 0.2, INF, 0., 0., 1., 0., 0.5, -1., 100., -1., 0.];
    for (p, j) in [(circle, 12), (tilted, 6)] {
        let x = solve(&l, &p)[1];
        let dx = terminal_column(&l, &p, j);
        for d in [-1e-6, 1e-6] {
            let mut q = p;
            q[j] += d;
            let slope = (solve(&l, &q)[1] - x) / d;
            assert!((slope - dx).abs() < 2e-8);
            assert!((terminal_column(&l, &q, j) - dx).abs() < 2e-8);
        }
    }
    for (shift, status) in [(1., 3), (2., 2)] {
        let mut p = circle;
        p[12] = shift;
        assert_eq!(solve_batch(&l, &p).unwrap().status, [status]);
    }
}

#[test]
fn parabolic_recession() {
    let l = layout(&[1.], 0, &[[1, 3, 0, 2]]);
    for (v, lo, hi, b, c) in [
        (0.6, 0., 1., 1., 0.),
        (0.5, 0., 1., 2., 0.),
        (0.5, 0.2, 0.9, 2., -1.),
    ] {
        let mut p = [v, v, lo, hi, -1., 0., 1., 1., 0., -1., 0., b, c];
        assert_eq!(terminal_column(&l, &p, 6), 0.);
        assert_eq!(solve(&l, &p), solve(&layout(&[1.], 0, &[]), &p[..4]));
        p[3] = INF;
        assert_eq!(solve_batch(&l, &p).unwrap().status, [4]);
        p[4] = 1.;
        p[7] = -1.;
        assert_eq!(solve_batch(&l, &p).unwrap().status, [4]);
    }
    let mut reciprocal = [0.5, 0.5, 0., INF, -1., -1., 0., 1., -1., 0., 0., 0., 2.];
    assert_eq!(solve_batch(&l, &reciprocal).unwrap().status, [4]);
    reciprocal[3] = 1.;
    solve(&l, &reciprocal);
    let l = layout(&[1.], 0, &[[0, 0, 0, 2]]);
    let p = [0., INF, 0., INF, -1., -1., 1., 1., 1., -1., 0., 2., 0.];
    assert_eq!(solve_batch(&l, &p).unwrap().status, [4]);
}

#[test]
fn terminal_constant_norm_planes() {
    for count in [0, 1] {
        let l = layout(&[1.], 0, &[[1, 3, 0, count]]);
        let mut p = vec![0.5, 0.5, 0.1, INF, 0., 0.7, 1.];
        if count == 1 {
            p.extend([0., 0., 0.15])
        }
        for j in [5, 6] {
            terminal_column(&l, &p, j);
        }
        for i in 0..100 {
            p[5] = 0.1 + 1.9 * i as f64 / 99.;
            let x = solve(&l, &p)[1];
            assert!(x > 0.01 && x * p[5] < 1. - 0.15 * count as f64);
        }
    }
}

#[test]
fn tilted_hyperbola_search() {
    let l = layout(&[1.], 1, &[[1, 3, 0, 0], [1, 3, 0, 2]]);
    let mut p = [
        0.5, 0.5, 0., 20., 1., 0., 10., 11., -0.3, -0.7, 0., 1., 0., 0., 0., 0., 1.685,
    ];
    solve(&l, &p);
    for i in 1..=99 {
        p[16] = 1. + 0.137 * i as f64;
        let x = solve(&l, &p)[1];
        assert!(0.7 * x + 3. > 10f64.hypot(p[16]) && x < 400.);
    }
}

#[test]
fn closed_faces_without_strict_interior() {
    let l = layout(&[1.], 2, &[[0, 0, 0, 0]; 2]);
    for (b, r) in [(0., 0.), (2., 1.)] {
        for scale in [1., 3.] {
            let p = [
                0.,
                1.,
                0.,
                1.,
                1.,
                b,
                r,
                INF,
                scale,
                b * scale,
                -INF,
                r * scale,
            ];
            assert_eq!(solve_batch(&l, &p).unwrap().status, [3]);
        }
    }
    let l = layout(&[1.], 0, &[[0, 0, 0, 1]]);
    for row in [[0., 0., 0., 1., 0., 0.], [1., 0., 1., -1., 0., 1.]] {
        let p = [&[0., 1., 0., 1.][..], &row].concat();
        assert_eq!(solve_batch(&l, &p).unwrap().status, [3]);
    }
}

#[test]
fn pinned_terminal_control() {
    let l = layout(&[1.], 2, &[[1, 3, 0, 0]; 2]);
    let p = [0.5, 0.5, 0., INF, 1., 0., 1., 1., 0., 1., -INF, 1.];
    for j in [8, 4, 5, 9, 11] {
        terminal_column(&l, &p, j);
    }
    let b = solve_batch(&l, &p).unwrap();
    let pull = products_batch(&l, &p, &b.state, &b.status, 2, &[0., 1., 0., 0.]).unwrap();
    assert_eq!(pull.product_status, [0]);
    for indices in [&[0, 1][..], &[6, 7], &[2]] {
        let mut seed = [0.; 12];
        for &j in indices {
            seed[j] = 1.;
        }
        let push = products_batch(&l, &p, &b.state, &b.status, 1, &seed).unwrap();
        assert_eq!(push.product_status, [0]);
        let h = 1e-5;
        let eval = |d: f64| {
            let mut q = p;
            for &j in indices {
                q[j] += h * d;
            }
            solve(&l, &q)[1]
        };
        let fd = if indices == [2] {
            (4. * eval(1.) - eval(2.) - 3. * b.y[1]) / (2. * h)
        } else {
            (eval(1.) - eval(-1.)) / (2. * h)
        };
        assert!((push.out[1] - fd).abs() < 2e-9);
        assert!((dot(&pull.out, &seed) - fd).abs() < 2e-9);
    }
    for j in [3, 6, 7, 10] {
        assert_eq!(pull.out[j], 0.);
    }
}

#[test]
fn ambiguous_terminal_control() {
    for extra in [false, true] {
        let mut p = vec![0.5, 0.5, 0., INF, 1., 0., -1., 2., 0., 1., -INF, 1.];
        if extra {
            p.extend([1., 0., -INF, 3.]);
        }
        let m = if extra { 3 } else { 2 };
        let l = layout(&[1.], m, &vec![[1, 3, 0, 0]; m]);
        let b = solve_batch(&l, &p).unwrap();
        assert_eq!(b.status, [0]);
        let mut v = vec![0.; p.len()];
        v[8] = 1.;
        for (mode, seed) in [(1, &v[..]), (2, &[0., 1., 0., 0.][..])] {
            let result = products_batch(&l, &p, &b.state, &b.status, mode, seed).unwrap();
            assert_eq!(result.product_status, [7]);
            assert!(result.out.iter().all(|x| *x == 0.));
        }
    }
}

#[test]
fn pure_terminal_position() {
    for side in [2, 3] {
        let l = layout(&[1.], 1, &[[1, side, 0, 0]]);
        let p = [0.5, 0.5, 0., INF, 0., 1., -INF, 1.];
        let b = solve_batch(&l, &p).unwrap();
        assert_eq!(b.status, [0]);
        let pull = products_batch(&l, &p, &b.state, &b.status, 2, &[0., 1., 0., 0.]).unwrap();
        assert_eq!(pull.product_status, [0]);
        assert_eq!(pull.out[4], 0.);
        terminal_column(&l, &p, 5);
    }
}

#[test]
fn scaled_opposing_planes() {
    for (h, side) in [(3., 0), (0.3, 0), (0.7, 0), (0.6, 1)] {
        let l = layout(&[h], 2, &[[0, side, 0, 0]; 2]);
        for k in 1..=100 {
            let k = k as f64;
            let mut p = [0., 1., 0., 1., 1., 2., 1., INF, k, 2. * k, -INF, k];
            assert_eq!(solve_batch(&l, &p).unwrap().status, [3], "{h} {k}");
            p[11] = k.next_up();
            assert_eq!(solve_batch(&l, &p).unwrap().status, [5], "{h} {k}");
        }
    }
}

#[test]
fn tilted_terminal_ellipses() {
    let l = layout(&[1.], 0, &[[1, 3, 0, 2]]);
    for i in 1..=100 {
        let r = 0.13 + i as f64 / 1000.;
        let p = [0.5, 0.5, 0., INF, 0., 0., r, 1., 0.3, -0.13, 0., 1., -r];
        terminal_column(&l, &p, 6);
    }
}

#[test]
fn tilted_terminal_parabolas() {
    let l = layout(&[1.], 0, &[[1, 3, 0, 2]]);
    let status = |eps, b, cap| {
        let p = [0.5, 0.5, 0., cap, -1., 0., 1., 1., 0., -1., eps, b, 0.];
        solve_batch(&l, &p).unwrap().status[0]
    };
    let mut grid = [0; 8];
    for b in [0.3, 0.7, 1.5, 2., 2.3, 3., 5.] {
        for i in 1..=100 {
            grid[status(i as f64 / 1000., b, 1.) as usize] += 1;
        }
    }
    let mut rand = random_stream();
    let mut sample = [0; 8];
    for _ in 0..3000 {
        sample[status(0.001 + 0.099 * rand(), 0.1 + rand(), 1.) as usize] += 1;
    }
    assert_eq!((grid[0], sample[0]), (700, 3000), "{grid:?} {sample:?}");
    assert_eq!(status(-0.01, 1.5, INF), 4);
    assert_eq!(status(0.01, 1.5, INF), 0);
}

#[test]
fn capped_terminal_parabola() {
    let l = layout(&[1.], 1, &[[1, 3, 0, 0], [1, 3, 0, 2]]);
    for eps in [0., 1e-5, -1e-5, 2e-5, -2e-5, 5e-3, -5e-3, 1e-2, -1e-2] {
        let p = [
            0.5, 0.5, 0., INF, 1., -2., -INF, 3., -1., 0., 1., 1., 0., -1., eps, 2., 0.,
        ];
        terminal_column(&l, &p, 14);
        let mut q = p;
        q[15] += 1e-6;
        let plus = solve(&l, &q)[1];
        q[15] = p[15] - 1e-6;
        let minus = solve(&l, &q)[1];
        let dx = terminal_column(&l, &p, 15);
        let err = ((plus - minus) / 2e-6 - dx).abs();
        println!("eps={eps} error={err}");
        assert!(err < 2e-9);
    }
}

#[test]
fn projected_position_equalities() {
    let l = layout(&[1.], 1, &[[0, 0, 0, 0]]);
    for (b, c, expected) in [(3., 1., 3), (7., 2., 3), (10., 3., 3), (3., 4., 2)] {
        let p = [0., 1., 0., 1., 0., b, c, c];
        assert_eq!(solve_batch(&l, &p).unwrap().status, [expected], "{p:?}");
    }
    let l = layout(&[1.; 2], 1, &[[1, 0, 0, 0]]);
    assert_eq!(
        solve_batch(&l, &[0., 1., 0., 1., 0., 3., 1., 1.])
            .unwrap()
            .status,
        [3]
    );
    for h in [0.3, 1., 3.] {
        let l = layout(&[h], 2, &[[0, 0, 0, 0]; 2]);
        for k in [1., 3., 5., 7.] {
            let p = [0., 1., 0., 1., 0., 3., 1., INF, 0., 3. * k, -INF, k];
            assert_eq!(solve_batch(&l, &p).unwrap().status, [3], "{h} {k}");
        }
    }
}

#[test]
fn shifted_rank_one_cones() {
    let status = |h, a: f64, t, z, shift: f64| {
        let l = layout(&[h], 0, &[[0, 0, 0, 2]]);
        let p = [0., 1., 0., 1., a, 0., t, -a, 0., z, 1., 0., -shift];
        solve_batch(&l, &p).unwrap().status[0]
    };
    let mut counts = [0; 8];
    for i in 0..3000 {
        let h = 0.1 + 3.9 * i as f64 / 2999.;
        counts[status(h, 0., 2., 2., -0.1) as usize] += 1;
    }
    assert_eq!(counts[3], 3000, "{counts:?}");
    for i in 1..=20 {
        assert_eq!(status(1., 0., 2., 2., 0.04 * i as f64), 3);
    }
    assert_eq!(status(1., 0., 2., 2., 0.25), 3);
    assert_eq!(status(1., 1., 1., 1., 0.3), 3);
    assert_eq!(status(1., 0., 2., 2., 10.), 2);
    assert_eq!(status(1., 0., 2.0001, 2., -0.1), 0);
    let l = layout(&[0.3], 0, &[[0, 0, 0, 3]]);
    let r = 2f64.sqrt();
    let p = [
        0., 1., 0., 1., 0., 0., 2., 0., 0., r, 0., 0., r, 1., 0., 0.1,
    ];
    assert_eq!(solve_batch(&l, &p).unwrap().status, [3]);
    let l = layout(&[1.], 0, &[[0, 0, 0, 2]]);
    let p = [0., 1., 0., 1., 0., 0., 5., 4., 0., 2., -3., 0., 4.75];
    assert_eq!(solve_batch(&l, &p).unwrap().status, [3]);
}

#[test]
fn rank_one_boundary() {
    let l = layout(&[1.], 0, &[[0, 0, 0, 2]]);
    for (a, c) in [(0., 2.), (1., 1.)] {
        let p = [0., 1., 0., 1., a, 0., c, -a, 0., c, 1., 0., 0.];
        assert_eq!(solve_batch(&l, &p).unwrap().status, [3]);
    }
}

#[test]
fn feasible_terminal_sample() {
    let l = layout(&[1.], 1, &[[1, 3, 0, 0], [1, 3, 0, 2]]);
    let mut rand = random_stream();
    let mut counts = [0; 8];
    for _ in 0..1000 {
        let r = 0.1 + rand();
        let x = r + 0.1 * rand();
        let u = 2. * rand() - 1.;
        let tilt = 2. * rand() - 1.;
        let slope = 2. * rand() - 1.;
        let p = [
            0.5,
            0.5,
            0.,
            INF,
            1.,
            slope,
            -INF,
            u + slope * x + rand() + 0.01,
            0.,
            0.,
            r,
            1.,
            tilt,
            -u - tilt * x,
            0.,
            1.,
            -x,
        ];
        let b = solve_batch(&l, &p).unwrap();
        counts[b.status[0] as usize] += 1;
    }
    assert_eq!(counts[0], 1000, "{counts:?}");
}

fn random_stream() -> impl FnMut() -> f64 {
    let mut state = 112_u64;
    move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}
