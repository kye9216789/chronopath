use chronopath::{
    barrier::{implicit::*, *},
    grid::{Endpoint::*, Grid},
    physical::*,
};
fn coupled(t: f64) -> Grid {
    let mut g = Grid::new(
        &[0., 0.3, 0.85, 1.5],
        &[Some(0.25 + 0.2 * t), None, None, Some(0.36 - 0.1 * t)],
    )
    .unwrap();
    for i in 0..3 {
        let [a, b, l, r] = if i == 1 {
            [1. + 0.3 * t, 0.2 - 0.4 * t, -1. + 0.7 * t, 1.2 - 0.2 * t]
        } else {
            [1., 0., -1., 1.]
        };
        g.add(
            i,
            if i == 1 { Right } else { Left },
            Row::new(a, b, Bounds::new(l, r).unwrap()).unwrap(),
        )
        .unwrap();
    }
    g
}
fn options() -> Options {
    Options {
        mu: 0.05,
        tolerance: 1e-12,
        ..Options::default()
    }
}
fn direction(l: &Linearization) -> Parameters {
    let mut d = l.zeros();
    d.fixed = vec![0.2, 0., 0., -0.1];
    d.rows[1] = [0.3, -0.4, 0.7, -0.2];
    d
}
fn forward(t: f64) -> Profile {
    let p = coupled(t).barrier(options()).unwrap();
    assert_eq!(p.status, Status::Converged);
    let u =
        p.x.windows(2)
            .zip([0.6, 2. * (0.85 - 0.3), 2. * (1.5 - 0.85)])
            .map(|(x, h)| (x[1] - x[0]) / h)
            .collect();
    Profile {
        x: p.x,
        u,
        seconds: p.seconds,
    }
}
fn flat(p: &Profile) -> impl Iterator<Item = f64> + '_ {
    p.x.iter().chain(&p.u).copied().chain([p.seconds])
}
#[test]
fn forward_check() {
    let g = coupled(0.);
    let l = g.linearize(options()).unwrap();
    let y = l.jvp(&direction(&l)).unwrap();
    for h in [1e-3, 1e-4, 1e-5, 1e-6] {
        let err = flat(&forward(h))
            .zip(flat(&forward(-h)))
            .zip(flat(&y))
            .map(|((a, b), d)| ((a - b) / (2. * h) - d).abs())
            .fold(0., f64::max);
        println!("h={h:e} max={err:e} condition={}", l.condition());
        assert!(err < 2e-6);
    }
}
#[test]
fn scalar_and_domain() {
    let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
    g.add(
        0,
        Right,
        Row::new(0., 1., Bounds::new(-1., 1.).unwrap()).unwrap(),
    )
    .unwrap();
    let l = g.linearize(options()).unwrap();
    let mut d = l.zeros();
    assert_eq!(l.jvp(&d).unwrap().seconds, 0.);
    d.rows[0][3] = 1.;
    let z = l.solution().x[1];
    let mu = l.solution().mu;
    let h = 1.5 * z.powf(-2.5) + mu * (z.powi(-2) + (1. - z).powi(-2) + (1. + z).powi(-2));
    let exact = mu / (1. - z).powi(2) / h;
    let y = l.jvp(&d).unwrap();
    println!("analytic error {}", (y.x[1] - exact).abs());
    assert!((y.x[1] - exact).abs() < 1e-14);
    assert!((y.seconds + exact * z.powf(-1.5)).abs() < 1e-14);
    d.fixed[0] = 1.;
    assert!(l.jvp(&d).is_err());
    d.fixed[0] = 0.;
    d.rows[0][2] = f64::NAN;
    assert!(l.jvp(&d).is_err());
    d.rows.clear();
    assert!(l.jvp(&d).is_err());
    assert!(matches!(
        g.linearize(Options {
            max_iterations: 0,
            ..options()
        }),
        Err(Error::NotConverged(Status::IterationLimit))
    ));
}

fn dot(p: &Profile, q: &Profile) -> f64 {
    flat(p).zip(flat(q)).map(|(x, y)| x * y).sum()
}
fn contract(d: &Parameters, g: &Parameters) -> f64 {
    d.fixed
        .iter()
        .chain(d.rows.iter().flatten())
        .zip(g.fixed.iter().chain(g.rows.iter().flatten()))
        .map(|(x, y)| x * y)
        .sum()
}
#[test]
fn loss_and_transpose() {
    let grid = coupled(0.);
    let l = grid.linearize(options()).unwrap();
    let d = direction(&l);
    let j = l.jvp(&d).unwrap();
    let mut w = Profile {
        x: vec![0.3, -0.1, 0.9, -0.6],
        u: vec![-0.5, 1.2, 0.3],
        seconds: 1.4,
    };
    for k in 0..9 {
        let a = contract(&d, &l.vjp(&w).unwrap());
        let h = 1e-5;
        let b = (dot(&forward(h), &w) - dot(&forward(-h), &w)) / (2. * h);
        println!(
            "loss {k} diff {:e} transpose {:e}",
            (a - b).abs(),
            (a - dot(&j, &w)).abs()
        );
        assert!((a - b).abs() < 1e-9);
        assert!((a - dot(&j, &w)).abs() < 1e-14);
        w.x.fill(0.);
        w.u.fill(0.);
        w.seconds = 0.;
        if k < 4 {
            w.x[k] = 1.;
        } else if k < 7 {
            w.u[k - 4] = 1.;
        } else {
            w.seconds = 1.;
        }
    }
    w.seconds = f64::INFINITY;
    assert!(l.vjp(&w).is_err());
    w.seconds = 0.;
    w.u.pop();
    assert!(l.vjp(&w).is_err());
}
#[test]
fn direct_fixed_only() {
    let g = Grid::new(&[0., 1.], &[Some(1.), Some(4.)]).unwrap();
    let l = g.linearize(options()).unwrap();
    let w = Profile {
        x: vec![3., 4.],
        u: vec![2.],
        seconds: 9.,
    };
    let v = l.vjp(&w).unwrap();
    assert_eq!(v.fixed, [1., 4.5]);
}

fn band(p: f64, scale: f64) -> Grid {
    let s = scale.sqrt();
    let mut g = Grid::new(&[0., 0.5 * s, s], &[Some(0.), None, Some(0.)]).unwrap();
    for hi in [1., p] {
        g.add(
            0,
            Right,
            Row::new(0., 1., Bounds::new(-scale, hi * scale).unwrap()).unwrap(),
        )
        .unwrap();
    }
    g
}
#[test]
fn switch_and_scale() {
    for scale in [1., 1e-40, 1e40] {
        for p in [0.95, 1f64.next_down(), 1., 1f64.next_up(), 1.05] {
            let g = band(p, scale);
            let l = g.linearize(Options::default()).unwrap();
            let mut d = l.zeros();
            d.rows[1][3] = scale;
            let y = l.jvp(&d).unwrap();
            let z = l.solution().x[1] / scale;
            let h = 1.5 * z.powf(-2.5)
                + 0.001
                    * (z.powi(-2) + 2. * (1. + z).powi(-2) + (1. - z).powi(-2) + (p - z).powi(-2));
            let exact = 0.001 / (p - z).powi(2) / h;
            let err = (y.x[1] / scale - exact).abs();
            println!("switch {p} {scale:e} dx {} err {err:e}", y.x[1] / scale);
            assert!(err < 1e-11);
            if p < 0.99 {
                assert!(exact > 0.99)
            } else if p > 1.01 {
                assert!(exact < 0.01)
            } else {
                assert!((exact - 0.5).abs() < 0.005)
            }
            if p == 1. {
                d.rows.swap(0, 1);
                assert_eq!(y.x, l.jvp(&d).unwrap().x);
            }
        }
    }
}
#[test]
fn budget_is_not_stationarity() {
    use chronopath::budget::Budget;
    let g = band(1., 1.);
    for (iterations, expected) in [(0, Status::IterationLimit), (100, Status::Stalled)] {
        let op = Options {
            max_iterations: iterations,
            tolerance: 1e-30,
            ..Options::default()
        };
        let p = g.barrier(op).unwrap();
        assert_eq!(p.status, expected);
        assert!(matches!(g.assess(&p, 100.), Budget::Met(_)));
        assert!(matches!(g.linearize(op),Err(Error::NotConverged(s)) if s==expected));
    }
    let mut g = band(1., 1.);
    g.add(
        0,
        Left,
        Row::new(0., 1., Bounds::new(0., 1.).unwrap()).unwrap(),
    )
    .unwrap();
    assert!(matches!(g.linearize(options()), Err(Error::Domain)));
}
#[test]
fn thin_and_ill_conditioned() {
    let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
    g.add(
        0,
        Right,
        Row::new(0., 1., Bounds::new(1., 1f64.next_up().next_up()).unwrap()).unwrap(),
    )
    .unwrap();
    let l = g.linearize(Options::default()).unwrap();
    let mut d = l.zeros();
    d.rows[0][3] = 1.;
    assert!((l.jvp(&d).unwrap().x[1] - 0.5).abs() < 1e-12);
    let mut g = Grid::new(&[0., 0.5, 1., 1.5], &[Some(0.), None, None, Some(0.)]).unwrap();
    for (i, w) in [1., 1e-7, 1.].into_iter().enumerate() {
        g.add(
            i,
            Left,
            Row::new(1., 0., Bounds::new(-w, w).unwrap()).unwrap(),
        )
        .unwrap();
    }
    assert!(matches!(
        g.linearize(options()),
        Err(Error::Forward(Failure::IllConditioned))
    ));
}

#[test]
fn owned_products_outlive_solution() {
    let linear = coupled(0.).prepare(options()).unwrap().linearize().unwrap();
    let seed = direction(&linear);
    let expected = coupled(0.)
        .linearize(options())
        .unwrap()
        .jvp(&seed)
        .unwrap();
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let actual = linear.jvp(&seed).unwrap();
                assert!(
                    flat(&actual)
                        .map(f64::to_bits)
                        .eq(flat(&expected).map(f64::to_bits))
                );
            });
        }
    });
    let loose = coupled(0.)
        .prepare(Options {
            tolerance: 0.2,
            ..options()
        })
        .unwrap();
    assert_eq!(loose.solution().status, Status::Converged);
    assert!(matches!(
        loose.linearize(),
        Err(Error::InsufficientAccuracy)
    ));
}
