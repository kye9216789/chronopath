use chronopath::{
    Error,
    grid::{Endpoint::Left, Grid},
    physical::{Bounds, Row},
};
fn row(a: f64, b: f64, lo: f64, hi: f64) -> Row {
    Row::new(a, b, Bounds::new(lo, hi).unwrap()).unwrap()
}

#[test]
fn cancellation_at_zero() {
    let mut g = Grid::new(&[0., 0.1, 1.1], &[None, None, Some(0.)]).unwrap();
    g.add(0, Left, row(1., -0.7, -100., 0.)).unwrap();
    g.add(1, Left, row(1., 0., -100., 100.)).unwrap();
    let p = g.solve(1.).unwrap();
    assert!((p.x[1] - 1.14).abs() < 3e-16);
    assert!((p.u[0] - 0.7).abs() < 1e-15);
}
#[test]
fn fine_profiles() {
    for (n, a) in [(3, 1.7), (2000, 1.7), (5000, 1.)] {
        let s = if n == 3 {
            vec![0., 0.4999, 0.5, 1.]
        } else {
            (0..=n).map(|i| i as f64 / n as f64).collect()
        };
        let mut fixed = vec![None; n + 1];
        fixed[n] = Some(0.);
        let mut g = Grid::new(&s, &fixed).unwrap();
        for i in 0..n {
            g.add(i, Left, row(0., 1., 0., 4.)).unwrap();
            g.add(i, Left, row(1., 0., -a, a)).unwrap();
        }
        let p = g.solve(0.).unwrap();
        let mut err = 0f64;
        for (i, &u) in p.u.iter().enumerate() {
            assert_eq!(u, (p.x[i + 1] - p.x[i]) / (2. * (s[i + 1] - s[i])));
            assert!((p.x[i] - 2. * a * s[i].min(1. - s[i])).abs() < 1e-12);
            err = err.max(u.abs() - a);
        }
        println!("n={n} violation={err:e}");
        assert!(err < 3e-12);
    }
}
#[test]
fn tight_rows() {
    for scale in [0.3, 0.5] {
        let mut g = Grid::new(&[0., 0.3], &[None, Some(1.)]).unwrap();
        g.add(0, Left, row(0.7, 0.3, -10., 1.)).unwrap();
        g.add(0, Left, row(0.7 * scale, 0.3 * scale, scale, 3.))
            .unwrap();
        let k = g.controllable().unwrap()[0];
        assert!((k.lo - 5. / 26.).abs() < 2e-16 && (k.hi - 5. / 26.).abs() < 2e-16);
        if scale == 0.3 {
            assert!(k.hi > k.lo)
        } else {
            assert_eq!(k.lo, k.hi)
        }
        g.add(0, Left, row(0.7, 0.3, 1., 1.)).unwrap();
        g.add(0, Left, row(0.7 * scale, 0.3 * scale, scale, scale))
            .unwrap();
        if scale == 0.3 {
            assert_eq!(g.controllable().unwrap_err(), Error::Infeasible)
        } else {
            assert_eq!(g.controllable().unwrap()[0].lo, k.lo)
        }
    }
}
#[test]
fn crossing_and_conflicting() {
    // u+x <= 2 and u+(1+eps)x >= 2+2eps imply x>=2.
    let mut g = Grid::new(&[0., 0.25, 1.], &[None, None, Some(1.)]).unwrap();
    g.add(0, Left, row(1., 1., -10., 2.)).unwrap();
    g.add(0, Left, row(1., 1f64.next_up(), 2f64.next_up(), 10.))
        .unwrap();
    g.add(0, Left, row(0., 1., 0., 3.)).unwrap();
    assert_eq!(g.controllable().unwrap()[0].lo, 2.);
    assert_eq!(g.solve(1.).unwrap_err(), Error::Infeasible);
    g.add(0, Left, row(1., 1., 2f64.next_up(), 4.)).unwrap();
    assert_eq!(g.controllable().unwrap_err(), Error::Infeasible);
}
#[test]
fn tiny_step_representation() {
    for (h, b) in [(1e-15, 0.04), (1e-12, 4.)] {
        let mut g = Grid::new(&[0., h], &[None, Some(100.)]).unwrap();
        g.add(0, Left, row(1., b, -1., 1.)).unwrap();
        let k = g.controllable().unwrap()[0];
        if h == 1e-15 {
            assert_eq!(k.lo, 100.);
            assert_eq!(k.hi, 100f64.next_up());
            assert_eq!(g.solve(k.lo).unwrap_err(), Error::Numerical);
            assert_eq!(g.solve(k.hi).unwrap_err(), Error::Numerical);
        } else {
            assert_eq!(g.solve(k.lo).unwrap_err(), Error::Numerical);
            let p = g.solve(k.lo.next_up()).unwrap();
            assert!((p.u[0] + b * p.x[0]).abs() <= 1.);
        }
    }
}

#[test]
fn no_hidden_slack_at_fixed_pair() {
    let mut g = Grid::new(&[0., 0.5], &[Some(1.), Some(2.)]).unwrap();
    // Mathematical value 1 + 2^-54 rounds to 1, but is strictly above the bound.
    assert_eq!(
        g.add(0, Left, row(1., 2f64.powi(-54), 0., 1.)),
        Err(Error::Infeasible)
    );
}
