use chronopath::{
    grid::ReachGrid,
    reachability::{Interval, Status},
};
fn point(x: f64) -> Interval {
    Interval::new(x, x).unwrap()
}
#[test]
fn cancellation_at_zero() {
    let mut g = ReachGrid::new(&[0., 0.1, 1.1]).unwrap();
    g.add(0, 1., -0.7, -100., 0.).unwrap();
    g.add(1, 1., 0., -100., 100.).unwrap();
    let p = g.reachability(point(1.), point(0.)).unwrap();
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
        let mut g = ReachGrid::new(&s).unwrap();
        for i in 0..n {
            g.add(i, 0., 1., 0., 4.).unwrap();
            g.add(i, 1., 0., -a, a).unwrap();
        }
        let p = g.reachability(point(0.), point(0.)).unwrap();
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
        let mut g = ReachGrid::new(&[0., 0.3]).unwrap();
        g.add(0, 0.7, 0.3, -10., 1.).unwrap();
        g.add(0, 0.7 * scale, 0.3 * scale, scale, 3.).unwrap();
        let k = g.reachability(point(0.), point(1.)).unwrap().controllable[0].unwrap();
        assert!((k.lo - 5. / 26.).abs() < 2e-16 && (k.hi - 5. / 26.).abs() < 2e-16);
        if scale == 0.3 {
            assert!(k.hi > k.lo)
        } else {
            assert_eq!(k.lo, k.hi)
        }
        g.add(0, 0.7, 0.3, 1., 1.).unwrap();
        g.add(0, 0.7 * scale, 0.3 * scale, scale, scale).unwrap();
        if scale == 0.3 {
            assert!(g.reachability(point(0.), point(1.)).unwrap().controllable[0].is_none())
        } else {
            assert_eq!(
                g.reachability(point(0.), point(1.)).unwrap().controllable[0]
                    .unwrap()
                    .lo,
                k.lo
            )
        }
    }
}
#[test]
fn crossing_and_conflicting() {
    let mut g = ReachGrid::new(&[0., 0.25, 1.]).unwrap();
    g.add(0, 1., 1., -10., 2.).unwrap();
    g.add(0, 1., 1f64.next_up(), 2f64.next_up(), 10.).unwrap();
    g.add(0, 0., 1., 0., 3.).unwrap();
    assert_eq!(
        g.reachability(point(0.), point(1.)).unwrap().controllable[0]
            .unwrap()
            .lo,
        2.
    );
    assert_eq!(
        g.reachability(point(1.), point(1.)).unwrap().status,
        Status::Infeasible
    );
    g.add(0, 1., 1., 2f64.next_up(), 4.).unwrap();
    let range = g.reachability(point(0.), point(1.)).unwrap().controllable[0].unwrap();
    assert!(range.lo >= 2. && range.hi <= 3.);
    g.add(0, 1., 1., 2.000001, 4.).unwrap();
    assert!(g.reachability(point(0.), point(1.)).unwrap().controllable[0].is_none());
}
#[test]
fn tiny_step_representation() {
    for (h, b) in [(1e-15, 0.04), (1e-12, 4.)] {
        let mut g = ReachGrid::new(&[0., h]).unwrap();
        g.add(0, 1., b, -1., 1.).unwrap();
        let k = g.reachability(point(0.), point(100.)).unwrap().controllable[0].unwrap();
        let center = 100. / (1. - 2. * h * b);
        assert!(
            (k.lo - center).abs() <= 2.1 * h + 3e-14 && (k.hi - center).abs() <= 2.1 * h + 3e-14
        );
        for x in [k.lo, k.hi, center] {
            let p = g.reachability(point(x), point(100.)).unwrap();
            if h == 1e-15 {
                assert_eq!(p.status, Status::UnresolvedPredicate);
            } else if p.status == Status::Ok {
                assert!((p.u[0] + b * x).abs() <= 1. + 1e-9);
            } else {
                assert_ne!(x, center);
                assert_eq!(p.status, Status::UnresolvedPredicate);
            }
        }
    }
}

#[test]
fn no_hidden_slack_at_fixed_pair() {
    let mut g = ReachGrid::new(&[0., 0.5]).unwrap();

    g.add(0, 1., 2f64.powi(-54), 0., 1.).unwrap();
    assert_eq!(
        g.reachability(point(1.), point(2.)).unwrap().status,
        Status::Ok
    );
}

#[test]
fn multi_joint_projection_matches_integer_vertex_lp() {
    let mut seed = 34u64;
    let mut draw = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) % 17) as i64 - 8
    };
    for k in [18, 21, 32, 64] {
        for case in 0..24 {
            let mut grid = ReachGrid::new(&[0., 0.5, 1.]).unwrap();
            grid.add(1, 0., 1., 0., 4.).unwrap();
            let mut planes = vec![(-1, 0, 0), (0, -1, 0), (0, 1, 4)];
            for j in 0..k {
                let (a, b, l, h) = match j {
                    0 => (1, 0, 0, 5),
                    1 if case % 4 == 0 => (1, 1, 10, 11),
                    _ => {
                        let (a, b) = (draw(), draw());
                        let mid = a + 2 * b;
                        (a, b, mid - draw().abs(), mid + draw().abs())
                    }
                };
                grid.add(0, b as f64, (a + b) as f64, l as f64, h as f64)
                    .unwrap();
                planes.extend([(a, b, h), (-a, -b, -l)]);
            }
            let mut vertices = Vec::new();
            for (j, &(a, b, h)) in planes.iter().enumerate() {
                for &(c, d, t) in &planes[..j] {
                    let det = a * d - b * c;
                    if det == 0 {
                        continue;
                    }
                    let x = (d * h - b * t) * det.signum();
                    let y = (a * t - c * h) * det.signum();
                    if planes
                        .iter()
                        .all(|&(u, v, w)| u * x + v * y <= w * det.abs())
                    {
                        vertices.push(x as f64 / det.abs() as f64);
                    }
                }
            }
            if vertices.is_empty() {
                assert!(
                    grid.reachability(point(0.), point(0.))
                        .unwrap()
                        .controllable[0]
                        .is_none()
                );
            } else {
                let interval = grid
                    .reachability(point(0.), point(0.))
                    .unwrap()
                    .controllable[0]
                    .unwrap();
                assert!(
                    (interval.lo - vertices.iter().copied().reduce(f64::min).unwrap()).abs()
                        < 1e-12
                );
                assert!(
                    (interval.hi - vertices.iter().copied().reduce(f64::max).unwrap()).abs()
                        < 1e-12
                );
            }
        }
    }
}
