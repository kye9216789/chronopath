use chronopath::{
    barrier::*,
    budget::Budget,
    grid::{Endpoint::Left, Grid},
    physical::*,
};
fn model() -> Grid {
    let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
    for i in 0..2 {
        g.add(
            i,
            Left,
            Row::new(1., 0., Bounds::new(-1., 1.).unwrap()).unwrap(),
        )
        .unwrap();
    }
    g
}
#[test]
fn same_point_bounds() {
    let g = model();
    for max_iterations in [0, 1, 2, 5, 50] {
        let (p, b) = g.barrier_budget(0.001, max_iterations).unwrap();
        let gap = match b {
            Budget::BoundExceeded(v) => v,
            Budget::Met(v) => v,
            _ => panic!(),
        };
        println!(
            "{} {} {} {} {} {}",
            p.iterations,
            p.seconds - 2.,
            gap.barrier,
            gap.finite_iteration,
            gap.roundoff,
            gap.total
        );
        assert!(p.seconds - 2. <= gap.total);
        if max_iterations == 0 {
            assert!(p.seconds - 2. > gap.barrier);
            assert!(matches!(b, Budget::BoundExceeded(_)));
        }
        if max_iterations == 50 {
            assert!(matches!(b, Budget::Met(_)));
        }
    }
}
#[test]
fn stale_and_unverified() {
    let g = model();
    let mut p = g.barrier(Options::default()).unwrap();
    p.x[1] = 0.25;
    p.seconds = 4.;
    p.residual_inf = 0.;
    let Budget::BoundExceeded(b) = g.assess(&p, 0.01) else {
        panic!()
    };
    assert!(b.total >= 2.);
    p.x[1] = 1.;
    assert!(matches!(g.assess(&p, 1.), Budget::Unverified));
    p.x[1] = f64::NAN;
    assert!(matches!(g.assess(&p, 1.), Budget::Unverified));
    assert!(g.barrier_budget(-1., 100).is_err());
}

#[test]
fn fine_grid_continuation_reaches_requested_mu() {
    let n = 512;
    let nodes: Vec<_> = (0..=n).map(|i| i as f64 / n as f64).collect();
    let mut fixed = vec![None; n + 1];
    fixed[0] = Some(0.);
    fixed[n] = Some(0.);
    let mut grid = Grid::new(&nodes, &fixed).unwrap();
    let row = Row::new(1., 0., Bounds::new(-1., 1.).unwrap()).unwrap();
    for i in 0..n {
        grid.add(i, Left, row).unwrap();
    }
    let options = Options {
        mu: 1e-6,
        ..Options::default()
    };
    let solution = grid.barrier(options).unwrap();
    assert_eq!(solution.status, Status::Converged);
    assert_eq!(solution.mu, options.mu);
    assert!(solution.scaled_residual <= options.tolerance);
    assert!(solution.seconds > 2. && solution.seconds - 2. < 0.001);
    let (p, b) = grid.barrier_budget(0.04, 100).unwrap();
    let Budget::Met(gap) = b else { panic!() };
    assert_eq!(p.mu, 0.02 / (3 * n - 1) as f64);
    assert!(p.seconds - 2. <= gap.total && gap.total <= 0.04);
}

#[test]
fn inflated_curvature_overflow_retries_requested_barrier() {
    use chronopath::barrier::implicit::Parameters;

    let span = 2f64.powi(-506);
    let hi = 2f64.powi(-10);
    let mu = 2f64.powi(-20);
    let mut grid = Grid::new(&[0., span, 2. * span], &[Some(0.), None, Some(0.)]).unwrap();
    for i in 0..2 {
        grid.add(
            i,
            Left,
            Row::new(1., 0., Bounds::new(-hi, hi).unwrap()).unwrap(),
        )
        .unwrap();
    }
    let options = Options {
        mu,
        ..Options::default()
    };
    let linear = grid.linearize(options).unwrap();
    let p = linear.solution();
    assert_eq!(p.mu, mu);
    assert!(p.scaled_residual <= options.tolerance);
    let (budgeted, audit) = grid.barrier_budget(10. * mu, 100).unwrap();
    assert!(matches!(audit, Budget::Met(_)));
    assert_eq!(p.x, budgeted.x);
    let d = Parameters {
        fixed: vec![0.; 3],
        rows: vec![[0., 0., 0., 1.], [0.; 4]],
    };
    let j = linear.jvp(&d).unwrap();
    assert!(j.x[1] > 0. && j.x[1].is_finite());
    assert!((j.u[0] - j.x[1] / (2. * span)).abs() < 1e-14);
    assert!(matches!(
        grid.barrier(Options {
            mu: 0.02,
            ..options
        }),
        Err(Failure::Numerical)
    ));
}
