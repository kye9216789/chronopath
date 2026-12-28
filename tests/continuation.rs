use chronopath::{
    barrier::{Failure, Options, Status, implicit::Error},
    budget::Budget,
    grid::{Endpoint, Grid},
    physical::{Bounds, Joint, rows},
};

fn path(n: usize, include_fixed_velocity: bool) -> Grid {
    let nodes: Vec<_> = (0..=n).map(|i| i as f64 / n as f64).collect();
    let mut fixed = vec![None; n + 1];
    fixed[0] = Some(0.);
    fixed[n] = Some(0.);
    let mut grid = Grid::new(&nodes, &fixed).unwrap();
    for (i, &s) in nodes[..n].iter().enumerate() {
        let joint = Joint {
            tangent: 0.7 + 0.3 * (3.1 * s).sin(),
            curvature: 0.93 * (3.1 * s).cos(),
            velocity: Bounds::new(-1.3, 1.3).unwrap(),
            acceleration: Bounds::new(-2.1, 2.1).unwrap(),
        };
        for row in rows(&[joint], &[]).unwrap() {
            if include_fixed_velocity || i > 0 || row.a != 0. {
                grid.add(i, Endpoint::Left, row).unwrap();
            }
        }
    }
    grid
}

#[test]
fn small_mu_preserves_time_and_reduces_stationarity_error() {
    let grid = path(200, true);
    let mut previous = f64::INFINITY;
    for (mu, residual_limit) in [
        (1e-2, 1e-9),
        (1e-6, 1e-9),
        (1e-8, 1e-9),
        (1e-9, 9e-9),
        (1e-10, 1e-7),
    ] {
        let p = grid
            .barrier(Options {
                mu,
                ..Options::default()
            })
            .unwrap();
        assert_eq!(p.mu, mu);
        assert!(p.seconds < previous);
        assert!(p.min_slack.unwrap() > 0.);
        assert!(p.scaled_residual < residual_limit);
        assert_eq!(
            p.status == Status::Converged,
            p.scaled_residual <= Options::default().tolerance
        );
        previous = p.seconds;
    }
    assert!((previous - 1.3067178542714).abs() < 1e-5);
    let (p, budget) = grid.barrier_budget(4e-7, 100).unwrap();
    assert!(matches!(budget,Budget::Met(g) if g.total <= 4e-7));
    assert!(matches!(grid.assess(&p,1e-7),Budget::BoundExceeded(g) if g.total > 1e-7));
}

#[test]
fn continuation_limit_returns_best_time_with_target_diagnostics() {
    let grid = path(50, true);
    let mut previous = f64::INFINITY;
    for max_iterations in 0..20 {
        let p = grid
            .barrier(Options {
                mu: 1e-10,
                max_iterations,
                ..Options::default()
            })
            .unwrap();
        assert_eq!(p.status, Status::IterationLimit);
        assert_eq!(p.iterations, max_iterations);
        assert!(p.seconds <= previous);
        assert_eq!(p.mu, 1e-10);
        assert!(p.scaled_residual > 0.05);
        assert!(p.min_slack.unwrap() > 0.);
        previous = p.seconds;
    }
}

#[test]
fn derivative_tolerance_is_explicit_and_preserves_domain_checks() {
    let options = Options {
        tolerance: 1e-6,
        ..Options::default()
    };
    let grid = path(50, false);
    let solved = grid.clone().prepare(options).unwrap();
    assert_eq!(solved.solution().status, Status::Converged);
    assert!(matches!(
        solved.linearize(),
        Err(Error::InsufficientAccuracy)
    ));
    assert!(matches!(
        grid.linearize(options),
        Err(Error::InsufficientAccuracy)
    ));
    solved.linearize_with_tolerance(options.tolerance).unwrap();
    grid.linearize_with_tolerance(options, options.tolerance)
        .unwrap();
    let residual = solved.solution().scaled_residual;
    solved.linearize_with_tolerance(residual).unwrap();
    assert!(matches!(
        solved.linearize_with_tolerance(residual.next_down()),
        Err(Error::InsufficientAccuracy)
    ));
    for invalid in [0., -1., 1., f64::NAN, f64::INFINITY] {
        assert!(matches!(
            solved.linearize_with_tolerance(invalid),
            Err(Error::Forward(Failure::InvalidOptions))
        ));
    }
    assert!(matches!(
        path(50, true).linearize_with_tolerance(options, options.tolerance),
        Err(Error::Domain)
    ));
    let limited = grid
        .prepare(Options {
            max_iterations: 0,
            ..options
        })
        .unwrap();
    assert!(matches!(
        limited.linearize_with_tolerance(0.99),
        Err(Error::NotConverged(Status::IterationLimit))
    ));
}
