use chronopath::{
    barrier::{Failure, Options, QuadraticCost, Status, implicit::Error},
    budget::Budget,
    grid::{Endpoint, Grid},
    interior::PhaseFailure,
    physical::{Bounds, Joint, Row, rows},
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
    assert!(previous <= 1.306718);
    for target in [4e-7, 4.5e-7] {
        let (p, budget) = grid.barrier_budget(target, 100).unwrap();
        assert!(matches!(budget,Budget::Met(g) if g.total <= target));
        assert!(matches!(grid.assess(&p,1e-7),Budget::BoundExceeded(g) if g.total > 1e-7));
    }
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

fn bounded_grid(n: usize, spacing: f64, middle_stop: bool) -> Grid {
    let nodes: Vec<_> = (0..=n).map(|i| i as f64 * spacing).collect();
    let mut fixed = vec![None; n + 1];
    fixed[0] = Some(0.);
    fixed[n] = Some(0.);
    if middle_stop {
        fixed[n / 2] = Some(0.);
    }
    Grid::new(&nodes, &fixed).unwrap()
}

fn symmetric_row(a: f64, b: f64, width: f64) -> Row {
    Row::new(a, b, Bounds::new(-width, width).unwrap()).unwrap()
}

#[test]
fn narrow_acceleration_bounds_preserve_quadratic_convergence() {
    for (n, width, time_weight, weight) in [(5, 1e-3, 0.5, 1.), (200, 1e-7, 0., 1e6)] {
        let mut grid = bounded_grid(n, 0.5, false);
        for i in 0..n {
            let limit = if i == 0 || i + 1 == n { 1. } else { width };
            grid.add(i, Endpoint::Left, symmetric_row(1., 0., limit))
                .unwrap();
        }
        let cost = QuadraticCost {
            time_weight,
            stages: vec![[weight, 0.25, 2., 0., -0.4]; n],
        };
        let options = Options {
            mu: 1e-8,
            ..Options::default()
        };
        let solved = grid.prepare_with_cost(options, Some(cost)).unwrap();
        let p = solved.solution();
        assert_eq!(p.status, Status::Converged);
        assert!(p.scaled_residual <= options.tolerance);
        assert!(p.min_slack.unwrap() > 0.);
    }
}

#[test]
fn independent_speed_bounds_meet_short_iteration_budgets() {
    for (n, exponent, target) in [
        (2, -12, 1e-11),
        (5, -12, 1e-8),
        (200, -12, 1e-8),
        (200, 0, 1e-5),
    ] {
        let mut grid = bounded_grid(n, 2f64.powi(exponent), n == 200);
        for i in 1..n {
            if n != 200 || i != n / 2 {
                grid.add(i - 1, Endpoint::Right, symmetric_row(0., 1., 1.))
                    .unwrap();
            }
        }
        let (p, budget) = grid.barrier_budget(target, 30).unwrap();
        assert!(p.iterations <= 30);
        assert!(
            matches!(budget,Budget::Met(g) if g.total<=target),
            "{n} {exponent} {budget:?}"
        );
    }
}

#[test]
fn derivative_tolerance_precedes_forward_and_status_errors() {
    let options = Options::default();
    let fixed = Grid::new(&[0., 1.], &[Some(1.), Some(1.)]).unwrap();
    let saved = fixed.clone().prepare(options).unwrap();
    assert_eq!(saved.solution().scaled_residual, 0.);
    saved.linearize_with_tolerance(f64::MIN_POSITIVE).unwrap();
    fixed
        .linearize_with_tolerance(options, f64::MIN_POSITIVE)
        .unwrap();
    let unbounded = Grid::new(&[0., 1.], &[Some(1.), None]).unwrap();
    assert_eq!(unbounded.barrier(options).unwrap_err(), Failure::Unbounded);
    let mut infeasible = unbounded.clone();
    infeasible
        .add(0, Endpoint::Left, symmetric_row(0., 1., 0.5))
        .unwrap();
    assert_eq!(
        infeasible.barrier(options).unwrap_err(),
        Failure::Phase(PhaseFailure::Infeasible)
    );
    let limited = path(5, false)
        .prepare(Options {
            max_iterations: 0,
            ..options
        })
        .unwrap();
    assert_eq!(limited.solution().status, Status::IterationLimit);
    for invalid in [
        f64::from_bits(1),
        f64::MIN_POSITIVE.next_down(),
        f64::MIN_POSITIVE / 2.,
        0.,
        -1.,
        1.,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        for grid in [&fixed, &unbounded, &infeasible] {
            assert_eq!(
                grid.linearize_with_tolerance(options, invalid).err(),
                Some(Error::Forward(Failure::InvalidOptions))
            );
        }
        for solved in [&saved, &limited] {
            assert_eq!(
                solved.linearize_with_tolerance(invalid).err(),
                Some(Error::Forward(Failure::InvalidOptions))
            );
        }
    }
}

#[test]
fn target_stall_preserves_the_centered_quadratic_iterate() {
    let spacing = 2f64.powi(32);
    let mut grid = bounded_grid(5, spacing, false);
    for i in 1..5 {
        grid.add(i - 1, Endpoint::Right, symmetric_row(0., 1., 1.))
            .unwrap();
    }
    let cost = QuadraticCost {
        time_weight: 0.01,
        stages: vec![[0.5 * spacing * spacing, 0.125 * spacing, 2., 0., -0.4]; 5],
    };
    let options = Options {
        mu: 1e-6,
        max_iterations: 30,
        ..Options::default()
    };
    let solved = grid.prepare_with_cost(options, Some(cost)).unwrap();
    let p = solved.solution();
    assert!(p.scaled_residual < 0.05);
    assert!(p.seconds <= (7. * spacing) * (1. + 1e-12));
}

fn four_stage_grid(spacing: f64, widths: [f64; 4]) -> Grid {
    let nodes = [0., 1., 2., 3., 4.].map(|i| i * spacing);
    let mut grid = Grid::new(&nodes, &[Some(1.), None, None, None, Some(1.)]).unwrap();
    for (i, width) in widths.into_iter().enumerate() {
        grid.add(i, Endpoint::Left, symmetric_row(2. * spacing, 0., width))
            .unwrap();
    }
    grid
}

#[test]
fn coupled_minimum_time_recovers_at_intermediate_mu() {
    let grid = four_stage_grid(0.5, [1., 0.4, 1e-5, 1.2]);
    let target = 4.4e-8;
    let (p, budget) = grid.barrier_budget(target, 100).unwrap();
    assert!(matches!(budget, Budget::Met(g) if g.total <= target));
    assert!(p.iterations <= 100);
    for tolerance in [1e-8, 1e-7] {
        let p = grid
            .barrier(Options {
                mu: 2e-9,
                tolerance,
                ..Options::default()
            })
            .unwrap();
        assert_eq!(p.status, Status::Converged);
        assert!(p.scaled_residual <= tolerance);
        assert!(p.max_condition <= 2f64.powi(26));
    }
}

#[test]
fn quadratic_warm_failure_preserves_direct_target_convergence() {
    let grid = four_stage_grid(16., [1., 6e-8, 6e-8, 1.2]);
    let cost = QuadraticCost {
        time_weight: 0.5,
        stages: vec![[1., 0.25, 2., 0., -0.4]; 4],
    };
    let options = Options {
        mu: 1e-9,
        ..Options::default()
    };
    let solved = grid.prepare_with_cost(options, Some(cost)).unwrap();
    let p = solved.solution();
    assert_eq!(p.status, Status::Converged);
    assert!(p.scaled_residual <= options.tolerance);
    assert!(p.min_slack.unwrap() > 0.);
    assert!(p.max_condition <= 2f64.powi(26));
}
