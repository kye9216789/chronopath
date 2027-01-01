use super::*;

const FULL: Budget = Budget {
    max_cells: 64,
    max_splits: 8,
    max_depth: 4,
};
const COARSE: Budget = Budget {
    max_splits: 0,
    ..FULL
};
const LIMIT: Limits = Limits {
    span: [0., 1.],
    position: [-20., 20.],
    velocity: [-10., 10.],
    acceleration: [-12., 12.],
};

fn fixed(x: f64) -> Interval {
    Interval::new(x, x).unwrap()
}

fn joint(coefficients: &[f64]) -> Joint {
    Joint {
        pieces: vec![Piece {
            span: [0., 1.],
            origin: 0.,
            coefficients: coefficients.to_vec(),
        }],
        limits: vec![LIMIT],
    }
}

fn run(j: Joint, budget: Budget) -> Result<Candidate> {
    generate(&[0., 1.], &[j], fixed(1.), fixed(1.), budget)
}

#[test]
fn refine_velocity_lp_without_adding_clock_nodes() {
    let mut j = joint(&[0., 0., 2., -4. / 3.]);
    j.limits[0].velocity = [-1.1, 1.1];
    assert!(matches!(
        run(j.clone(), COARSE),
        Err(Failure::Inconclusive {
            lp_status: Some(_),
            ..
        })
    ));
    let c = run(j, FULL).unwrap();
    assert_eq!(c.x, [1., 1.]);
    assert_eq!(c.solver_u, [0.]);
    assert_eq!((c.splits, c.cells), (1, 2));
    assert_eq!(c.max_lp_excess, 0.);
}

#[test]
fn position_subdivision_and_strict_caps() {
    let mut j = joint(&[0., 6., -6.]);
    j.limits[0].position = [-0.01, 1.6];
    for b in [
        COARSE,
        Budget {
            max_depth: 0,
            ..FULL
        },
        Budget {
            max_cells: 1,
            ..FULL
        },
    ] {
        assert!(matches!(
            run(j.clone(), b),
            Err(Failure::Inconclusive {
                splits: 0,
                lp_status: None,
                ..
            })
        ));
    }
    assert_eq!(run(j, FULL).unwrap().splits, 1);
}

#[test]
fn both_extremes_of_signed_control_and_nonnegative_state() {
    let mut grid = ReachGrid::new(&[0., 1.]).unwrap();
    let a = Bernstein::from_controls(&[[-1., 0.]], [0., 1.]).unwrap();
    let b = Bernstein::from_controls(&[[-2., 3.]], [0., 1.]).unwrap();
    assert!(constrain(&mut grid, 0, &a, &b, [-3., 4.]).unwrap());
    for u in [-2., -1., 0., 1., 2.] {
        for x in [0., 0.5, 1., 2.] {
            let actual = grid.stages[0]
                .iter()
                .all(|r| r.bounds.contains(r.a * u + r.b * x));
            let expected = [-1., 0.].iter().all(|a| {
                [-2., 3.]
                    .iter()
                    .all(|b| (-3. ..=4.).contains(&(a * u + b * x)))
            });
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn signed_velocity_floors_and_reversals() {
    for sign in [-1., 1.] {
        let mut j = joint(&[0., sign]);
        j.limits[0].velocity = if sign > 0. { [0.8, 1.3] } else { [-1.3, -0.8] };
        run(j.clone(), COARSE).unwrap();
        j.limits[0].velocity = if sign > 0. { [-3., 0.7] } else { [-0.7, 3.] };
        assert!(run(j, COARSE).is_err());
    }
    assert_eq!(
        velocity_band([-1., 3.], [-2., 1.]).unwrap(),
        Some([f64::NEG_INFINITY, 1.])
    );
    assert_eq!(velocity_band([0.1, 3.], [-1., 1.]).unwrap(), None);
    assert!(inward_square(0.1, false) < 0.1 * 0.1);
    assert!(inward_square(0.7, true) > 0.7 * 0.7);
}

#[test]
fn limit_breaks_do_not_create_extra_controls() {
    let mut j = joint(&[0., 1.]);
    j.limits = vec![
        Limits {
            span: [0., 0.5],
            acceleration: [0.8, 1.2],
            ..LIMIT
        },
        Limits {
            span: [0.5, 1.],
            acceleration: [-1.2, -0.8],
            ..LIMIT
        },
    ];
    assert!(run(j.clone(), FULL).is_err());
    let c = generate(&[0., 0.5, 1.], &[j], fixed(1.), fixed(1.), FULL).unwrap();
    assert_eq!(c.x.len(), 3);
    assert!((c.x[1] - 2.2).abs() < 1e-12);
}

#[test]
fn exact_union_and_both_one_sided_checks() {
    let mut j = joint(&[0., 1.]);
    j.pieces[0].span[1] = 0.2;
    j.pieces.push(Piece {
        span: [0.2, 1.],
        origin: 0.2,
        coefficients: vec![0.2, 1., -1.],
    });
    j.limits = vec![
        Limits {
            span: [0., 0.4],
            ..LIMIT
        },
        Limits {
            span: [0.4, 1.],
            ..LIMIT
        },
    ];
    let nodes = [0., 0.6, 1.];
    let mut second = joint(&[1.]);
    second.limits = vec![
        Limits {
            span: [0., 0.7],
            ..LIMIT
        },
        Limits {
            span: [0.7, 1.],
            ..LIMIT
        },
    ];
    let js = [j.clone(), second];
    assert_eq!(
        mesh(&nodes, &js, 5)
            .unwrap()
            .iter()
            .map(|c| c.stage)
            .collect::<Vec<_>>(),
        [0, 0, 0, 1, 1]
    );
    assert!(matches!(mesh(&nodes, &js, 4), Err(Failure::CellBudget)));
    j.limits[0].acceleration = [-1., 1.];
    assert!(run(j.clone(), FULL).is_err());
    j.limits[0].acceleration = [-3., -1.];
    assert!(run(j, FULL).is_err());
}

#[test]
fn fixed_and_free_endpoints() {
    let mut j = joint(&[0., 1.]);
    j.limits[0].acceleration = [-1., 1.];
    let free = Interval::new(0., f64::INFINITY).unwrap();
    let c = generate(&[0., 1.], &[j.clone()], fixed(0.), free, FULL).unwrap();
    assert_eq!(c.x, [0., 2.]);
    assert_eq!(c.max_clock_residual, 0.);
    assert!((c.seconds - 2_f64.sqrt()).abs() < 1e-14);
    assert!(generate(&[0., 1.], &[j.clone()], fixed(0.), fixed(0.), COARSE).is_err());
    assert_eq!(
        generate(&[0., 1.], &[j], fixed(1.), fixed(0.), FULL)
            .unwrap()
            .x,
        [1., 0.]
    );
}

#[test]
fn invalid_models_fail_closed() {
    for coeffs in [&[][..], &[f64::NAN], &[f64::INFINITY]] {
        assert_eq!(run(joint(coeffs), FULL).unwrap_err(), Failure::InvalidInput);
    }
    let mut j = joint(&[0.]);
    j.limits[0].span[0] = 0.25;
    assert_eq!(run(j, FULL).unwrap_err(), Failure::InvalidInput);
    assert_eq!(
        run(joint(&[0.; 18]), FULL).unwrap_err(),
        Failure::UnsupportedDegree
    );
}

#[test]
fn adjacent_nodes_cannot_be_bisected() {
    let nodes = [1., 1_f64.next_up()];
    let mut j = joint(&[21.]);
    j.pieces[0].span = nodes;
    j.limits[0].span = nodes;
    assert_eq!(
        generate(&nodes, &[j], fixed(1.), fixed(1.), FULL).unwrap_err(),
        Failure::NoProgress
    );
}

#[test]
fn shifted_parent_origin_survives_an_interior_limit_jump() {
    let mut j = joint(&[0., 1.]);
    j.pieces[0].span = [-3., -1.];
    j.pieces[0].origin = -3.;
    j.limits = vec![
        Limits {
            span: [-3., -2.],
            ..LIMIT
        },
        Limits {
            span: [-2., -1.],
            velocity: [-2., 1.3],
            ..LIMIT
        },
    ];
    let solve = |j| generate(&[-3., -1.], &[j], fixed(3.), fixed(1.), COARSE);
    assert!(solve(j.clone()).is_err());
    j.limits[1].velocity[1] = 1.5;
    let c = solve(j).unwrap();
    assert_eq!(c.solver_u, [-0.5]);
    assert_eq!(c.x, [3., 1.]);
}
