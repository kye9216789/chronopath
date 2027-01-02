use super::*;
use crate::cubic::CubicPath;

const GRID: [f64; 3] = [0., 0.5, 1.];
const FULL: [f64; 2] = [0., 1.];
const ENDS: [[f64; 2]; 2] = [[1.; 2]; 2];
const BUDGET: Budget = Budget {
    max_cells: 256,
    max_depth: 8,
};
const WIDE: Limits = Limits {
    span: FULL,
    position: [-4., 4.],
    velocity: [-10., 10.],
    acceleration: [-50., 50.],
};

fn path(m: usize, controls: &[f64]) -> CubicPath {
    let knots = [&[0.; 4][..], &vec![0.5; m], &[1.; 4]].concat();
    CubicPath::from_row_major_radians(&knots, [controls.len(), 1], controls, FULL).unwrap()
}

fn check(path: &CubicPath, x: &[f64], limits: &[Limits]) -> Verdict {
    verify_cubic(
        &CubicProblem {
            path,
            x,
            grid: &GRID,
            limits: &[limits.to_vec()],
            endpoint_x: ENDS,
        },
        BUDGET,
    )
    .nodal_verdict
}

fn witness(verdict: Verdict, quantity: Quantity) -> Witness {
    let Verdict::Violated(w) = verdict else {
        panic!("{verdict:?}")
    };
    assert_eq!(w.quantity, quantity);
    assert!(w.margin_lower > 0.);
    w
}

#[test]
fn only_structural_or_proved_equalities_pass() {
    let moving = &[1.; 3];
    let stop = &[1., 0., 1.];
    let smooth = path(2, &[0., 0., 0.25, 0.5, 0.75, 1.]);
    assert_eq!(check(&smooth, moving, &[WIDE]), Verdict::VerifiedNodal);
    let same = path(3, &[0., 0.125, 0.25, 0.375, 0.5, 0.625, 0.75]);
    assert_eq!(
        check(&same, moving, &[WIDE]),
        Verdict::Inconclusive(Reason::Equality)
    );
    let corner = path(3, &[0., 0.125, 0.25, 0.375, 0.25, 0.125, 0.]);
    let w = witness(check(&corner, moving, &[WIDE]), Quantity::VelocityJump);
    assert_eq!((w.s, w.stage, w.piece), (0.5, 1, Some(1)));
    assert_eq!(check(&corner, stop, &[WIDE]), Verdict::VerifiedNodal);
    let jump = path(4, &[0., 0., 0., 0., 1., 1., 1., 1.]);
    for x in [moving, stop] {
        witness(check(&jump, x, &[WIDE]), Quantity::PositionJump);
    }
    assert_eq!(
        check(&path(4, &[1.; 8]), moving, &[WIDE]),
        Verdict::VerifiedNodal
    );
}

#[test]
fn signed_one_sided_stage_and_limit_pairs() {
    let p = path(3, &[0., 0.125, 0.25, 0.375, 0.125, -0.125, -0.375]);
    let x = &[1., 0., 1.];
    let bands = [
        Limits {
            span: [0., 0.5],
            velocity: [0., 0.8],
            acceleration: [-0.8, -0.7],
            ..WIDE
        },
        Limits {
            span: [0.5, 1.],
            velocity: [-1.6, 0.],
            acceleration: [-1.6, -1.4],
            ..WIDE
        },
    ];
    assert_eq!(check(&p, x, &bands), Verdict::VerifiedNodal);
    for i in 0..2 {
        for quantity in [
            Quantity::Acceleration,
            Quantity::Velocity,
            Quantity::Position,
        ] {
            let mut bad = bands;
            match quantity {
                Quantity::Acceleration => bad[i].acceleration = [-0.5, 0.],
                Quantity::Velocity => bad[i].velocity = [-0.1, 0.1],
                _ => bad[i].position = [-4., 0.35],
            }
            let w = witness(check(&p, x, &bad), quantity);
            assert_eq!(
                (w.stage, w.piece, w.limit, w.axis),
                (i, Some(i), Some(i), Some(0))
            );
        }
    }
}

#[test]
fn smooth_offset_mixed_grid_and_clock_failures() {
    let knots = [
        vec![0.; 4],
        (1..7).map(|i| f64::from(i) / 7.).collect(),
        vec![1.; 4],
    ]
    .concat();
    let controls: Vec<_> = (0..10)
        .map(|i| 1. + if i % 2 == 0 { 1e-5 } else { -1e-5 })
        .collect();
    let p = CubicPath::from_row_major_radians(&knots, [10, 1], &controls, FULL).unwrap();
    let grid: Vec<_> = (0..=16).map(|i| f64::from(i) / 16.).collect();
    let x: Vec<_> = (0..=16)
        .map(|i| 1. + f64::from(i.min(16 - i)) / 32.)
        .collect();
    let problem = CubicProblem {
        grid: &grid,
        x: &x,
        path: &p,
        limits: &[vec![WIDE]],
        endpoint_x: ENDS,
    };
    let report = verify_cubic(&problem, BUDGET);
    assert_eq!(report.nodal_verdict, Verdict::VerifiedNodal);
    assert_eq!(report.cells, 22);
    assert!(report.solver_residuals.is_none());
    assert_eq!(
        verify_cubic(
            &problem,
            Budget {
                max_cells: 21,
                ..BUDGET
            }
        )
        .nodal_verdict,
        Verdict::Inconclusive(Reason::CellBudget)
    );
    for bad in [
        CubicProblem {
            grid: &grid[1..],
            x: &x[1..],
            ..problem
        },
        CubicProblem {
            limits: &[],
            ..problem
        },
        CubicProblem {
            limits: &[vec![Limits {
                span: [0., 0.75],
                ..WIDE
            }]],
            ..problem
        },
        CubicProblem {
            x: &[f64::NAN; 17],
            ..problem
        },
    ] {
        assert_eq!(
            verify_cubic(&bad, BUDGET).nodal_verdict,
            Verdict::Inconclusive(Reason::InvalidInput)
        );
    }
    let verdict = |x: &[f64]| {
        verify_cubic(
            &CubicProblem {
                x,
                grid: &[0., 0.25, 0.5, 1.],
                ..problem
            },
            BUDGET,
        )
        .nodal_verdict
    };
    assert_eq!(
        verdict(&[1., 0., 0., 1.]),
        Verdict::Inconclusive(Reason::ConsecutiveStops)
    );
    witness(verdict(&[1., -1., 1., 1.]), Quantity::SquaredSpeed);
    witness(verdict(&[1., 1., 1., 2.]), Quantity::EndpointSquaredSpeed);
    assert_eq!(
        verdict(&[1., f64::MAX, 1., 1.]),
        Verdict::Inconclusive(Reason::Arithmetic)
    );
}

#[test]
fn control_overshoot_is_not_a_witness() {
    let p = path(0, &[0., 1., 1., 0.]);
    let problem = CubicProblem {
        grid: &FULL,
        x: &[1.; 2],
        path: &p,
        limits: &[vec![Limits {
            position: [-1., 0.8],
            ..WIDE
        }]],
        endpoint_x: ENDS,
    };
    assert_eq!(
        verify_cubic(
            &problem,
            Budget {
                max_depth: 0,
                ..BUDGET
            }
        )
        .nodal_verdict,
        Verdict::Inconclusive(Reason::DepthLimit)
    );
    assert_eq!(
        verify_cubic(&problem, BUDGET).nodal_verdict,
        Verdict::VerifiedNodal
    );
}
