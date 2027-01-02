use super::*;
use crate::{
    certificate::{Budget, Quantity, Reason},
    joint_candidate::Failure as Miss,
    tray::{
        Constraint,
        dynamics::{Body, Passive},
    },
};

const ID: Rotation = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const Z: Vector = [[0.; 2]; 3];
const G: Vector = [[0.; 2], [0.; 2], [-10.; 2]];
const BASE: Body = Body {
    mass_kg: [1.; 2],
    com_m: Z,
    inertia_at_com_kg_m2: [Z; 3],
};
const TIP: Body = Body {
    mass_kg: [2.; 2],
    com_m: [[1.; 2], [0.; 2], [0.; 2]],
    ..BASE
};
const BUILD: joint_candidate::Budget = joint_candidate::Budget {
    max_cells: 64,
    max_depth: 4,
    max_splits: 8,
};
const CHECK: Budget = Budget {
    max_cells: 4096,
    max_depth: 9,
};
const BAND: Limits = Limits {
    span: [0., 1.],
    position: [-4., 4.],
    velocity: [-3., 3.],
    acceleration: [-4., 4.],
};
const FIXED: [Interval; 2] = [Interval { lo: 1., hi: 1. }; 2];
const NODES: [f64; 3] = [0., 0.5, 1.];

fn axes(n: usize) -> Vec<CubicAxis<'static>> {
    (0..n)
        .map(|i| CubicAxis {
            limits: vec![BAND],
            rotation: ID,
            link: Link {
                parent_offset: Z,
                bodies: if i + 1 == n { &[TIP] } else { &[BASE] },
                armature_kg_m2: [0.; 2],
                friction_loss_nm: [0.; 2],
                passive: Passive::None,
            },
            torque_nm: [-20., 20.],
        })
        .collect()
}

fn scalar(controls: &[f64]) -> CubicPath {
    let knots = [vec![0.; 4], vec![0.5; controls.len() - 4], vec![1.; 4]].concat();
    CubicPath::from_row_major_radians(&knots, [controls.len(), 1], controls, [0., 1.]).unwrap()
}

fn model<'a>(path: &'a CubicPath, axes: Vec<CubicAxis<'a>>, mu: f64) -> CubicModel<'a> {
    CubicModel::new(path, axes, ID, G, [mu; 2], [19., 21.]).unwrap()
}

fn replay(plan: &CubicPlan<'_>) {
    let p = plan.problem();
    let c = plan.proposal().candidate();
    assert!(std::ptr::eq(p.x, c.x.as_slice()));
    assert!(std::ptr::eq(p.path, plan.model().path()));
    assert!(std::ptr::eq(p.limits, plan.model().limits()));
    let check = plan.model().verify(p.grid, p.x, p.endpoint_x, CHECK, 9);
    assert_eq!(
        check.joint_report().nodal_verdict,
        plan.joint_report().nodal_verdict
    );
    assert_eq!(check.physical(), plan.physical());
    assert!(check.joint_report().solver_residuals.is_none());
    let residuals = plan.joint_report().solver_residuals.as_ref().unwrap();
    assert_eq!(residuals.delta_x_minus_two_h_u.len(), p.grid.len() - 1);
    let mut duration = 0.;
    for (i, w) in p.grid.windows(2).enumerate() {
        let h = w[1] - w[0];
        duration += 2. * h / (p.x[i].sqrt() + p.x[i + 1].sqrt());
        let r = residuals.delta_x_minus_two_h_u[i];
        let reference = (-2. * h).mul_add(c.solver_u[i], p.x[i + 1] - p.x[i]);
        assert!(r.lo <= reference && reference <= r.hi);
    }
    let t = plan.joint_report().nodal_duration.unwrap();
    assert!(t.lo <= duration && duration <= t.hi);
    let dt = residuals.solver_minus_nodal_time;
    assert!(dt.lo <= c.seconds - duration && c.seconds - duration <= dt.hi);
    for r in plan.proposal().rows() {
        let i = r.stage;
        let u = (p.x[i + 1] - p.x[i]) / (2. * (p.grid[i + 1] - p.grid[i]));
        for (value, band) in [(u, &r.nodal), (c.solver_u[i], &r.solver)] {
            let v = r.row.a * value + r.row.b * p.x[i];
            if let Some(b) = band.upper {
                assert!(b.lo <= v - r.row.bounds.upper && v - r.row.bounds.upper <= b.hi);
            }
            if let Some(b) = band.lower {
                assert!(b.lo <= r.row.bounds.lower - v && r.row.bounds.lower - v <= b.hi);
            }
        }
    }
}

#[test]
fn signed_corner_stops_only_on_original_nodes_and_jumps_are_rechecked() {
    let path = scalar(&[0., 0.125, 0.25, 0.375, 0.125, -0.125, -0.375]);
    let mut links = axes(1);
    links[0].limits = vec![
        Limits {
            span: [0., 0.5],
            velocity: [0., 0.8],
            acceleration: [-0.8, -0.7],
            ..BAND
        },
        Limits {
            span: [0.5, 1.],
            velocity: [-1.6, 0.],
            acceleration: [-1.6, -1.4],
            ..BAND
        },
    ];
    let m = model(&path, links, 2.);
    for c in [
        m.generate_and_verify(&NODES, FIXED, BUILD, CHECK, 9)
            .unwrap(),
        m.plan_and_verify(&NODES, FIXED, BUILD, CHECK, 9).unwrap(),
    ] {
        assert_eq!(c.problem().x, [1., 0., 1.]);
        assert!(c.verified(), "{c:?}");
        replay(&c);
    }
    for (p, quantity) in [
        (path, Quantity::VelocityJump),
        (
            scalar(&[0., 0., 0., 0., 1., 1., 1., 1.]),
            Quantity::PositionJump,
        ),
    ] {
        let m = model(&p, axes(1), 2.);
        let c = m
            .plan_and_verify(&BAND.span, FIXED, BUILD, CHECK, 9)
            .unwrap();
        replay(&c);
        assert!(!c.verified());
        assert!(
            matches!(c.joint_report().nodal_verdict,Verdict::Violated(w) if w.quantity==quantity && w.s==0.5)
        );
    }
}

#[test]
fn composite_and_contact_rescue_with_shared_stage_rows() {
    let path = scalar(&[0., 0.25, 0.5, 0.75]);
    let mut links = axes(1);
    links[0].torque_nm = [-1.6, 1.6];
    links[0].limits = vec![
        Limits {
            span: [0., 0.25],
            ..BAND
        },
        Limits {
            span: [0.25, 1.],
            ..BAND
        },
    ];
    let cup = Frame {
        rotation: ID,
        offset_m: [[2.; 2], [0.; 2], [0.; 2]],
    };
    let m = CubicModel::with_composite(&path, links, cup, [1.; 2], G, [0.4; 2], [9., 11.]).unwrap();
    let joint = m
        .generate_and_verify(&NODES, FIXED, BUILD, CHECK, 9)
        .unwrap();
    let plan = m.plan_and_verify(&NODES, FIXED, BUILD, CHECK, 9).unwrap();
    replay(&joint);
    replay(&plan);
    assert!(matches!(
        joint.physical(),
        Err(Failure::Witness {
            constraint: Constraint::Torque(0) | Constraint::CircleSquared,
            ..
        })
    ));
    assert!(plan.verified(), "{:?}", plan.physical());
    assert!(plan.proposal().rows().len() > joint.proposal().rows().len());
    assert!(plan.problem().x[1] < joint.problem().x[1]);
    assert_eq!(plan.proposal().candidate().cells, 3);
    assert_eq!(plan.proposal().candidate().solver_u.len(), 2);
    for u in &plan.proposal().candidate().solver_u {
        assert!(1.5 * u.abs() <= 1.6 + 1e-12);
        assert!((1.125 * plan.problem().x[1]).hypot(1.5 * u.abs()) <= 4.);
    }
}

#[test]
fn original_smooth_seven_axis_free_end() {
    let knots = [
        vec![0.; 4],
        (1..7).map(|i| f64::from(i) / 7.).collect(),
        vec![1.; 4],
    ]
    .concat();
    let controls: Vec<_> = (0..70)
        .map(|i| f64::from(i / 7) * 0.004 + f64::from(i % 7) * 0.001)
        .collect();
    let path = CubicPath::from_row_major_radians(&knots, [10, 7], &controls, [0., 1.]).unwrap();
    let nodes: Vec<_> = (0..=16).map(|i| f64::from(i) / 16.).collect();
    let ends = [FIXED[0], Interval::new(0., f64::INFINITY).unwrap()];
    let m = model(&path, axes(7), 0.5);
    let joint = m
        .generate_and_verify(&nodes, ends, BUILD, CHECK, 9)
        .unwrap();
    let plan = m.plan_and_verify(&nodes, ends, BUILD, CHECK, 9).unwrap();
    for c in [&joint, &plan] {
        replay(c);
        assert_eq!(c.problem().endpoint_x, [[1., 1.], [0., f64::INFINITY]]);
        assert!(c.proposal().endpoints()[1].upper.is_none());
        assert_eq!(c.problem().x.len(), 17);
        assert_eq!(
            c.proposal().candidate().cells,
            22 + c.proposal().candidate().splits
        );
    }
    assert_eq!(
        joint.joint_report().nodal_verdict,
        Verdict::Inconclusive(Reason::CellBudget)
    );
    assert!(matches!(
        joint.physical(),
        Err(Failure::Witness {
            constraint: Constraint::CircleSquared,
            ..
        })
    ));
    assert!(!joint.verified());
    assert_eq!(plan.joint_report().nodal_verdict, Verdict::VerifiedNodal);
    assert!(plan.verified(), "{:?}", plan.physical());
    assert!(plan.proposal().rows().len() > joint.proposal().rows().len());
}

#[test]
fn rejected_inputs_and_conservative_misses() {
    let path = scalar(&[0., 0.25, 0.5, 0.75]);
    let m = model(&path, axes(1), 0.058);
    let supplied = m.verify(&BAND.span, &[1., 1.], [[1.; 2]; 2], CHECK, 9);
    assert!(supplied.verified(), "{:?}", supplied.physical());
    assert!(matches!(
        m.plan_and_verify(&BAND.span, FIXED, BUILD, CHECK, 9),
        Err(PlanFailure::Proposal(Miss::Inconclusive { .. }))
    ));
    for grid in [&[][..], &[0., 0., 1.], &[0., 0.75], &[0., f64::NAN]] {
        assert!(matches!(
            m.plan_and_verify(grid, FIXED, BUILD, CHECK, 9),
            Err(PlanFailure::Proposal(Miss::InvalidInput))
        ));
    }
    let invalid = [Interval { lo: -1., hi: 1. }; 2];
    assert!(matches!(
        m.generate_and_verify(&NODES, invalid, BUILD, CHECK, 9),
        Err(Miss::InvalidInput)
    ));
    let mut links = axes(1);
    links[0].limits[0].span[1] = 0.9;
    assert!(matches!(
        model(&path, links, 1.).generate_and_verify(&NODES, FIXED, BUILD, CHECK, 9),
        Err(Miss::InvalidInput)
    ));
    let flat = scalar(&[0.; 4]);
    let flat = model(&flat, axes(1), 1.);
    assert!(
        flat.generate_and_verify(
            &BAND.span,
            [Interval::new(0., 0.).unwrap(); 2],
            BUILD,
            CHECK,
            9
        )
        .is_err()
    );
    let c = flat
        .generate_and_verify(
            &BAND.span,
            FIXED,
            BUILD,
            Budget {
                max_cells: 0,
                ..CHECK
            },
            9,
        )
        .unwrap();
    assert_eq!(
        c.joint_report().nodal_verdict,
        Verdict::Inconclusive(Reason::CellBudget)
    );
    assert!(!c.verified());
}

#[test]
fn exact_cubic_restriction_and_physical_rebuild_preserve_parent_clock() {
    let p = scalar(&[0., 0., 0., 0.5]);
    let m = model(&p, axes(1), 2.);
    let c = m.plan_and_verify(&NODES, FIXED, BUILD, CHECK, 9).unwrap();
    replay(&c);
    for (i, w) in c.problem().x.windows(2).enumerate() {
        for j in 0..=64 {
            let t = f64::from(j) / 64.;
            let s = NODES[i] + t / 2.;
            let x = w[0] + t * (w[1] - w[0]);
            let d = 1.5 * s * s;
            let a = 3. * s * x + d * (w[1] - w[0]);
            assert!(d * x.sqrt() <= 3. + 1e-12 && a.abs() <= 4. + 1e-12);
        }
    }
    let p = scalar(&[0., 1., 1., 0.]);
    let mut links = axes(1);
    links[0].limits[0] = Limits {
        position: [-1., 0.8],
        velocity: [-4., 4.],
        acceleration: [-7., 7.],
        ..BAND
    };
    let m = model(&p, links, 4.);
    let coarse = joint_candidate::Budget {
        max_splits: 0,
        ..BUILD
    };
    assert!(matches!(
        m.plan_and_verify(&BAND.span, FIXED, coarse, CHECK, 9),
        Err(PlanFailure::Proposal(Miss::Inconclusive {
            lp_status: None,
            ..
        }))
    ));
    let c = m
        .plan_and_verify(&BAND.span, FIXED, BUILD, CHECK, 9)
        .unwrap();
    replay(&c);
    assert!(c.verified());
    assert_eq!(c.problem().x, [1., 1.]);
    assert_eq!(c.proposal().candidate().splits, 1);
    assert!(c.proposal().rows().iter().all(|r| r.stage == 0));
}

#[test]
fn unsupported_equality_and_both_incident_bands_fail_closed() {
    let p = scalar(&[0., 0.125, 0.25, 0.375, 0.5, 0.625, 0.75]);
    let m = model(&p, axes(1), 1.);
    let c = m
        .plan_and_verify(&BAND.span, FIXED, BUILD, CHECK, 9)
        .unwrap();
    replay(&c);
    assert_eq!(
        c.joint_report().nodal_verdict,
        Verdict::Inconclusive(Reason::Equality)
    );
    assert!(!c.verified());
    assert!(matches!(
        m.generate_and_verify(
            &BAND.span,
            FIXED,
            joint_candidate::Budget {
                max_cells: 1,
                ..BUILD
            },
            CHECK,
            9
        ),
        Err(Miss::CellBudget)
    ));
    let p = scalar(&[0., 0.125, 0.25, 0.375, 0.25, 0.125, 0.]);
    for side in 0..2 {
        let mut links = axes(1);
        links[0].limits = vec![
            Limits {
                span: [0., 0.5],
                ..BAND
            },
            Limits {
                span: [0.5, 1.],
                ..BAND
            },
        ];
        links[0].limits[side].acceleration = [0.1, 2.];
        let m = model(&p, links, 2.);
        let result = m.generate_and_verify(&NODES, FIXED, BUILD, CHECK, 9);
        assert!(matches!(result, Err(Miss::Inconclusive { .. })));
    }
    let mut links = axes(1);
    links[0].link.passive = Passive::Unsupported;
    let m = model(&p, links, 1.);
    let joint = m
        .generate_and_verify(&NODES, FIXED, BUILD, CHECK, 9)
        .unwrap();
    assert_eq!(joint.problem().x, [1., 0., 1.]);
    assert_eq!(joint.physical(), Err(Unsupported));
    assert!(!joint.verified());
    assert!(matches!(
        m.plan_and_verify(&NODES, FIXED, BUILD, CHECK, 9),
        Err(PlanFailure::PhysicalRows {
            reason: Unsupported,
            ..
        })
    ));
}
