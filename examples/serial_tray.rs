use chronopath::{
    certificate::Budget,
    joint_candidate::{self, Joint, Limits, Piece},
    reachability::Interval,
    tray::{
        Constraint, Failure,
        dynamics::{Body, Link, Passive},
        serial::{Axis, Model},
    },
};

const Z: [[f64; 2]; 3] = [[0.; 2]; 3];
const X: [[f64; 2]; 3] = [[1.; 2], [0.; 2], [0.; 2]];
const ID: [[i8; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const GRID: [f64; 2] = [2., 4.];
const BASE: Body = Body {
    mass_kg: [1.; 2],
    com_m: Z,
    inertia_at_com_kg_m2: [Z; 3],
};
const PAYLOAD: Body = Body {
    mass_kg: [2.; 2],
    com_m: X,
    ..BASE
};

fn axis(
    slope: f64,
    parent_offset: [[f64; 2]; 3],
    bodies: &'static [Body],
    limit: f64,
) -> Axis<'static> {
    Axis {
        joint: Joint {
            pieces: vec![Piece {
                span: GRID,
                origin: 2.,
                coefficients: vec![0., slope],
            }],
            limits: vec![Limits {
                span: GRID,
                position: [-2., 2.],
                velocity: [-2., 2.],
                acceleration: [-2., 2.],
            }],
        },
        rotation: ID,
        link: Link {
            parent_offset,
            bodies,
            armature_kg_m2: [0.; 2],
            friction_loss_nm: [0.; 2],
            passive: Passive::None,
        },
        torque_nm: [-5., limit],
    }
}

fn model(mu: [f64; 2], tip_limit: f64, passive: Passive) -> Model<'static> {
    let mut axes = vec![
        axis(0., Z, &[BASE], 5.),
        axis(0.5, X, &[PAYLOAD], tip_limit),
    ];
    for axis in &mut axes {
        axis.link.passive = passive;
    }
    Model::new(axes, ID, [[0.; 2], [0.; 2], [-10.; 2]], mu, [19., 21.]).unwrap()
}

const BUILD: joint_candidate::Budget = joint_candidate::Budget {
    max_cells: 64,
    max_splits: 8,
    max_depth: 4,
};
const CHECK: Budget = Budget {
    max_cells: 128,
    max_depth: 8,
};

fn main() {
    let endpoints = [1., 5.].map(|v| Interval::new(v, v).unwrap());
    let nodes = [2., 3., 4.];
    let fixed = [Interval::new(1., 1.).unwrap(); 2];
    let tray = model([0.3; 2], 0.9, Passive::None);
    let original = tray
        .generate_and_verify(&nodes, fixed, BUILD, CHECK, 5)
        .unwrap();
    let planned = tray
        .plan_and_verify(&nodes, fixed, BUILD, CHECK, 5)
        .unwrap();
    println!(
        "joint-only {:?} {:?}, combined {:?} {:?}",
        original.problem().x,
        original.physical(),
        planned.problem().x,
        planned.physical()
    );
    assert!(matches!(original.physical(), Err(Failure::Witness { .. })));
    assert!(planned.verified());
    assert!(planned.problem().x[1] > 1. && planned.problem().x[1] < original.problem().x[1]);
    for (name, model) in [
        ("verified", model([0.3; 2], 1.1, Passive::None)),
        ("violation", model([0.3; 2], 0.9, Passive::None)),
        ("unsupported", model([0.3; 2], 1.1, Passive::Unsupported)),
        ("inconclusive", model([0., 0.3], 1.1, Passive::None)),
    ] {
        let checked = model
            .generate_and_verify(&GRID, endpoints, BUILD, CHECK, 5)
            .unwrap();
        assert_eq!(checked.problem().x, &[1., 5.]);
        assert_eq!(
            checked.joint_report().nodal_verdict,
            chronopath::certificate::Verdict::VerifiedNodal
        );
        println!(
            "{name} x={:?} physical={:?}",
            checked.problem().x,
            checked.physical()
        );
        match name {
            "verified" => assert!(checked.verified()),
            "violation" => assert!(
                matches!(checked.physical(), Err(Failure::Witness { constraint: Constraint::Torque(1), range: [lo, _], .. }) if lo > 0.9)
            ),
            "unsupported" => assert_eq!(checked.physical(), Err(Failure::Unsupported)),
            _ => assert_eq!(checked.physical(), Err(Failure::Inconclusive)),
        }
    }
}

#[test]
fn four_outcomes() {
    main();
}

#[cfg(test)]
mod tests {
    use super::*;
    use chronopath::{
        certificate::{Quantity, Verdict},
        tray::{kinematics::Frame, serial::PlanFailure},
    };

    const FIXED: [Interval; 2] = [Interval { lo: 1., hi: 1. }; 2];
    const G: [[f64; 2]; 3] = [[0.; 2], [0.; 2], [-10.; 2]];

    #[test]
    fn cubic_plan_can_be_returned_by_name() {
        use chronopath::{
            cubic::CubicPath,
            tray::serial::{CubicAxis, CubicModel, CubicPlan},
        };

        fn plan<'a>(model: &'a CubicModel<'a>, grid: &'a [f64]) -> CubicPlan<'a> {
            model.plan_and_verify(grid, FIXED, BUILD, CHECK, 5).unwrap()
        }

        let knots = [2., 2., 2., 2., 4., 4., 4., 4.];
        let path =
            CubicPath::from_row_major_radians(&knots, [4, 1], &[0., 0.1, 0.2, 0.3], GRID).unwrap();
        let tip = axis(0., Z, &[PAYLOAD], 5.);
        let axis = CubicAxis {
            limits: tip.joint.limits,
            rotation: tip.rotation,
            link: tip.link,
            torque_nm: tip.torque_nm,
        };
        let model = CubicModel::new(&path, vec![axis], ID, G, [0.3; 2], [19., 21.]).unwrap();
        let grid = GRID;
        let result = plan(&model, &grid);
        assert!(result.verified());
    }

    #[test]
    fn signed_torque_limits_and_residuals_use_original_nodes() {
        let nodes = [2., 3., 4.];
        for (lo, hi) in [(-0.625, 1.), (-1., 0.625)] {
            let mut tip = axis(0.5, Z, &[PAYLOAD], hi);
            tip.torque_nm[0] = lo;
            let band = tip.joint.limits[0];
            tip.joint.limits = vec![
                Limits {
                    span: [2., 2.5],
                    ..band
                },
                Limits {
                    span: [2.5, 4.],
                    ..band
                },
            ];
            let tray = Model::new(vec![tip], ID, G, [0.3; 2], [19., 21.]).unwrap();
            let checked = tray
                .plan_and_verify(&nodes, FIXED, BUILD, CHECK, 5)
                .unwrap();
            assert!(checked.verified());
            let p = checked.problem();
            assert_eq!(p.grid, &nodes);
            assert_eq!(p.endpoint_x, [[1.; 2]; 2]);
            assert!((p.x[1] - 2.25).abs() < 1e-12);
            assert!(tray.verify(&nodes, p.x, p.endpoint_x, CHECK, 5).verified());
            let proposal = checked.proposal().unwrap();
            assert_eq!(proposal.candidate().cells, 3);
            assert_eq!(proposal.candidate().solver_u.len(), 2);
            for row in proposal.rows() {
                let i = row.stage;
                let u = (p.x[i + 1] - p.x[i]) / 2.;
                let value = row.row.a.mul_add(u, row.row.b * p.x[i]);
                assert!(
                    value >= row.row.bounds.lower - 1e-12 && value <= row.row.bounds.upper + 1e-12
                );
                for band in [&row.nodal, &row.solver] {
                    for r in [band.lower, band.upper].into_iter().flatten() {
                        assert!(r.hi <= 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn composite_uses_carried_mass_and_offset_for_circle() {
        const ASSEMBLY: Body = Body {
            inertia_at_com_kg_m2: [Z, [[0.; 2], [2.; 2], [0.; 2]], [[0.; 2], [0.; 2], [2.; 2]]],
            ..PAYLOAD
        };
        let cup = Frame {
            rotation: ID,
            offset_m: [[2.; 2], [0.; 2], [0.; 2]],
        };
        let tray = Model::with_composite(
            vec![axis(0.5, Z, &[ASSEMBLY], 20.)],
            cup,
            [1.; 2],
            G,
            [0.1; 2],
            [9., 11.],
        )
        .unwrap();
        let nodes = [2., 3., 4.];
        let before = tray
            .generate_and_verify(&nodes, FIXED, BUILD, CHECK, 6)
            .unwrap();
        assert!(matches!(
            before.physical(),
            Err(Failure::Witness {
                constraint: Constraint::CircleSquared,
                ..
            })
        ));
        let after = tray
            .plan_and_verify(&nodes, FIXED, BUILD, CHECK, 6)
            .unwrap();
        assert!(after.verified());
        let peak = after.problem().x[1];
        assert!(peak > 1. && (0.5 * peak).hypot((peak - 1.) / 2.) <= 1.);
    }

    #[test]
    fn discontinuous_incident_sides_and_mesh_budget() {
        for (index, quantity) in [(0, Quantity::PositionJump), (1, Quantity::VelocityJump)] {
            let mut tip = axis(0.5, Z, &[PAYLOAD], 5.);
            tip.joint.pieces[0].span[1] = 3.;
            let mut right = tip.joint.pieces[0].clone();
            right.span = [3., 4.];
            right.origin = 3.;
            right.coefficients[0] = 0.5;
            right.coefficients[index] += 0.125;
            tip.joint.pieces.push(right);
            let tray = Model::new(vec![tip], ID, G, [0.3; 2], [19., 21.]).unwrap();
            let checked = tray.plan_and_verify(&GRID, FIXED, BUILD, CHECK, 5).unwrap();
            assert!(checked.physical().is_ok() && !checked.verified());
            assert!(
                matches!(checked.joint_report().nodal_verdict,Verdict::Violated(w) if w.quantity==quantity)
            );
            let small = joint_candidate::Budget {
                max_cells: 1,
                ..BUILD
            };
            assert_eq!(
                tray.plan_and_verify(&GRID, FIXED, small, CHECK, 5)
                    .unwrap_err(),
                PlanFailure::Proposal(joint_candidate::Failure::CellBudget)
            );
        }
    }

    #[test]
    fn adaptive_children_share_one_clock_and_require_independent_checks() {
        let tray = model([0.3; 2], 1.1, Passive::None);
        let ends = [1., 5.].map(|x| Interval::new(x, x).unwrap());
        let checked = tray.plan_and_verify(&GRID, ends, BUILD, CHECK, 5).unwrap();
        let proposal = checked.proposal().unwrap();
        assert!(checked.verified());
        assert!(proposal.candidate().splits > 0);
        assert_eq!(proposal.candidate().solver_u, [1.]);
        assert_eq!(proposal.problem().x, &[1., 5.]);
        assert!(proposal.rows().iter().all(|r| r.stage == 0));
        let short = Budget {
            max_cells: 0,
            ..CHECK
        };
        let unresolved = tray.plan_and_verify(&GRID, ends, BUILD, short, 5).unwrap();
        assert!(unresolved.physical().is_ok());
        assert!(!unresolved.verified());
    }

    #[test]
    fn unsupported_and_exhausted_proposals() {
        let bad = model([0.3; 2], -6., Passive::None);
        assert_eq!(
            bad.plan_and_verify(&GRID, FIXED, BUILD, CHECK, 5)
                .unwrap_err(),
            PlanFailure::InvalidLimits
        );
        let unsupported = model([0.3; 2], 1., Passive::Unsupported);
        assert!(matches!(
            unsupported.plan_and_verify(&GRID, FIXED, BUILD, CHECK, 5),
            Err(PlanFailure::PhysicalRows {
                reason: Failure::Unsupported,
                ..
            })
        ));
        let ends = [1., 5.].map(|x| Interval::new(x, x).unwrap());
        for tray in [
            model([0., 0.3], 1.1, Passive::None),
            model([0.3; 2], 0.9, Passive::None),
        ] {
            assert!(matches!(
                tray.plan_and_verify(&GRID, ends, BUILD, CHECK, 5),
                Err(PlanFailure::Proposal(
                    joint_candidate::Failure::Inconclusive { splits: 8, .. }
                ))
            ));
        }
    }

    #[test]
    fn closed_end_and_inscribed_polygon_can_reject_a_safe_clock() {
        let tray = model([0.026; 2], 1., Passive::None);
        assert!(
            tray.verify(&GRID, &[1.; 2], [[1.; 2]; 2], CHECK, 9)
                .verified()
        );
        assert!(matches!(
            tray.plan_and_verify(&GRID, FIXED, BUILD, CHECK, 5),
            Err(PlanFailure::Proposal(
                joint_candidate::Failure::Inconclusive { .. }
            ))
        ));
        let ends = [1., 5.].map(|x| Interval::new(x, x).unwrap());
        let tight = model([0.13; 2], 1.1, Passive::None);
        let before = tight
            .generate_and_verify(&GRID, ends, BUILD, CHECK, 9)
            .unwrap();
        assert!(
            matches!(before.physical(), Err(Failure::Witness {cell, constraint: Constraint::CircleSquared, ..}) if cell.closed[1] == 4.)
        );
        assert!(tight.plan_and_verify(&GRID, ends, BUILD, CHECK, 9).is_err());
    }

    #[test]
    fn seven_moving_cubics_use_dynamic_cpu_rows() {
        let axes = (0..7)
            .map(|i| {
                let mut a = axis(0., Z, if i == 6 { &[PAYLOAD] } else { &[BASE] }, 5.);
                a.joint.pieces[0].coefficients = vec![0., 0.03, 0.004, 0.001];
                a
            })
            .collect();
        let tray = Model::new(axes, ID, G, [0.3; 2], [19., 21.]).unwrap();
        let joint = tray
            .generate_and_verify(&GRID, FIXED, BUILD, CHECK, 5)
            .unwrap();
        let combined = tray.plan_and_verify(&GRID, FIXED, BUILD, CHECK, 5).unwrap();
        let counts = [
            joint.proposal().unwrap().rows().len(),
            combined.proposal().unwrap().rows().len(),
        ];
        println!("seven cubic joint/combined rows {counts:?}");
        assert!(counts[1] >= counts[0] + 24 && counts[1] > 128);
        assert!(combined.verified());
    }
}
