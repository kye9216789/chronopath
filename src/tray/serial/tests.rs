use super::*;
use crate::{
    certificate::{Budget, Limits, Piece, Quantity, Reason},
    tray::{
        Constraint,
        dynamics::{Body, Passive},
    },
};

const ID: Rotation = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const Z: Vector = [[0.; 2]; 3];
const X: Vector = [[1.; 2], [0.; 2], [0.; 2]];
const G: Vector = [[0.; 2], [0.; 2], [-10.; 2]];
const BODY: Body = Body {
    mass_kg: [1.; 2],
    com_m: Z,
    inertia_at_com_kg_m2: [Z; 3],
};
const TIP: Body = Body {
    mass_kg: [2.; 2],
    com_m: X,
    ..BODY
};
const GRID: [f64; 2] = [2., 4.];
const ENDS: [[f64; 2]; 2] = [[1.; 2]; 2];
const CHECK: Budget = Budget {
    max_cells: 256,
    max_depth: 8,
};
const BUILD: joint_candidate::Budget = joint_candidate::Budget {
    max_cells: 64,
    max_depth: 4,
    max_splits: 8,
};

fn axis(tip: bool) -> Axis<'static> {
    let pieces = if tip {
        vec![
            Piece {
                span: [2., 3.],
                origin: 2.,
                coefficients: vec![0., 0.5],
            },
            Piece {
                span: [3., 4.],
                origin: 3.,
                coefficients: vec![0.5, 0.5, 0.25],
            },
        ]
    } else {
        vec![Piece {
            span: GRID,
            origin: 2.,
            coefficients: vec![0.],
        }]
    };
    Axis {
        joint: Joint {
            pieces,
            limits: vec![Limits {
                span: GRID,
                position: [-2., 2.],
                velocity: [-3., 3.],
                acceleration: [-3., 3.],
            }],
        },
        rotation: ID,
        link: Link {
            parent_offset: if tip { X } else { Z },
            bodies: if tip { &[TIP] } else { &[BODY] },
            armature_kg_m2: [0.; 2],
            friction_loss_nm: [0.; 2],
            passive: Passive::None,
        },
        torque_nm: [-10., 10.],
    }
}

fn pair() -> Model<'static> {
    Model::new(vec![axis(false), axis(true)], ID, G, [0.5; 2], [19., 21.]).unwrap()
}

#[test]
fn two_link_closed_form_including_both_incident_accelerations() {
    let model = pair();
    let mut widths = Vec::new();
    let mut errors = Vec::new();
    for i in 0..64 {
        let a = 2. + f64::from(i) / 32.;
        let b = a + 1. / 32.;
        let e = model
            .enclose(Cell {
                stage: 0,
                piece: usize::from(i >= 32),
                closed: [a, b],
            })
            .unwrap();
        for s in [a, a.midpoint(b), b] {
            let dd = if i < 32 { 0. } else { 0.5 };
            let q = 0.5 * (s - 2.) + 0.5 * dd * (s - 3.).powi(2);
            let d = 0.5 + dd * (s - 3.);
            let lever = 1. + q.cos();
            for (f, reference) in [
                (e.cup_xyz_newtons[0], [0., -2. * d * d, 0.]),
                (e.cup_xyz_newtons[1], [2. * d, 2. * dd, 0.]),
                (e.cup_xyz_newtons[2], [0., 0., 20.]),
                (
                    e.torque_nm[0],
                    [2. * lever * d, 2. * (lever * dd - q.sin() * d * d), 0.],
                ),
                (e.torque_nm[1], [2. * d, 2. * dd, 0.]),
            ] {
                for ([lo, hi], r) in [f.u, f.x, f.bias].into_iter().zip(reference) {
                    assert!(lo <= r && r <= hi, "{i} {s} [{lo},{hi}] {r}");
                    widths.push(hi - lo);
                    errors.push((lo.midpoint(hi) - r).abs());
                }
            }
        }
    }
    for mut values in [widths, errors] {
        values.sort_by(f64::total_cmp);
        println!(
            "n={} p95={} max={}",
            values.len(),
            values[values.len() * 95 / 100 - 1],
            values.last().unwrap()
        );
    }
}

#[test]
fn one_clock_for_joint_rows_time_endpoints_and_right_side_torque() {
    let mut model = pair();
    model.mechanics.torque_nm[1][1] = 0.75;
    let endpoints = [Interval::new(1., 1.).unwrap(); 2];
    let result = model
        .generate_and_verify(&GRID, endpoints, BUILD, CHECK, 5)
        .unwrap();
    let proposal = result.proposal().unwrap();
    assert!(std::ptr::eq(result.model(), &model));
    assert!(std::ptr::eq(result.problem().x, proposal.problem().x));
    assert_eq!(result.problem().endpoint_x, ENDS);
    assert!(!proposal.rows().is_empty());
    assert_eq!(result.joint_report().nodal_verdict, Verdict::VerifiedNodal);
    let duration = result.joint_report().nodal_duration.unwrap();
    assert!(duration.lo <= 2. && duration.hi >= 2.);
    assert_eq!(
        result
            .joint_report()
            .solver_residuals
            .as_ref()
            .unwrap()
            .delta_x_minus_two_h_u
            .len(),
        1
    );
    assert!(!result.verified());
    assert!(
        matches!(result.physical(),Err(Failure::Witness{cell:Cell{closed:[3.,4.],..},constraint:Constraint::Torque(1),stage_x:[1.,1.],range:[lo,_]}) if lo>0.75)
    );
}

#[test]
fn independent_joint_gate_including_jumps_inside_a_stage() {
    for (k, quantity) in [(0, Quantity::PositionJump), (1, Quantity::VelocityJump)] {
        let mut model = pair();
        model.joints[1].pieces[1].coefficients[k] += 0.125;
        let result = model
            .generate_and_verify(&GRID, [Interval::new(1., 1.).unwrap(); 2], BUILD, CHECK, 5)
            .unwrap();
        assert_eq!(result.physical(), Ok(()));
        assert!(
            matches!(result.joint_report().nodal_verdict,Verdict::Violated(w) if w.quantity==quantity)
        );
        assert!(!result.verified());
    }
}

#[test]
fn seven_axes_external_nodes_and_incomplete_evidence() {
    let mut axes: Vec<_> = (0..6).map(|_| axis(false)).collect();
    axes.push(axis(true));
    let mut model = Model::new(axes, ID, G, [0.5; 2], [19., 21.]).unwrap();
    let nodes = [2., 2.75, 4.];
    let x = [1., 1.5, 1.];
    let result = model.verify(&nodes, &x, ENDS, CHECK, 5);
    assert!(result.verified(), "{result:?}");
    assert!(result.proposal().is_none());
    assert!(result.joint_report().solver_residuals.is_none());
    assert!(
        matches!(model.verify(&nodes,&[1.,1.,2.],ENDS,CHECK,5).joint_report().nodal_verdict,Verdict::Violated(w) if w.quantity==Quantity::EndpointSquaredSpeed)
    );
    assert_eq!(
        model
            .verify(&nodes, &[0., 0., 1.], [[0., 1.]; 2], CHECK, 5)
            .physical(),
        Err(Failure::InvalidClock)
    );
    model.joints[3].limits[0].span[0] = 2.5;
    assert_eq!(
        model.verify(&nodes, &x, ENDS, CHECK, 5).physical(),
        Err(Unsupported)
    );
    assert!(Model::new(vec![], ID, G, [1.; 2], [0., 30.]).is_err());
    let mut missing = axis(true);
    missing.link.bodies = &[];
    assert!(Model::new(vec![missing], ID, G, [1.; 2], [0., 30.]).is_err());
}

#[test]
fn wide_noncontracting_boxes_work_exhaustion_and_overflow_fail_closed() {
    let mut model = pair();
    let short = Budget {
        max_cells: 0,
        ..CHECK
    };
    let checked = model.verify(&GRID, &[1., 1.], ENDS, short, 5);
    assert_eq!(
        checked.joint_report().nodal_verdict,
        Verdict::Inconclusive(Reason::CellBudget)
    );
    assert!(!checked.verified());
    model.mechanics.mu = [0., 0.5];
    for depth in [0, 4, 8] {
        assert_eq!(
            model
                .verify(&GRID, &[1., 1.], ENDS, CHECK, depth)
                .physical(),
            Err(Failure::Inconclusive)
        );
    }
    model.mechanics.gravity[2] = [-f64::MAX; 2];
    assert_eq!(
        model.verify(&GRID, &[1., 1.], ENDS, CHECK, 8).physical(),
        Err(Failure::Inconclusive)
    );
    model.mechanics.gravity = G;
    model.joints[0].pieces[0].coefficients[0] = 9.;
    assert_eq!(
        model.verify(&GRID, &[1., 1.], ENDS, CHECK, 0).physical(),
        Err(Unsupported)
    );
}

#[test]
fn endpoint_bands_and_friction_on_the_returned_multistage_clock() {
    let mut model = pair();
    model.mechanics.mu = [0.001; 2];
    let nodes = [2., 2.75, 4.];
    let ends = [
        Interval::new(0.5, 1.).unwrap(),
        Interval::new(1., 2.).unwrap(),
    ];
    let checked = model
        .generate_and_verify(&nodes, ends, BUILD, CHECK, 4)
        .unwrap();
    let p = checked.problem();
    assert_eq!(p.endpoint_x, [[0.5, 1.], [1., 2.]]);
    assert_eq!(p.grid, &nodes);
    assert_eq!(checked.joint_report().nodal_verdict, Verdict::VerifiedNodal);
    assert!(
        matches!(checked.physical(),Err(Failure::Witness{cell,constraint:Constraint::CircleSquared,range:[lo,_],stage_x}) if lo>0. && stage_x==p.x[cell.stage..=cell.stage+1])
    );
    let replay = model.verify(&nodes, p.x, p.endpoint_x, CHECK, 4);
    assert_eq!(replay.physical(), checked.physical());
    assert_eq!(
        replay.joint_report().nodal_duration,
        checked.joint_report().nodal_duration
    );
    assert!(!checked.verified());
}

#[test]
fn noncontracting_normal_band_cannot_bypass_visit_cap() {
    let mut base = axis(false);
    base.link.bodies = &[TIP];
    let model = Model::new(
        vec![base],
        ID,
        [[0.; 2], [0.; 2], [-11., -9.]],
        [1.; 2],
        [19., 21.],
    )
    .unwrap();
    let result = model.verify(&GRID, &[1.; 2], ENDS, CHECK, u8::MAX);
    assert_eq!(result.physical(), Err(Failure::Inconclusive));
    assert!(!result.verified());
}

#[test]
fn distinct_contact_center_and_composite_inertia_with_external_jet_checks() {
    let cup = Frame {
        offset_m: [[2.; 2], [0.; 2], [0.; 2]],
        rotation: ID,
    };
    let axes = || vec![axis(false), axis(true)];
    assert!(Model::with_composite(axes(), cup, [3.; 2], G, [1.; 2], [9., 11.]).is_err());
    let model = Model::with_composite(axes(), cup, [1.; 2], G, [1.; 2], [9., 11.]).unwrap();
    assert!(model.verify(&GRID, &[1.; 2], ENDS, CHECK, 5).verified());
    let chain = SerialChain {
        joints: &model.mechanics.frames,
        cup,
        gravity_world_m_s2: G,
        mass_kg: [1.; 2],
    };
    let zero = JointJet {
        q: [0.; 2],
        q_s: [0.; 2],
        q_ss: [0.; 2],
    };
    let jets = [
        zero,
        JointJet {
            q_s: [1.; 2],
            ..zero
        },
    ];
    let (k, t) = enclose_loads(&chain, &model.mechanics.links, &jets).unwrap();
    for ([lo, hi], v) in [
        (k.cup_xyz_newtons[2].bias, 10.),
        (k.cup_xyz_newtons[0].x, -2.),
        (t[1].u, 2.),
        (t[0].u, 4.),
    ] {
        assert!(lo <= v && v <= hi && hi - lo < 1e-10);
    }
    assert!(matches!(
        enclose_loads(&chain, &model.mechanics.links[..1], &jets),
        Err(Unsupported)
    ));
    assert!(matches!(
        enclose_loads(&chain, &model.mechanics.links, &jets[..1]),
        Err(Unsupported)
    ));
    let mut links = model.mechanics.links.clone();
    links[1].parent_offset = Z;
    assert!(matches!(
        enclose_loads(&chain, &links, &jets),
        Err(Unsupported)
    ));
}

use crate::cubic::CubicPath;

fn coaxial(n: usize, step: f64) -> CubicPath {
    let mut controls = vec![0.; 4 * n];
    for i in 1..=4 {
        controls[i * n - 1] = (i - 1) as f64 * step;
    }
    CubicPath::from_row_major_radians(
        &[0., 0., 0., 0., 1., 1., 1., 1.],
        [4, n],
        &controls,
        [0., 1.],
    )
    .unwrap()
}

fn links(n: usize) -> Vec<CubicAxis<'static>> {
    (0..n)
        .map(|i| {
            let mut link = axis(i + 1 == n).link;
            link.parent_offset = Z;
            CubicAxis {
                limits: vec![Limits {
                    span: [0., 1.],
                    position: [-3., 3.],
                    velocity: [-3., 3.],
                    acceleration: [-3., 3.],
                }],
                rotation: ID,
                link,
                torque_nm: [-1.6, 1.6],
            }
        })
        .collect()
}

const CONTACT: Frame = Frame {
    rotation: ID,
    offset_m: [[2.; 2], [0.; 2], [0.; 2]],
};
const NODES: [f64; 3] = [0., 0.5, 1.];
const CLOCK: [f64; 3] = [1., 2., 1.];

#[test]
fn cubic_composite_clock_and_every_signed_torque() {
    for n in [1, 7] {
        let path = coaxial(n, 0.25);
        let make = |axes| {
            CubicModel::with_composite(&path, axes, CONTACT, [1.; 2], G, [0.4; 2], [9., 11.])
                .unwrap()
        };
        let model = make(links(n));
        let checked = model.verify(&NODES, &CLOCK, ENDS, CHECK, 8);
        assert!(checked.verified(), "{:?}", checked.physical());
        assert!(std::ptr::eq(checked.model(), &model));
        let p = checked.problem();
        assert!(std::ptr::eq(p.path, &path));
        assert!(std::ptr::eq(p.limits, model.limits()));
        assert_eq!(p.grid, NODES);
        assert_eq!(p.x, CLOCK);
        assert!(checked.joint_report().solver_residuals.is_none());
        let t = checked.joint_report().nodal_duration.unwrap();
        let reference = 2. / (1. + 2f64.sqrt());
        assert!(t.lo <= reference && reference <= t.hi);
        for j in 0..n {
            for (stage, band) in [[-1.6, 1.4], [-1.4, 1.6]].into_iter().enumerate() {
                let mut axes = links(n);
                axes[j].torque_nm = band;
                let model = make(axes);
                let checked = model.verify(&NODES, &CLOCK, ENDS, CHECK, 8);
                assert!(!checked.verified());
                assert!(
                    matches!(checked.physical(),Err(Failure::Witness{cell,constraint:Constraint::Torque(k),range:[lo,hi],..}) if cell.stage==stage && k==j && (lo>band[1] || hi<band[0])),
                    "{:?}",
                    checked.physical()
                );
            }
        }
    }
}

#[test]
fn cubic_contact_source_and_fail_closed_evidence() {
    let path = coaxial(1, 0.25);
    let other = coaxial(1, 0.5);
    let make = |p, axes, mu, normal| {
        CubicModel::with_composite(p, axes, CONTACT, [1.; 2], G, [mu; 2], normal)
    };
    let normal = [9., 11.];
    assert!(matches!(
        make(&other, links(0), 0.4, normal),
        Err(Unsupported)
    ));
    let original = make(&other, links(1), 0.4, normal).unwrap();
    assert!(
        matches!(original.verify(&NODES,&CLOCK,ENDS,CHECK,8).physical(), Err(Failure::Witness{constraint:Constraint::Torque(0),range:[lo,_],..}) if lo>1.6)
    );
    let seven = coaxial(7, 0.25);
    let mut missing = links(7);
    missing[3].link.bodies = &[];
    let partial = make(&seven, missing, 0.4, normal).unwrap();
    assert_eq!(
        partial.verify(&NODES, &CLOCK, ENDS, CHECK, 8).physical(),
        Err(Unsupported)
    );
    for (p, mu, band, expected) in [
        (&path, 0.4, [11., 12.], Constraint::Normal),
        (&path, 0.15, normal, Constraint::CircleSquared),
        (&other, 0.4, normal, Constraint::CircleSquared),
    ] {
        let mut axes = links(1);
        axes[0].torque_nm = [-4., 4.];
        let model = make(p, axes, mu, band).unwrap();
        let checked = model.verify(&NODES, &CLOCK, ENDS, CHECK, 8);
        assert_eq!(checked.joint_report().nodal_verdict, Verdict::VerifiedNodal);
        assert!(
            matches!(checked.physical(),Err(Failure::Witness{constraint,..}) if constraint==expected),
            "{:?}",
            checked.physical()
        );
    }
    let mut axes = links(1);
    axes[0].torque_nm = [f64::NAN; 2];
    let bad = make(&path, axes, 0.4, normal).unwrap();
    assert_eq!(
        bad.verify(&NODES, &CLOCK, ENDS, CHECK, 8).physical(),
        Err(Unsupported)
    );
    let m = CubicModel::new(&path, links(1), ID, G, [0.5; 2], [19., 21.]).unwrap();
    let checked = m.verify(
        &NODES,
        &CLOCK,
        ENDS,
        Budget {
            max_cells: 0,
            ..CHECK
        },
        8,
    );
    assert!(!checked.verified());
    assert_eq!(checked.physical(), Ok(()));
    assert_eq!(
        m.verify(&NODES[1..], &CLOCK[1..], ENDS, CHECK, 8)
            .physical(),
        Err(Unsupported)
    );
    assert_eq!(
        m.verify(&NODES, &[1., 0., 0.], [[1.; 2], [0.; 2]], CHECK, 8)
            .physical(),
        Err(Failure::InvalidClock)
    );
}
