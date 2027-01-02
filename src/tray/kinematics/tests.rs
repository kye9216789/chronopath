use super::*;
use crate::tray::Failure;

const ID: Frame = Frame {
    offset_m: [[0.; 2]; 3],
    rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
};
const ARM: Frame = Frame {
    offset_m: [[1.; 2], [0.; 2], [0.; 2]],
    ..ID
};
const REST: JointJet = JointJet {
    q: [0.; 2],
    q_s: [0.; 2],
    q_ss: [0.; 2],
};

fn chain(joints: &[Frame]) -> SerialChain<'_> {
    SerialChain {
        joints,
        cup: ARM,
        gravity_world_m_s2: [[0.; 2], [0.; 2], [-9.81; 2]],
        mass_kg: [1.; 2],
    }
}

fn contains([lo, hi]: Bounds, value: f64) {
    assert!(lo <= value && value <= hi, "{value} outside [{lo}, {hi}]");
}

fn tight(b: Bounds, value: f64) {
    contains(b, value);
    assert!(b[1] - b[0] < 1e-10);
}

#[test]
fn lf1_both_traces_and_rescaled_s() {
    for scale in [1., 2.] {
        for second in [2., 4.] {
            let d = 1. / scale;
            let dd = second * d * d;
            let [x, y, z] = chain(&[ID])
                .enclose(&[JointJet {
                    q: [0.25; 2],
                    q_s: [d; 2],
                    q_ss: [dd; 2],
                }])
                .unwrap()
                .cup_xyz_newtons;
            for (actual, expected) in [
                (x.u, 0.),
                (x.x, -d * d),
                (x.bias, 0.),
                (y.u, d),
                (y.x, dd),
                (y.bias, 0.),
                (z.u, 0.),
                (z.x, 0.),
                (z.bias, 9.81),
            ] {
                tight(actual, expected);
            }
        }
    }
}

#[test]
fn yaw_then_elevation_with_moving_origin() {
    let pitch = Frame {
        rotation: [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        ..ARM
    };
    let frames = [ID, pitch];
    let mut model = chain(&frames);
    model.mass_kg = [2.; 2];
    let (a, b) = (1.23_f64, -0.67_f64);
    let (da, db, dda, ddb) = (-1.5, 2., 0.25, -3.);
    let result = model
        .enclose(&[
            JointJet {
                q: [a; 2],
                q_s: [da; 2],
                q_ss: [dda; 2],
            },
            JointJet {
                q: [b; 2],
                q_s: [db; 2],
                q_ss: [ddb; 2],
            },
        ])
        .unwrap();
    let (sa, ca) = a.sin_cos();
    let (sb, cb) = b.sin_cos();
    let l = 1. + cb;
    let dl = -sb * db;
    let ddl = -cb * db * db - sb * ddb;
    let radial = ddl - l * da * da;
    let tangent = 2. * dl * da + l * dda;
    let vertical = cb * ddb - sb * db * db;
    let r = [
        [ca * cb, -ca * sb, sa],
        [sa * cb, -sa * sb, -ca],
        [sb, cb, 0.],
    ];
    let p = [ca * l, sa * l, sb];
    let v = [ca * dl - sa * l * da, sa * dl + ca * l * da, cb * db];
    let acc = [
        ca * radial - sa * tangent,
        sa * radial + ca * tangent,
        vertical,
    ];
    let u = [0., db, -l * da];
    let x = [
        cb * radial + sb * vertical,
        -sb * radial + cb * vertical,
        -tangent,
    ];
    let g = [9.81 * sb, 9.81 * cb, 0.];
    assert_eq!(result.child_to_parent.len(), 2);
    tight(result.child_to_parent[1][1][2], -1.);
    for i in 0..3 {
        for (actual, expected) in result.r_wc[i].into_iter().zip(r[i]) {
            tight(actual, expected);
        }
        tight(result.p_w[i], p[i]);
        tight(result.p_s[i], v[i]);
        tight(result.p_ss[i], acc[i]);
        let f = result.cup_xyz_newtons[i];
        tight(f.u, 2. * u[i]);
        tight(f.x, 2. * x[i]);
        tight(f.bias, 2. * g[i]);
    }
}

#[test]
fn broad_boxes_cover_extrema_and_uncertain_mass_lengths_and_gravity() {
    let mut model = chain(&[ID]);
    model.cup.offset_m[0] = [0.25, 2.];
    model.mass_kg = [0.5, 3.];
    model.gravity_world_m_s2[2] = [-10., -9.];
    let result = model
        .enclose(&[JointJet {
            q: [-8., 8.],
            q_s: [-2., 3.],
            q_ss: [-5., 6.],
        }])
        .unwrap();
    for sign in [-1., 1.] {
        contains(result.p_w[0], 2. * sign);
        contains(result.p_w[1], 2. * sign);
        contains(result.p_s[0], 6. * sign);
    }
    let [x, y, z] = result.cup_xyz_newtons;
    contains(x.x, -54.);
    contains(y.u, -12.);
    contains(y.u, 18.);
    contains(y.x, -30.);
    contains(y.x, 36.);
    contains(z.bias, 4.5);
    contains(z.bias, 30.);
}

#[test]
fn rejects_invalid_evidence_and_overflow() {
    for (model, jets) in [
        (chain(&[]), vec![]),
        (chain(&[ID]), vec![]),
        (chain(&[ID]), vec![REST; 2]),
    ] {
        assert_eq!(model.enclose(&jets).unwrap_err(), Unsupported);
    }
    for rotation in [
        [[1, 0, 0], [0, 1, 0], [0, 0, -1]],
        [[1, 0, 0], [1, 0, 0], [0, 0, 1]],
        [[1, 1, 0], [0, 1, 0], [0, 0, 1]],
        [[i8::MIN; 3]; 3],
    ] {
        let bad = Frame { rotation, ..ID };
        assert_eq!(chain(&[bad]).enclose(&[REST]).unwrap_err(), Unsupported);
        let mut model = chain(&[ID]);
        model.cup = bad;
        assert_eq!(model.enclose(&[REST]).unwrap_err(), Unsupported);
    }
    for b in [[1., 0.], [f64::NAN, 1.], [0., f64::INFINITY]] {
        for jet in [
            JointJet { q: b, ..REST },
            JointJet { q_s: b, ..REST },
            JointJet { q_ss: b, ..REST },
        ] {
            assert_eq!(chain(&[ID]).enclose(&[jet]).unwrap_err(), Unsupported);
        }
        let mut model = chain(&[ID]);
        model.gravity_world_m_s2[0] = b;
        assert_eq!(model.enclose(&[REST]).unwrap_err(), Unsupported);
        model = chain(&[ID]);
        model.cup.offset_m[2] = b;
        assert_eq!(model.enclose(&[REST]).unwrap_err(), Unsupported);
    }
    for mass in [[0., 1.], [-1., -1.], [1., 0.], [f64::NAN; 2]] {
        let mut model = chain(&[ID]);
        model.mass_kg = mass;
        assert_eq!(model.enclose(&[REST]).unwrap_err(), Unsupported);
    }
    for q in [[-8.01, 0.], [0., 8.01]] {
        assert_eq!(
            chain(&[ID]).enclose(&[JointJet { q, ..REST }]).unwrap_err(),
            Unsupported
        );
    }
    assert_eq!(
        chain(&[ID])
            .enclose(&[JointJet {
                q_s: [1e200; 2],
                ..REST
            }])
            .unwrap_err(),
        Failure::Inconclusive
    );
}

#[test]
fn uncertain_composed_rotations_stay_in_unit_range() {
    let jets = [JointJet {
        q: [-8., 8.],
        ..REST
    }; 7];
    let k = chain(&[ID; 7]).enclose(&jets).unwrap();
    for [lo, hi] in k.r_wc.into_iter().flatten() {
        assert!(-1. <= lo && lo <= hi && hi <= 1.);
    }
    assert_eq!(k.r_wc[0][0], [-1., 1.]);
    assert_eq!(k.r_wc[2][2], [1.; 2]);
}
