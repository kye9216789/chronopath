use super::*;
use crate::tray::Failure;
use std::array::from_fn;

type Point = [f64; 3];
const Z: Vector = [[0.; 2]; 3];
const ID: Matrix = [
    [[1.; 2], [0.; 2], [0.; 2]],
    [[0.; 2], [1.; 2], [0.; 2]],
    [[0.; 2], [0.; 2], [1.; 2]],
];
const MASS: Body = Body {
    mass_kg: [1.; 2],
    com_m: ID[0],
    inertia_at_com_kg_m2: [Z; 3],
};
const YAW: Motion = Motion {
    child_to_parent: ID,
    q_s: [-2.; 2],
    q_ss: [3.; 2],
};
const LINK: Link<'static> = Link {
    parent_offset: Z,
    bodies: &[MASS],
    armature_kg_m2: [0.; 2],
    friction_loss_nm: [0.; 2],
    passive: Passive::None,
};

fn check([lo, hi]: Bound, v: f64) {
    assert!(lo <= v && v <= hi, "{v} outside [{lo},{hi}]");
}

#[test]
fn signed_yaw_payload_and_rotor_with_cancelled_damping() {
    let payload = Body {
        mass_kg: [2.; 2],
        com_m: [[0.; 2], [2.; 2], [0.; 2]],
        inertia_at_com_kg_m2: ID,
    };
    let bodies = [MASS, payload];
    let mut link = Link {
        bodies: &bodies,
        armature_kg_m2: [0.5; 2],
        ..LINK
    };
    let g = [[-3.; 2], [-10.; 2], [1.; 2]];
    for passive in [
        Passive::None,
        Passive::MatchedViscousCancellation {
            damping_nm_s_per_rad: [0.1, 2.],
        },
    ] {
        link.passive = passive;
        let t = torque_nm(g, &[link], &[YAW]).unwrap()[0];
        check(t.u, -21.);
        check(t.x, 31.5);
        check(t.bias, -2.);
        for [lo, hi] in [t.u, t.x, t.bias] {
            assert!(hi - lo < 1e-12);
        }
    }
}

#[test]
fn jet_rescaling_and_uncertain_load() {
    for k in [1., 2.] {
        let bodies = [Body {
            mass_kg: [1., 2.],
            com_m: [[0.5, 1.], [0.; 2], [0.; 2]],
            ..MASS
        }];
        let motion = Motion {
            q_s: [-2. / k, 1. / k],
            q_ss: [-1. / (k * k), 3. / (k * k)],
            ..YAW
        };
        let t = torque_nm(
            [[0.; 2], [-10., -9.], [0.; 2]],
            &[Link {
                bodies: &bodies,
                ..LINK
            }],
            &[motion],
        )
        .unwrap()[0];
        for value in [-4. / k, 2. / k] {
            check(t.u, value);
        }
        for value in [-2. / (k * k), 6. / (k * k)] {
            check(t.x, value);
        }
        for value in [4.5, 20.] {
            check(t.bias, value);
        }
    }
}

#[test]
fn malformed_or_unmodelled_loads_fail_closed() {
    let reject = |links: &[Link<'_>], motion: &[Motion]| {
        assert!(matches!(
            torque_nm(Z, links, motion),
            Err(Failure::Unsupported)
        ));
    };
    reject(&[], &[]);
    reject(&[LINK], &[YAW, YAW]);
    for link in [
        Link {
            bodies: &[],
            ..LINK
        },
        Link {
            friction_loss_nm: [0., 0.01],
            ..LINK
        },
        Link {
            passive: Passive::Unsupported,
            ..LINK
        },
        Link {
            passive: Passive::MatchedViscousCancellation {
                damping_nm_s_per_rad: [-1., 1.],
            },
            ..LINK
        },
        Link {
            armature_kg_m2: [-1., 1.],
            ..LINK
        },
        Link {
            parent_offset: [[f64::NAN; 2]; 3],
            ..LINK
        },
    ] {
        reject(&[link], &[YAW]);
    }
    for motion in [
        Motion {
            child_to_parent: [ID[1], ID[0], ID[2]],
            ..YAW
        },
        Motion {
            child_to_parent: [Z; 3],
            ..YAW
        },
        Motion {
            q_s: [1., -1.],
            ..YAW
        },
        Motion {
            q_ss: [f64::INFINITY; 2],
            ..YAW
        },
    ] {
        reject(&[LINK], &[motion]);
    }
    for body in [
        Body {
            mass_kg: [-1.; 2],
            ..MASS
        },
        Body {
            inertia_at_com_kg_m2: [ID[0], Z, Z],
            ..MASS
        },
        Body {
            mass_kg: [0.; 2],
            inertia_at_com_kg_m2: ID,
            ..MASS
        },
        Body {
            inertia_at_com_kg_m2: [ID[1], Z, Z],
            ..MASS
        },
        Body {
            com_m: [[1., 0.]; 3],
            ..MASS
        },
    ] {
        reject(
            &[Link {
                bodies: &[body],
                ..LINK
            }],
            &[YAW],
        );
    }
    assert!(matches!(
        torque_nm(
            Z,
            &[LINK],
            &[Motion {
                q_s: [f64::MAX; 2],
                ..YAW
            }]
        ),
        Err(Failure::Inconclusive)
    ));
}

fn add(a: Point, b: Point) -> Point {
    from_fn(|i| a[i] + b[i])
}
fn scale(a: Point, s: f64) -> Point {
    a.map(|x| x * s)
}
fn dz(a: Point) -> Point {
    [-a[1], a[0], 0.]
}
fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn exact(p: Point) -> Vector {
    p.map(|v| [v; 2])
}

struct Sample {
    offset: Point,
    rotation: [Point; 3],
    qs: f64,
    qss: f64,
    rotor: f64,
}

fn point_reference(
    chain: &[Sample],
    mut p: Point,
    mass: f64,
    gravity: Point,
    result: &mut [Point],
) {
    let mut d = [0.; 3];
    let mut dd = [0.; 3];
    let mut jac = vec![[0.; 3]; chain.len()];
    for (j, s) in chain.iter().enumerate().rev() {
        let rotate = |v| s.rotation.map(|row| dot(row, v));
        jac[j] = dz(p);
        for col in &mut jac[j..] {
            *col = rotate(*col);
        }
        dd = rotate(add(
            add(dd, scale(dz(d), 2. * s.qs)),
            add(scale(dz(p), s.qss), scale(dz(dz(p)), s.qs * s.qs)),
        ));
        d = rotate(add(d, scale(dz(p), s.qs)));
        p = add(s.offset, rotate(p));
    }
    for (t, col) in result.iter_mut().zip(jac) {
        *t = add(
            *t,
            scale([dot(col, d), dot(col, dd), -dot(col, gravity)], mass),
        );
    }
}

fn pair(center: Point, r: Point, mass: f64) -> Body {
    let inertia = from_fn(|i| {
        exact(from_fn(|j| {
            let diagonal = if i == j { dot(r, r) } else { 0. };
            mass * (diagonal - r[i] * r[j])
        }))
    });
    Body {
        mass_kg: [mass; 2],
        com_m: exact(center),
        inertia_at_com_kg_m2: inertia,
    }
}

#[test]
fn seven_axis_world_point_jacobians() {
    let mut seed = 138u64;
    let mut draw = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 60) as f64 - 8.) / 16.
    };
    let gravity = [0.25, -0.5, -9.75];
    for radius in [0., 1e-12, 0.005] {
        let mut widths = [vec![], vec![], vec![]];
        let mut errors = [vec![], vec![], vec![]];
        for _ in 0..64 {
            let mut chain = vec![];
            let mut bodies = vec![];
            let mut reference = vec![];
            for j in 0..7 {
                let (c, s) = if radius == 0. { (0., 1.) } else { (0.6, 0.8) };
                let rotation = match j % 3 {
                    0 => [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]],
                    1 => [[c, -s, 0.], [0., 0., -1.], [s, c, 0.]],
                    _ => [[0., 0., 1.], [s, c, 0.], [-c, s, 0.]],
                };
                let rotor = (j + 1) as f64 / 64.;
                let qs = 4. * draw();
                let qss = 8. * draw();
                reference.push([rotor * qs, rotor * qss, 0.]);
                chain.push(Sample {
                    offset: from_fn(|_| draw()),
                    rotation,
                    qs,
                    qss,
                    rotor,
                });
                let mut parts = vec![];
                for mass in if j == 6 { &[1., 2.5][..] } else { &[1.][..] } {
                    let center = from_fn(|_| draw());
                    let r = from_fn(|_| draw() / 4.);
                    parts.push(pair(center, r, *mass));
                    for sign in [-1., 1.] {
                        point_reference(
                            &chain,
                            add(center, scale(r, sign)),
                            mass / 2.,
                            gravity,
                            &mut reference,
                        );
                    }
                }
                bodies.push(parts);
            }
            let bound = |x: f64| [x - radius, x + radius];
            let links: Vec<_> = chain
                .iter()
                .zip(&bodies)
                .map(|(s, b)| Link {
                    parent_offset: exact(s.offset),
                    bodies: b,
                    armature_kg_m2: [s.rotor; 2],
                    ..LINK
                })
                .collect();
            let motion: Vec<_> = chain
                .iter()
                .map(|s| Motion {
                    child_to_parent: s.rotation.map(|row| row.map(bound)),
                    q_s: bound(s.qs),
                    q_ss: bound(s.qss),
                })
                .collect();
            let torques = torque_nm(exact(gravity), &links, &motion).unwrap();
            assert_eq!(torques.len(), 7);
            for (t, expected) in torques.iter().zip(reference) {
                for (channel, (b, value)) in
                    [t.u, t.x, t.bias].into_iter().zip(expected).enumerate()
                {
                    check(b, value);
                    widths[channel].push(b[1] - b[0]);
                    errors[channel].push((b[0].midpoint(b[1]) - value).abs());
                }
            }
        }
        for (name, channels) in [("width", widths), ("midpoint error", errors)] {
            for (channel, mut data) in ["u", "x", "bias"].into_iter().zip(channels) {
                data.sort_by(f64::total_cmp);
                println!(
                    "radius={radius} {channel} {name} n={} p95={} max={}",
                    data.len(),
                    data[(data.len() * 95).div_ceil(100) - 1],
                    data.last().unwrap()
                );
            }
        }
    }
}

#[test]
fn planar_two_link_coriolis_and_gravity_over_both_quadrants() {
    let base = Body {
        mass_kg: [0.; 2],
        ..MASS
    };
    let links = [
        Link {
            bodies: &[base],
            ..LINK
        },
        Link {
            parent_offset: ID[0],
            ..LINK
        },
    ];
    let first = Motion {
        q_s: [2.; 2],
        q_ss: [0.; 2],
        ..YAW
    };
    for sign in [-1., 1.] {
        let sn = if sign < 0. { [-1., 0.] } else { [0., 1.] };
        let c = [0., 1.];
        let second = Motion {
            child_to_parent: [[c, [-sn[1], -sn[0]], [0.; 2]], [sn, c, [0.; 2]], ID[2]],
            q_s: [-1.; 2],
            q_ss: [0.; 2],
        };
        let t = torque_nm([[0.; 2], [-10.; 2], [0.; 2]], &links, &[first, second]).unwrap();
        for (cos, sin) in [(1., 0.), (0.8, 0.6), (0., 1.)] {
            check(t[0].u, 3. * (1. + cos));
            check(t[1].u, 1. + 2. * cos);
            check(t[0].x, sign * 3. * sin);
            check(t[1].x, sign * 4. * sin);
            check(t[0].bias, 10. * (1. + cos));
            check(t[1].bias, 10. * cos);
        }
    }
}
