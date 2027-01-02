use super::*;

fn problem() -> Tray<'static> {
    Tray {
        nodes: &[0., 1.],
        piece_edges: &[0., 1.],
        normal_newtons: [2., 60.],
        torque_nm: &[[-0.5, 0.5]],
        start_x: 1.,
        end_x: 1.,
        max_x: 2.,
    }
}

fn constant(value: f64) -> Affine {
    Affine {
        u: [0.; 2],
        x: [0.; 2],
        bias: [value; 2],
    }
}

fn nominal(cell: Cell) -> Enclosure {
    Enclosure {
        cell,
        cup_xyz_newtons: [constant(0.), constant(0.), constant(9.81)],
        torque_nm: vec![constant(0.)],
        mu: [0.3; 2],
    }
}

struct Provider<F>(F);
impl<F: Fn(Cell) -> Enclosure> CupFrameProvider for Provider<F> {
    fn enclose_closed(&self, cell: Cell) -> Evidence {
        Evidence::RigorousRemainderIncluded((self.0)(cell))
    }
}

#[test]
fn octagon_rejection_does_not_imply_circle_violation() {
    let p = problem();
    for (x, y, passes) in [
        (2.8, 0., true),
        (1.99, 1.99, true),
        (2.2, 2.2, false),
        (-3., 0., false),
    ] {
        let model = Provider(|c| {
            let mut e = nominal(c);
            e.cup_xyz_newtons[0] = constant(x);
            e.cup_xyz_newtons[1] = constant(y);
            e
        });
        assert_eq!(p.solve(&model, 0, 3), Err(Inconclusive));
        let verdict = p.verify(&model, &[1., 1.], 0);
        if passes {
            assert_eq!(verdict, Ok(()));
        } else {
            assert!(matches!(
                verdict,
                Err(Failure::Witness {
                    constraint: Constraint::CircleSquared,
                    ..
                })
            ));
        }
    }
}

#[test]
fn signed_support_and_uncertain_mu_fail_closed() {
    let mut p = problem();
    p.nodes = &[0., 0.5];
    p.piece_edges = p.nodes;
    for (start, end, range) in [(1., 0., [-1., 0.]), (0., 1., [0., 1.])] {
        p.start_x = start;
        p.end_x = end;
        let model = Provider(|c| {
            let mut e = nominal(c);
            e.torque_nm[0].u = range;
            e
        });
        assert_eq!(p.solve(&model, 0, 2), Err(Inconclusive));
        assert_eq!(p.verify(&model, &[start, end], 2), Err(Inconclusive));
    }
    let model = Provider(|c| {
        let mut e = nominal(c);
        e.cup_xyz_newtons[0] = constant(1.);
        e.mu = [0.05, 0.3];
        e
    });
    assert_eq!(p.solve(&model, 1, 0), Err(Inconclusive));
    assert_eq!(p.verify(&model, &[0., 1.], 0), Err(Inconclusive));
}

#[test]
fn missing_or_malformed_coverage_is_unsupported() {
    struct Samples;
    impl CupFrameProvider for Samples {
        fn enclose_closed(&self, _: Cell) -> Evidence {
            Evidence::Unsupported
        }
    }
    let p = problem();
    assert_eq!(p.verify(&Samples, &[1., 1.], 1), Err(Unsupported));
    for kind in 0..6 {
        let model = Provider(|c| {
            let mut e = nominal(c);
            match kind {
                0 => e.torque_nm.clear(),
                1 => e.cell.closed[1] = 0.5,
                2 => e.mu[0] = -1.,
                3 => e.cup_xyz_newtons[0].bias = [1., -1.],
                4 => e.torque_nm[0].x[1] = f64::INFINITY,
                _ => e.mu[1] = f64::NAN,
            }
            e
        });
        assert_eq!(p.verify(&model, &[1., 1.], 0), Err(Unsupported));
        assert_eq!(p.solve(&model, 0, 0), Err(Unsupported));
    }
    for edges in [&[0., 0.9][..], &[0., 0., 1.], &[0., f64::NAN, 1.]] {
        assert_eq!(
            Tray {
                piece_edges: edges,
                ..p
            }
            .verify(&Provider(nominal), &[1., 1.], 0),
            Err(Unsupported)
        );
    }
}

#[test]
fn stage_and_piece_sides_use_matching_parent_interpolation() {
    let p = Tray {
        nodes: &[0., 0.5, 1.],
        piece_edges: &[0., 0.5, 1.],
        ..problem()
    };
    let model = Provider(|c: Cell| {
        assert_eq!(c.piece, c.stage);
        let mut e = nominal(c);
        let bias = if c.piece == 0 { -1. } else { 1. };
        e.torque_nm[0] = Affine {
            u: [1.; 2],
            ..constant(bias)
        };
        e
    });
    assert_eq!(p.solve(&model, 2, 2), Ok(vec![1., 2., 1.]));
    assert!(matches!(
        p.verify(&model, &[1.; 3], 1),
        Err(Failure::Witness {
            constraint: Constraint::Torque(0),
            ..
        })
    ));
    for bad in [
        &[1., 1.][..],
        &[1., -1., 1.],
        &[1., f64::NAN, 1.],
        &[1., 1., 0.],
        &[1., 3., 1.],
    ] {
        assert_eq!(p.verify(&model, bad, 0), Err(Failure::InvalidClock));
    }
    let stopped = Tray {
        start_x: 0.,
        end_x: 0.,
        ..problem()
    };
    assert_eq!(
        stopped.verify(&Provider(nominal), &[0., 0.], 1),
        Err(Failure::InvalidClock)
    );
}

#[test]
fn restriction_can_resolve_cancellation_without_new_clock_variables() {
    let p = Tray {
        start_x: 0.,
        ..problem()
    };
    let model = Provider(|c: Cell| {
        let mut e = nominal(c);
        e.torque_nm[0] = Affine {
            u: [0.; 2],
            x: [1.; 2],
            bias: [-c.closed[1], -c.closed[0]],
        };
        e
    });
    assert_eq!(p.verify(&model, &[0., 1.], 0), Err(Inconclusive));
    assert_eq!(p.verify(&model, &[0., 1.], 2), Ok(()));
    assert_eq!(p.solve(&model, 0, 2), Err(Inconclusive));
    assert_eq!(p.solve(&model, 2, 2), Ok(vec![0., 1.]));
}

#[test]
fn interior_normal_witness_and_second_joint() {
    let p = Tray {
        torque_nm: &[[-1., 1.], [-2., 2.]],
        ..problem()
    };
    for (normal, expected) in [(true, Constraint::Normal), (false, Constraint::Torque(1))] {
        let model = Provider(|c: Cell| {
            let mut e = nominal(c);
            e.torque_nm.push(constant(if normal { 0. } else { -3. }));
            if normal {
                let [a, b] = c.closed;
                let dist = I(a, b).sub(I(0.5, 0.5)).unwrap();
                let I(lo, hi) = square(dist)
                    .unwrap()
                    .mul(I(32., 32.))
                    .unwrap()
                    .add(I(1., 1.))
                    .unwrap();
                e.cup_xyz_newtons[2].bias = [lo, hi];
            }
            e
        });
        assert!(
            matches!(p.verify(&model,&[1.;2],4),Err(Failure::Witness{constraint,..}) if constraint==expected)
        );
    }
}

#[test]
fn parent_rows_enclose_both_signs_and_subspan_offsets() {
    let mut grid = ReachGrid::new(&[0., 1.]).unwrap();
    StageRows {
        grid: &mut grid,
        stage: 0,
        offset: I(0.5, 1.5),
        span_ratio: I(1., 1.),
    }
    .upper([I(-3., 1.), I(-1., 2.), I(0., 0.25)], 3.)
    .unwrap();
    let rows = &grid.stages[0];
    assert_eq!(rows.len(), 2);
    for (left, right) in [(0., 2.), (2., 0.), (0.25, 1.5), (1.5, 0.25)] {
        let u = (right - left) / 2.;
        let bound = rows
            .iter()
            .map(|r| r.a * u + r.b * left - r.bounds.upper)
            .fold(f64::NEG_INFINITY, f64::max);
        for a in [-3., 1.] {
            for b in [-1., 2.] {
                for s in [0.25, 0.75] {
                    let original = a * u + b * (left + 2. * s * u) + 0.25 - 3.;
                    assert!(original <= bound);
                }
            }
        }
    }
}

#[test]
fn axis_and_diagonal_faces_are_inward_on_all_octants() {
    for j in 0..8 {
        let angle = std::f64::consts::FRAC_PI_4 * f64::from(j);
        for r in [0.92, 0.93] {
            let model = Provider(|c| {
                let mut e = nominal(c);
                e.cup_xyz_newtons = [
                    constant(r * angle.cos()),
                    constant(r * angle.sin()),
                    constant(4.),
                ];
                e.mu = [0.25; 2];
                e
            });
            let p = problem();
            assert_eq!(p.verify(&model, &[1., 1.], 0), Ok(()));
            assert_eq!(p.solve(&model, 0, 0).is_ok(), r < 0.93);
        }
    }
}
