use chronopath::tray::{Affine, Cell, CupFrameProvider, Enclosure, Evidence, Tray};

struct UnitRadiusYaw {
    doubled_coordinate: bool,
}

impl CupFrameProvider for UnitRadiusYaw {
    fn enclose_closed(&self, cell: Cell) -> Evidence {
        let (origin, half, end, scale) = if self.doubled_coordinate {
            (1., 2., 3., 2.)
        } else {
            (0., 0.5, 1., 1.)
        };
        let [a, b] = cell.closed;
        let (slope, intercept) = match cell.piece {
            0 if a >= origin && b <= half => (2., 0.),
            1 if a >= half && b <= end => (4., 1.),
            _ => return Evidence::Unsupported,
        };
        let tangent = |s: f64| (slope * ((s - origin) / scale) - intercept) / scale;
        let q_s = [tangent(a), tangent(b)];
        let q_ss = slope / (scale * scale);
        let centrifugal = Affine {
            u: [0.; 2],
            x: [(-q_s[1] * q_s[1]).next_down(), (-q_s[0] * q_s[0]).next_up()],
            bias: [0.; 2],
        };
        let angular = Affine {
            u: q_s,
            x: [q_ss; 2],
            bias: [0.; 2],
        };
        let gravity = Affine {
            u: [0.; 2],
            x: [0.; 2],
            bias: [9.81; 2],
        };
        Evidence::ValidatedInterval(Enclosure {
            cell,
            cup_xyz_newtons: [centrifugal, angular, gravity],
            torque_nm: vec![angular],
            mu: [0.3; 2],
        })
    }
}

fn main() {
    let model = UnitRadiusYaw {
        doubled_coordinate: false,
    };
    let problem = Tray {
        nodes: &[0., 0.25, 0.75, 1.],
        piece_edges: &[0., 0.5, 1.],
        normal_newtons: [2., 60.],
        torque_nm: &[[-2., 2.]],
        start_x: 0.0625,
        end_x: 0.0625,
        max_x: 0.25,
    };
    let x = problem
        .solve(&model, 3, 10)
        .expect("no certified yaw clock");
    println!("Unit point mass at 1 m, yaw inertia 1 kg m², g=9.81, μ=0.3");
    println!(
        "Verified linear squared speed on {:?}: {x:?}",
        problem.nodes
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use chronopath::tray::{Constraint, Failure};

    #[test]
    fn exact_one_sided_jets_and_force_scaling() {
        for doubled_coordinate in [false, true] {
            let model = UnitRadiusYaw { doubled_coordinate };
            let (edges, k) = if doubled_coordinate {
                ([1., 2., 3.], 2.)
            } else {
                ([0., 0.5, 1.], 1.)
            };
            for (piece, acc) in [(0, 2.), (1, 4.)] {
                let cell = Cell {
                    stage: 0,
                    piece,
                    closed: [edges[1]; 2],
                };
                let Evidence::ValidatedInterval(e) = model.enclose_closed(cell) else {
                    panic!()
                };
                let [r, t, n] = e.cup_xyz_newtons;
                assert_eq!(t.u, [1. / k; 2]);
                assert_eq!(t.x, [acc / (k * k); 2]);
                assert_eq!(e.torque_nm[0].x, t.x);
                assert!(r.x[0] * k * k <= -1. && r.x[1] * k * k >= -1.);
                assert_eq!(n.bias, [9.81; 2]);
            }
            let mut p = Tray {
                nodes: &[edges[0], edges[2]],
                piece_edges: &edges,
                normal_newtons: [2., 60.],
                torque_nm: &[[-6., 6.]],
                start_x: k * k,
                end_x: k * k,
                max_x: k * k,
            };
            let Err(Failure::Witness {
                cell,
                constraint: Constraint::CircleSquared,
                range: [lo, _],
                ..
            }) = p.verify(&model, &[k * k; 2], 0)
            else {
                panic!("expected right-hand circular violation")
            };
            assert_eq!(cell.piece, 1);
            assert!(lo > 0.);
            assert_eq!(p.solve(&model, 2, 4), Err(Failure::Inconclusive));
            p.nodes = &edges;
            p.start_x = 0.0625 * k * k;
            p.end_x = p.start_x;
            p.max_x = 0.125 * k * k;
            p.solve(&model, 2, 4).unwrap();
            p.torque_nm = &[[-0.2, 0.2]];
            assert!(matches!(
                p.verify(&model, &[p.start_x; 3], 4),
                Err(Failure::Witness {
                    constraint: Constraint::Torque(0),
                    cell: Cell { piece: 1, .. },
                    ..
                })
            ));
        }
    }

    #[test]
    fn torque_limited_deceleration_leaves_room_for_outward_check() {
        let model = UnitRadiusYaw {
            doubled_coordinate: false,
        };
        let nodes: Vec<_> = (0..=64).map(|i| f64::from(i) / 64.).collect();
        let p = Tray {
            nodes: &nodes,
            piece_edges: &[0., 0.5, 1.],
            normal_newtons: [2., 60.],
            torque_nm: &[[-2., 2.]],
            start_x: 0.0625,
            end_x: 0.0625,
            max_x: 0.25,
        };
        for depth in [0, 2, 4] {
            let x = p.solve(&model, depth, 10).unwrap();
            let final_u = 32. * (x[64] - x[63]);
            let torque = 3. * final_u + 4. * x[64];
            assert!((-2.0..-1.99).contains(&torque));
        }
    }
}
