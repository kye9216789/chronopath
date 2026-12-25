use chronopath::{barrier::*, dynamics::*, grid::Endpoint, physical::*, validation::*};
fn pose(s: f64) -> ([f64; 2], [f64; 2], [f64; 2]) {
    (
        [0.2 + 0.7 * s - 0.2 * s * s, -0.6 + 0.3 * s + 0.35 * s * s],
        [0.7 - 0.4 * s, 0.3 + 0.7 * s],
        [-0.4, 0.7],
    )
}
fn b(m: f64) -> Bounds {
    Bounds::new(-m, m).unwrap()
}
fn main() {
    let arm = Arm {
        links: [
            Link {
                length: 0.8,
                center: 0.4,
                mass: 2.,
                inertia: 0.11,
            },
            Link {
                length: 0.6,
                center: 0.3,
                mass: 1.2,
                inertia: 0.036,
            },
        ],
        gravity: 9.81,
    };
    let path = Path {
        axes: vec![[0.7, -0.4, 0., 0.], [0.3, 0.7, 0., 0.]]
            .into_iter()
            .map(|tangent| Axis {
                tangent,
                velocity: b(2.),
                acceleration: b(3.),
            })
            .collect(),
        efforts: vec![],
    };
    for n in [4, 16] {
        for start in [0., 0.25] {
            let nodes: Vec<_> = (0..=n).map(|i| i as f64 / n as f64).collect();
            let mut fixed = vec![None; n + 1];
            fixed[0] = Some(start);
            fixed[n] = Some(0.);
            let mut g = path.grid(&nodes, &fixed).unwrap();
            for i in 0..n {
                for (at, s) in [(Endpoint::Left, nodes[i]), (Endpoint::Right, nodes[i + 1])] {
                    let (q, t, k) = pose(s);
                    for (p, m) in arm.project(q, t, k).unwrap().into_iter().zip([22., 4.]) {
                        g.add(
                            i,
                            at,
                            Row::new(p.a, p.b, Bounds::new(-m - p.bias, m - p.bias).unwrap())
                                .unwrap(),
                        )
                        .unwrap();
                    }
                }
            }
            let p = g
                .barrier(Options {
                    mu: 1e-4,
                    ..Options::default()
                })
                .unwrap();
            assert_eq!(p.status, Status::Converged);
            for (i, w) in p.x.windows(2).enumerate() {
                let u = (w[1] - w[0]) * n as f64 / 2.;
                for j in 0..=32 {
                    let z = j as f64 / 32.;
                    let s = (i as f64 + z) / n as f64;
                    let x = (1. - z) * w[0] + z * w[1];
                    let (q, t, k) = pose(s);
                    let v = t.map(|a| a * x.sqrt());
                    let a = [0, 1].map(|d| t[d] * u + k[d] * x);
                    let tau = arm
                        .project(q, t, k)
                        .unwrap()
                        .map(|r| r.torque(u, x).unwrap());
                    let replay = arm.replay(q, v, a).unwrap();
                    println!(
                        "{n} {start} {i} {j} {s} {x} {u} {} {} {} {}",
                        tau[0], tau[1], replay[0], replay[1]
                    );
                }
            }
        }
    }
}
