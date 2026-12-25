use chronopath::{physical::Bounds, validation::*};
fn b(m: f64) -> Bounds {
    Bounds::new(-m, m).unwrap()
}
fn path() -> Path {
    Path {
        axes: vec![
            Axis {
                tangent: [0., 4., -4., 0.],
                velocity: b(0.9),
                acceleration: b(5.),
            },
            Axis {
                tangent: [0., 0., 6., -4.],
                velocity: b(3.),
                acceleration: b(2.9),
            },
        ],
        efforts: vec![Effort {
            inertia: [0.; 3],
            quadratic: [0.; 3],
            bias: [0., 4., -4.],
            limits: b(0.9),
        }],
    }
}
#[test]
fn interior_extrema() {
    let p = path();
    let run = |m| p.check(&[0., 1.], &[1., 1.], m).unwrap();
    assert!(
        run(Method::Nodes)
            .iter()
            .all(|c| c.verdict == Verdict::Sampled)
    );
    let v = run(Method::Enclose(3));
    for i in [0, 3, 4] {
        assert_eq!(v[i].verdict, Verdict::Violated(0.5));
    }
    for i in [1, 2] {
        assert_eq!(v[i].verdict, Verdict::Proven);
    }
}
#[test]
fn narrow() {
    let mut p = path();
    let c = 1235. / 4096.;
    p.efforts[0].bias = [1. - c * c, 2. * c, -1.];
    p.efforts[0].limits = b(1. - 2f64.powi(-36));
    let run = |n| p.check(&[0., 1.], &[1., 1.], Method::Enclose(n)).unwrap()[4].verdict;
    assert_eq!(run(4), Verdict::Unresolved);
    assert_eq!(run(12), Verdict::Violated(c));
    p.efforts[0].limits = b(1.);
    assert_eq!(
        p.check(&[0., 1.], &[1., 1.], Method::Enclose(12)).unwrap()[4].verdict,
        Verdict::Proven
    );
}
#[test]
fn knots_and_stops() {
    let mut p = path();
    p.axes[0].tangent = [-1., 0., 0., 0.];
    p.axes[0].velocity = Bounds::new(-1., 0.).unwrap();
    p.axes[0].acceleration = Bounds::new(-1., 0.5).unwrap();
    let v = p
        .check(&[0., 0.5, 1.], &[1., 0., 1.], Method::Enclose(0))
        .unwrap();
    assert_eq!(v[0].verdict, Verdict::Proven);
    assert_eq!(v[1].verdict, Verdict::Violated(0.));
    assert_eq!(v[6].verdict, Verdict::Proven);
    for x in [[0., 0.], [f64::NAN, 1.], [-1., 1.]] {
        assert!(p.check(&[0., 1.], &x, Method::Nodes).is_err());
    }
    p.axes[0].tangent[3] = f64::INFINITY;
    assert!(p.check(&[0., 1.], &[1., 1.], Method::Nodes).is_err());
}

#[test]
fn analytic_extrema() {
    // x=1+s. Velocity extrema solve acceleration=0. The acceleration
    // polynomial below comes from differentiating (a+b*s+c*s²)*sqrt(1+s).
    let mut count = 0;
    for k in 1..=12 {
        let a = k as f64 / 16.;
        let (b0, c) = (2., -2.);
        let (a0, a1, a2) = (0.5 * a + b0, 1.5 * b0 + 2. * c, 2.5 * c);
        let root = (-a1 - (a1 * a1 - 4. * a0 * a2).sqrt()) / (2. * a2);
        let v = (a + b0 * root + c * root * root) * (1. + root).sqrt();
        let max_a = a0; // negative linear and quadratic coefficients
        let min_a = a0 + a1 + a2;
        // torque = .5*s² + (1-s)(1+s) + a*s
        let max_t = 1. + 0.5 * a * a;
        for margin in [-0.01, 0.01] {
            let p = Path {
                axes: vec![Axis {
                    tangent: [a, b0, c, 0.],
                    velocity: b(v + margin),
                    acceleration: Bounds::new(min_a - 0.1, max_a + margin).unwrap(),
                }],
                efforts: vec![Effort {
                    inertia: [0., 0., 1.],
                    quadratic: [1., -1., 0.],
                    bias: [0., a, 0.],
                    limits: b(max_t + margin),
                }],
            };
            for check in p.check(&[0., 1.], &[1., 2.], Method::Enclose(9)).unwrap() {
                if margin > 0. {
                    assert_eq!(check.verdict, Verdict::Proven)
                } else {
                    assert!(matches!(check.verdict, Verdict::Violated(_)))
                }
                count += 1;
            }
        }
    }
    assert_eq!(count, 72);
}
