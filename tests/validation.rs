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

fn segment(p: [f64; 4], v: f64) -> Segment {
    Segment {
        axes: vec![SegmentAxis {
            basis: Basis::Local(p),
            velocity: Some(b(v)),
            acceleration: Some(b(100.)),
            remainder: [ZERO; 2],
        }],
        efforts: vec![],
        global_effort: false,
    }
}

#[test]
fn crossing_and_remainders() {
    let mut p = PiecewisePath {
        knots: vec![0., 0.25, 1.],
        segments: vec![segment([0.; 4], 1.), segment([0., 4., -4., 0.], 0.99)],
    };
    let run = |p: &PiecewisePath| {
        p.observe(&[0., 1.], &[1., 1.], None, Method::Enclose(3))
            .unwrap()
    };
    let r = run(&p);
    assert_eq!(r[2].check.verdict, Verdict::Violated(0.625));
    assert_eq!(r[2].witness.as_ref().unwrap().to_string(), "5/8");
    p.segments[1].axes[0].velocity = Some(b(1.1));
    p.segments[1].axes[0].remainder = [b(0.05), b(0.01)];
    assert!(run(&p).iter().all(|r| r.check.verdict == Verdict::Proven));
    p.segments[1].axes[0].remainder[0] = b(0.2);
    assert_eq!(run(&p)[2].check.verdict, Verdict::Sampled);
    p.segments[1].axes[0].remainder[0] = Bounds::new(0.2, 0.3).unwrap();
    assert_eq!(run(&p)[2].check.verdict, Verdict::Violated(0.625));
}

#[test]
fn non_dyadic_contact_and_narrow_peak() {
    let mut p = PiecewisePath {
        knots: vec![0., 1.],
        segments: vec![segment([0., 6., -9., 0.], 3.)],
    };
    let run =
        |p: &PiecewisePath| p.check(&[0., 1.], &[1., 1.], Method::Enclose(1)).unwrap()[0].verdict;
    p.segments[0].axes[0].velocity = Some(Bounds::new(-3., 1.).unwrap());
    assert_eq!(run(&p), Verdict::Proven);
    p.segments[0].axes[0].velocity = Some(Bounds::new(-3., 1f64.next_down()).unwrap());
    assert!(matches!(run(&p), Verdict::Violated(_)));
}

#[test]
fn effort_and_rounded_grid_span() {
    let mut seg = segment([0.; 4], 1.);
    seg.efforts.push(SegmentEffort {
        model: Effort {
            inertia: [2., 0., 0.],
            quadratic: [0.; 3],
            bias: [0.; 3],
            limits: b(1.),
        },
        remainder: [ZERO; 3],
    });
    let mut p = PiecewisePath {
        knots: vec![0., 1.],
        segments: vec![seg],
    };
    let check = |p: &PiecewisePath| {
        p.check(&[2f64.powi(-55), 1.], &[0., 1.], Method::Enclose(1))
            .unwrap()[2]
            .verdict
    };
    assert_eq!(check(&p), Verdict::Proven);
    p.segments[0].efforts[0].remainder[2] = b(0.01);
    assert_eq!(check(&p), Verdict::Sampled);
    p.segments[0].efforts[0].remainder[2] = Bounds::new(0.01, 0.02).unwrap();
    assert_eq!(check(&p), Verdict::Violated(0.));
}

#[test]
fn legacy_acceleration_uses_exact_span() {
    let mut p = path();
    p.axes[0].tangent = [1., 0., 0., 0.];
    p.axes[0].acceleration = b(0.5);
    let checks = p
        .check(&[2f64.powi(-55), 1.], &[0., 1.], Method::Enclose(1))
        .unwrap();
    assert_eq!(checks[1].verdict, Verdict::Violated(0.));
}

#[test]
fn excluded_knot_has_interior_witness() {
    let p = PiecewisePath {
        knots: vec![0., 0.5, 1.],
        segments: vec![segment([0., 2., 0., 0.], 1.5), segment([0.; 4], 1.5)],
    };
    for nodes in [vec![0., 1.], vec![0., 0.5, 1.]] {
        let r = p
            .observe(&nodes, &vec![1.; nodes.len()], None, Method::Enclose(1))
            .unwrap();
        let z = r[0].witness.as_ref().unwrap();
        assert!(z > &num_rational::BigRational::from_float(0.375).unwrap());
        assert!(z < &num_rational::BigRational::from_float(0.5).unwrap());
    }
}
