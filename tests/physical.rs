use chronopath::{Error, physical::*};
fn limits(l: f64, h: f64) -> Bounds {
    Bounds::new(l, h).unwrap()
}
fn joint() -> Joint {
    Joint {
        tangent: -2.,
        curvature: 0.75,
        velocity: limits(-4., -1.),
        acceleration: limits(-3., 2.),
    }
}

#[test]
fn independent_chain_rule() {
    let j = joint();
    let t = Torque {
        inertia: -6.,
        quadratic: 2.75,
        bias: 4.,
        limits: limits(-2., 9.),
    };
    let r = rows(&[j], &[t]).unwrap();
    assert_eq!(r[0].bounds, limits(0.25, 4.));
    let mut worst = 0f64;
    for v in [0., 0.49, 0.5, 1., 2., 2.1] {
        for u in [-2., 0., 0.3, 3.] {
            let x = v * v;
            let qdd = -2. * u + 0.75 * x;
            let tau = 3. * qdd + 0.5 * x + 4.;
            let actual = r.iter().all(|c| c.bounds.contains(c.a * u + c.b * x));
            assert_eq!(
                actual,
                j.velocity.contains(-2. * v)
                    && j.acceleration.contains(qdd)
                    && t.limits.contains(tau)
            );
            worst = worst.max((r[2].a * u + r[2].b * x + 4. - tau).abs());
        }
    }
    println!("max torque error {worst:e}");
    assert!(worst < 1e-13);
}
#[test]
fn zero_and_invalid() {
    let mut j = joint();
    j.tangent = 0.;
    assert_eq!(rows(&[j], &[]).unwrap_err(), Error::Infeasible);
    j.velocity = limits(-1., 2.);
    let r = rows(&[j], &[]).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].b, 0.75);
    j.tangent = 1.;
    j.velocity = limits(-3., -1.);
    assert_eq!(rows(&[j], &[]).unwrap_err(), Error::Infeasible);
    j.tangent = f64::NAN;
    assert!(rows(&[j], &[]).is_err());
    assert!(Bounds::new(1., 0.).is_err());
    assert!(Bounds::new(0., f64::INFINITY).is_err());
    assert!(rows(&[], &[]).is_err());
    assert_eq!(
        Row::new(0., 0., limits(1., 2.)).unwrap_err(),
        Error::Infeasible
    );
}
#[test]
fn speed_range_loss() {
    let mut j = joint();
    j.tangent = 1e200;
    j.velocity = limits(1e-200, 1.);
    assert_eq!(rows(&[j], &[]).unwrap_err(), Error::Numerical);
}

#[test]
fn lost_torque_width() {
    let mut t = Torque {
        inertia: 1.,
        quadratic: 0.,
        bias: 1e16,
        limits: limits(-1., 1.),
    };
    assert_eq!(rows(&[joint()], &[t]).unwrap_err(), Error::Numerical);
    t.limits = limits(-2., 2.);
    let r = rows(&[joint()], &[t]).unwrap();
    assert_eq!(r[2].bounds.upper - r[2].bounds.lower, 4.);
    t.limits = limits(0., 0.);
    assert!(rows(&[joint()], &[t]).is_ok());
}

#[test]
fn subnormal_velocity_square() {
    let mut j = joint();
    j.tangent = 1.;
    j.velocity = limits(0., 1e-160);
    assert_eq!(rows(&[j], &[]).unwrap_err(), Error::Numerical);
}

#[test]
fn narrow_velocity_window_after_division() {
    let mut j = joint();
    j.tangent = 3.;
    let v = 1.5f64.next_up();
    j.velocity = limits(v, v.next_up());
    assert_eq!(j.velocity.lower / 3., j.velocity.upper / 3.);
    assert_eq!(rows(&[j], &[]).unwrap_err(), Error::Numerical);
}
