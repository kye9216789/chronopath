use chronopath::dynamics::*;
#[test]
fn gravity_coupling_and_invalid() {
    let link = Link {
        length: 1.,
        mass: 1.,
        center: 0.5,
        inertia: 0.125,
    };
    let mut arm = Arm {
        links: [link; 2],
        gravity: 10.,
    };
    let zero = [0.; 2];
    assert_eq!(arm.replay(zero, zero, zero).unwrap(), [20., 5.]);
    arm.gravity = 0.;
    let q = [0., std::f64::consts::FRAC_PI_2];
    let v = [2., -1.];
    let tau = arm.replay(q, v, zero).unwrap();
    assert!((tau[0] - 1.5).abs() < 1e-14 && (tau[1] - 2.).abs() < 1e-14);
    let t = arm.replay(zero, zero, [0., 1.]).unwrap();
    assert_eq!(t, [0.875, 0.375]);
    assert!(arm.project([f64::NAN, 0.], v, zero).is_err());
    arm.links[0].center = 1.1;
    assert!(arm.replay(q, v, zero).is_err());
}
