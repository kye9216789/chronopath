use chronopath::ldlt::{FactorError::*, Ldlt};
#[test]
fn reuse_and_rescale() {
    for s in [1e-200, 1., 1e200] {
        let factor = Ldlt::factor(&[4. * s, 3. * s, 2. * s], &[s, -s]).unwrap();
        for (rhs, exact) in [
            ([6., 4., 4.], [1., 2., 3.]),
            ([3., -2., 1.], [1., -1., 0.]),
            ([0.; 3], [0.; 3]),
        ] {
            let x = factor.solve(&rhs.map(|v| v * s)).unwrap();
            for (a, b) in x.iter().zip(exact) {
                assert!((a - b).abs() < 2e-15);
            }
        }
        assert_eq!(factor.pivots().len(), 3);
    }
    assert_eq!(
        Ldlt::factor(&[2.], &[]).unwrap().solve(&[1.]).unwrap(),
        [0.5]
    );
}
#[test]
fn bad_inputs() {
    for (d, e, err) in [
        (&[][..], &[][..], Shape),
        (&[1., 1.], &[], Shape),
        (&[0.], &[], Pivot(0)),
        (&[-1.], &[], Pivot(0)),
        (&[1., 1.], &[1.], Pivot(1)),
        (&[1., 1.], &[2.], Pivot(1)),
        (&[1., 1. + f64::EPSILON], &[1.], Pivot(1)),
        (&[1., 1.], &[f64::INFINITY], NonFinite),
        (&[f64::NAN], &[], NonFinite),
        (&[1e300, 1.], &[1e-200], Range(0)),
    ] {
        assert_eq!(Ldlt::factor(d, e).unwrap_err(), err);
    }
    let f = Ldlt::factor(&[1e-200], &[]).unwrap();
    assert_eq!(f.solve(&[]), Err(Shape));
    assert_eq!(f.solve(&[f64::NAN]), Err(NonFinite));
    assert_eq!(f.solve(&[1e200]), Err(Range(0)));
    assert_eq!(f.solve(&[1e-200]).unwrap(), [1.]);
}

#[test]
fn propagated_pivot_sign() {
    // Exact binary-rational signs checked in validation/pivot_sign.py.
    let d = 0.3333333333333343_f64;
    let e = [1., 3.1610136383170495e-08];
    for middle in [d.next_down(), d, d.next_up()] {
        // The first two matrices are indefinite. The immediate SPD
        // neighbor fails the cancellation margin on the lower bound.
        assert_eq!(Ldlt::factor(&[3., middle, 1.], &e).unwrap_err(), Pivot(2));
    }
    assert!(Ldlt::factor(&[3., d.next_up().next_up(), 1.], &e).is_ok());
}
#[test]
fn solve_subnormal_range() {
    let f = Ldlt::factor(&[2.], &[]).unwrap();
    assert_eq!(f.solve(&[f64::MIN_POSITIVE]), Err(Range(0)));
    assert_eq!(
        f.solve(&[2. * f64::MIN_POSITIVE]).unwrap(),
        [f64::MIN_POSITIVE]
    );
    assert_eq!(
        Ldlt::factor(&[f64::MIN_POSITIVE / 2.], &[]).unwrap_err(),
        Pivot(0)
    );
}

#[test]
fn substitution_underflow_and_exact_cancellation() {
    let tiny = f64::MIN_POSITIVE;
    let f = Ldlt::factor(&[1., 1.], &[tiny]).unwrap();
    assert_eq!(f.solve(&[tiny, 0.]), Err(Range(1)));
    assert_eq!(f.solve(&[0., tiny]), Err(Range(0)));
    let f = Ldlt::factor(&[1., 2.], &[1.]).unwrap();
    assert_eq!(f.solve(&[1., 1.]).unwrap(), [1., 0.]);
}
