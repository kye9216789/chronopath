use super::*;
use num_rational::BigRational;

fn check([lo, hi]: [f64; 2], value: f64) {
    assert!(lo <= value && value <= hi, "{value} outside [{lo}, {hi}]");
}

#[test]
fn original_units_and_row_major_order_survive_restriction() {
    let mut knots = [-3., -3., -3., -3., -2., -0., 0., 0.25, 2., 2., 2., 2.];
    let mut controls: Vec<_> = knots[1..11]
        .windows(3)
        .flat_map(|w| [w[0] * w[1] * w[2], -0.])
        .collect();
    let path = CubicPath::from_row_major_radians(&knots, [8, 2], &controls, [-3., 2.]).unwrap();
    knots.fill(0.);
    controls.fill(0.);
    assert_eq!(path.shape(), [8, 2]);
    assert_eq!(path.knots()[5].to_bits(), (-0f64).to_bits());
    assert_eq!(path.controls()[1].to_bits(), (-0f64).to_bits());
    assert_eq!(path.controls()[0], -27.);
    assert_eq!(path.domain(), [-3., 2.]);
    assert_eq!(path.spans().len(), 4);
    for span in path.spans() {
        let [l, r] = span.bounds();
        let a = (3. * l + r) / 4.;
        let b = (l + 3. * r) / 4.;
        let cell = path.span_for([a, b]).unwrap().restrict(0, [a, b]).unwrap();
        for (order, expected) in [
            vec![a * a * a, a * a * b, a * b * b, b * b * b],
            vec![3. * a * a, 3. * a * b, 3. * b * b],
            vec![6. * a, 6. * b],
        ]
        .into_iter()
        .enumerate()
        {
            let row = cell.controls(order).unwrap();
            assert_eq!(row.len(), expected.len());
            for (bound, value) in row.zip(expected) {
                check(bound, value);
            }
        }
        for t in [l, a, b, r] {
            let [q, d, e] = span.point(0, t).unwrap();
            check(q, t * t * t);
            check(d, 3. * t * t);
            check(e, 6. * t);
            assert_eq!(span.point(1, t).unwrap(), [[0.; 2]; 3]);
        }
    }
}

#[test]
fn rounded_first_derivative_is_not_source_evidence() {
    let mut u = vec![0.; 4];
    u.extend((1..7).map(|j| j as f64 / 7.));
    u.extend([1.; 4]);
    let mut p = [0.; 10];
    p[..2].copy_from_slice(&[-1.776861332541534, -0.2987625001738503]);
    let path = CubicPath::from_row_major_radians(&u, [10, 1], &p, [0., 1.]).unwrap();
    let cell = path.spans()[0].restrict(0, [0., 1. / 16.]).unwrap();
    let [lo, hi] = cell.controls(1).unwrap().next().unwrap();
    let exact = |x| BigRational::from_float(x).unwrap();
    let slope = exact(3.) * (exact(p[1]) - exact(p[0])) / exact(u[4]);
    assert_ne!(slope, exact(31.040075479721363));
    assert!(exact(lo) <= slope && slope <= exact(hi));
}

#[test]
fn multiplicity_alone_sets_structural_continuity() {
    for m in 1..=4 {
        let mut u = vec![0.; 4];
        u.extend(vec![0.5; m]);
        u.extend([1.; 4]);
        let p: Vec<_> = (0..4 + m).map(|i| u[i + 1..i + 4].iter().sum()).collect();
        let path = CubicPath::from_row_major_radians(&u, [p.len(), 1], &p, [0., 1.]).unwrap();
        let left = path.span_for([0., 0.5]).unwrap();
        let right = path.span_for([0.5, 1.]).unwrap();
        assert_eq!(right.knot_index(), 3 + m);
        let join = left.join_after().unwrap();
        assert_eq!(join.multiplicity(), m);
        assert_eq!(right.join_after(), None);
        for order in 0..=3 {
            assert_eq!(join.continuous(order), m + order <= 3);
        }
        for span in [left, right] {
            let [q, d, e] = span.point(0, 0.5).unwrap();
            check(q, 1.5);
            check(d, 3.);
            check(e, 0.);
        }
    }
}

#[test]
fn selected_right_is_distinct_from_closed_left_trace() {
    let u = [0., 0., 0., 0., 0.5, 0.5, 0.5, 0.5, 1., 1., 1., 1.];
    let p = [0., 0., 0., 0., 1., 1., 1., 1.];
    let path = CubicPath::from_row_major_radians(&u, [8, 1], &p, [0., 1.]).unwrap();
    for (s, side, q) in [
        (0., Side::Right, 0.),
        (0.5f64.next_down(), Side::Interior, 0.),
        (0.5, Side::Right, 1.),
        (0.5f64.next_up(), Side::Interior, 1.),
        (1., Side::Left, 1.),
    ] {
        let (span, actual) = path.selected(s).unwrap();
        assert_eq!(actual, side);
        check(span.point(0, s).unwrap()[0], q);
    }
    let left = path.span_for([0.25, 0.5]).unwrap();
    assert_eq!(left.point(0, 0.5).unwrap()[0], [0.; 2]);
    assert!(path.span_for([0.25, 0.75]).is_err());
    for cell in [
        [0.5, 0.5],
        [0.5, 0.4],
        [-1., 0.],
        [0., 0.75],
        [0., f64::NAN],
    ] {
        assert!(left.restrict(0, cell).is_err());
    }
    assert!(left.jets(1).is_err());
    assert!(left.jets(0).unwrap().controls(3).is_err());
    for s in [f64::NAN, f64::INFINITY, -1., 2.] {
        assert!(path.selected(s).is_err());
        assert!(left.point(0, s).is_err());
    }
}

#[test]
fn invalid_sources_and_arithmetic_fail_closed() {
    let u = [0., 0., 0., 0., 1., 1., 1., 1.];
    let p = [1.; 4];
    let make = CubicPath::from_row_major_radians;
    for shape in [[3, 1], [4, 0], [4, 2], [usize::MAX, 1], [4, usize::MAX]] {
        assert!(make(&u, shape, &p, [0., 1.]).is_err());
    }
    for domain in [[0., 0.9], [0.1, 1.], [1., 0.], [0., f64::NAN]] {
        assert!(make(&u, [4, 1], &p, domain).is_err());
    }
    for (i, x) in [
        (0, -1.),
        (2, 0.1),
        (3, f64::NAN),
        (4, 0.),
        (7, f64::INFINITY),
    ] {
        let mut bad = u;
        bad[i] = x;
        assert!(make(&bad, [4, 1], &p, [0., 1.]).is_err());
    }
    for x in [f64::NAN, f64::INFINITY] {
        assert!(make(&u, [4, 1], &[x; 4], [0., 1.]).is_err());
    }
    let mut over = vec![0.; 4];
    over.extend([0.5; 5]);
    over.extend([1.; 4]);
    assert!(make(&over, [9, 1], &[1.; 9], [0., 1.]).is_err());
    assert!(make(&[1.; 8], [4, 1], &p, [1., 1.]).is_err());
    assert_eq!(
        make(&u, [4, 1], &[f64::MAX, -f64::MAX, 0., 0.], [0., 1.]).unwrap_err(),
        Error::Inconclusive
    );
}
