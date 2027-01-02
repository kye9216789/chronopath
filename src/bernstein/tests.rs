use super::*;
use num_rational::BigRational as Q;
use num_traits::{One, Zero};

fn exact(x: f64) -> Q {
    Q::from_float(x).unwrap()
}

fn integer(n: usize) -> Q {
    Q::from_integer(n.into())
}

fn contains(Interval(lo, hi): Interval, expected: &Q) {
    assert!(
        exact(lo) <= *expected && *expected <= exact(hi),
        "{lo} .. {hi} missed {expected}"
    );
}

fn pascal(n: usize) -> Vec<Q> {
    let mut row = vec![Q::one()];
    for _ in 0..n {
        row.push(Q::one());
        for j in (1..row.len() - 1).rev() {
            row[j] = &row[j] + &row[j - 1];
        }
    }
    row
}

fn check_controls(p: &Bernstein, power: &[Q], origin: f64) -> Vec<f64> {
    let n = p.controls.len() - 1;
    assert!(power.len() <= n + 1);
    let binom = pascal(n);
    let [a, b] = p.span.map(|s| exact(s) - exact(origin));
    let [lo, hi] = p.hull();
    let mut widths = vec![];
    for (i, &bound) in p.controls.iter().enumerate() {
        let mut symmetric = vec![Q::one()];
        for j in 0..n {
            let x = if j < i { &b } else { &a };
            symmetric.push(Q::zero());
            for k in (1..symmetric.len()).rev() {
                symmetric[k] = &symmetric[k] + x * &symmetric[k - 1];
            }
        }
        let target: Q = power
            .iter()
            .enumerate()
            .map(|(j, c)| c * &symmetric[j] / &binom[j])
            .sum();
        contains(bound, &target);
        assert!(lo <= bound.0 && bound.1 <= hi);
        widths.push(bound.1 - bound.0);
    }
    widths
}

fn derivative(p: &[Q]) -> Vec<Q> {
    p.iter()
        .enumerate()
        .skip(1)
        .map(|(i, x)| integer(i) * x)
        .collect()
}

fn convolution(a: &[Q], b: &[Q]) -> Vec<Q> {
    let mut result = vec![Q::zero(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            result[i + j] += x * y;
        }
    }
    result
}

#[test]
fn binomial_ratios_are_enclosed_through_degree_limit() {
    let rows: Vec<_> = (0..=MAX_DEGREE).map(pascal).collect();
    for m in 0..=MAX_DEGREE {
        for n in 0..=MAX_DEGREE - m {
            for i in 0..=m {
                for j in 0..=n {
                    let weight = &rows[m][i] * &rows[n][j] / &rows[m + n][i + j];
                    contains(product_weight(m, i, n, j).unwrap(), &weight);
                }
            }
        }
    }
}

#[test]
fn exact_controls_on_shifted_restricted_spans() -> Result<()> {
    let mut widths = vec![];
    for n in 0..=8 {
        let coeffs: Vec<_> = (0..=n)
            .map(|k| (k as f64 + 0.1) * if k % 2 == 0 { 1. } else { -1. })
            .collect();
        for (origin, span, cut) in [
            (0., [-0.3, 0.7], 0.1),
            (2.1, [2.2, 2.9], 2.29),
            (1e6, [1e6, 1e6 + 0.125], 1e6 + 0.1),
        ] {
            let mut power: Vec<_> = coeffs.iter().copied().map(exact).collect();
            for order in 0..=2 {
                let p = Bernstein::from_power(&coeffs, origin, span, order)?;
                widths.extend(check_controls(&p, &power, origin));
                let (left, right) = p.split(cut)?;
                assert_eq!(left.span, [span[0], cut]);
                assert_eq!(right.span, [cut, span[1]]);
                assert_eq!(left.controls.last(), right.controls.first());
                widths.extend(check_controls(&left, &power, origin));
                widths.extend(check_controls(&right, &power, origin));
                power = derivative(&power);
                widths.extend(check_controls(&p.derivative()?, &power, origin));
            }
        }
    }
    widths.sort_by(f64::total_cmp);
    eprintln!(
        "{} control widths p95={:e} worst={:e}",
        widths.len(),
        widths[(95 * widths.len()).div_ceil(100) - 1],
        widths.last().unwrap()
    );
    Ok(())
}

#[test]
fn velocity_squared_and_acceleration_match_power_convolution() -> Result<()> {
    let span = [-0.1, 0.6];
    let q = [1e16, -0.2, 1.7, -2.1, 0.3, 0.7];
    let qs = Bernstein::from_power(&q, 0., span, 1)?;
    let qss = Bernstein::from_power(&q, 0., span, 2)?;
    let x = Bernstein::from_linear([0.2, 0.9], span)?;
    let u = x
        .derivative()?
        .product(&Bernstein::from_power(&[0.5], 0., span, 0)?)?;
    let speed2 = qs.product(&qs)?.product(&x)?;
    let acc = qss.product(&x)?.add(&qs.product(&u)?)?;
    let slope = (exact(0.9) - exact(0.2)) / (exact(span[1]) - exact(span[0]));
    let xp = [exact(0.2) - &slope * exact(span[0]), slope.clone()];
    let d = derivative(&q.map(exact));
    let v = convolution(&convolution(&d, &d), &xp);
    let mut a = convolution(&derivative(&d), &xp);
    for (y, z) in a.iter_mut().zip(&d) {
        *y += z * &slope / integer(2);
    }
    check_controls(&speed2, &v, 0.);
    check_controls(&acc, &a, 0.);
    check_controls(
        &speed2.add(&acc)?,
        &v.iter()
            .enumerate()
            .map(|(i, c)| c + a.get(i).cloned().unwrap_or_default())
            .collect::<Vec<_>>(),
        0.,
    );
    let (_, r) = acc.split(0.11)?;
    let (l, _) = r.split(0.59)?;
    check_controls(&l, &a, 0.);
    check_controls(&l.derivative()?, &derivative(&a), 0.);
    Ok(())
}

#[test]
fn hull_overshoot_is_not_a_witness_and_split_exposes_peak() -> Result<()> {
    let span = [0., 1.];
    let valley = Bernstein::from_power(&[0.25, -1., 1.], 0., span, 0)?;
    assert!(valley.hull()[0] < -0.2);
    let (a, b) = valley.split(0.5)?;
    for side in [a, b] {
        let [lo, hi] = side.hull();
        assert!(lo <= 0. && lo > -32. * f64::EPSILON && hi >= 0.25);
    }
    let spike = Bernstein::from_power(&[1., 0., -1e12], 0.1234567, span, 0)?;
    assert!(spike.controls[0].1 < 0. && spike.controls[2].1 < 0.);
    let (left, _) = spike.split(0.1234567)?;
    let peak = *left.controls.last().unwrap();
    contains(peak, &Q::one());
    assert!(peak.0 > 0.);
    Ok(())
}

#[test]
fn invalid_or_ambiguous_operations_fail_closed() -> Result<()> {
    let span = [0., 1.];
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for p in [
            Bernstein::from_power(&[x], 0., span, 1),
            Bernstein::from_power(&[0.], x, span, 0),
            Bernstein::from_linear([x, 0.], span),
            Bernstein::from_linear(span, [0., x]),
        ] {
            assert_eq!(p.unwrap_err(), Error::InvalidInput);
        }
    }
    for bad in [[0., 0.], [1., 0.]] {
        assert_eq!(
            Bernstein::from_power(&[1.], 0., bad, 0).unwrap_err(),
            Error::InvalidInput
        );
    }
    let p = Bernstein::from_linear(span, span)?;
    for s in [-1., 0., 1., 2., f64::NAN] {
        assert_eq!(p.split(s).unwrap_err(), Error::InvalidInput);
    }
    let q = Bernstein::from_linear(span, [0., 2.])?;
    assert_eq!(p.add(&q).unwrap_err(), Error::InvalidInput);
    assert_eq!(p.product(&q).unwrap_err(), Error::InvalidInput);
    assert_eq!(
        Bernstein::from_power(&[], 0., span, 0).unwrap_err(),
        Error::InvalidInput
    );
    assert_eq!(
        Bernstein::from_power(&[1.; MAX_DEGREE + 2], 0., span, 0).unwrap_err(),
        Error::UnsupportedDegree
    );
    assert_eq!(
        Bernstein::from_power(&[1.], 0., span, usize::MAX).unwrap_err(),
        Error::UnsupportedDegree
    );
    let max = Bernstein::from_power(&[1.; MAX_DEGREE + 1], 0., span, 0)?;
    assert_eq!(max.product(&p).unwrap_err(), Error::UnsupportedDegree);
    let huge = Bernstein::from_linear([f64::MAX, 0.], span)?;
    assert_eq!(huge.product(&huge).unwrap_err(), Error::Inconclusive);
    assert_eq!(huge.add(&huge).unwrap_err(), Error::Inconclusive);
    let tiny = f64::from_bits(1);
    let narrow = Bernstein::from_linear(span, [tiny, 2. * tiny])?;
    assert_eq!(narrow.derivative().unwrap_err(), Error::Inconclusive);
    let half = Interval::point(0.5)?;
    for x in [tiny, -tiny, f64::MIN_POSITIVE, -f64::MIN_POSITIVE] {
        contains(Interval::point(x)?.mul(half)?, &(exact(x) / integer(2)));
    }
    Ok(())
}

#[test]
fn restriction_preserves_parent_basis_and_constant_derivative() -> Result<()> {
    let parent = [-0.3, 1.2];
    for values in [[1., 0.], [0., 1.]] {
        let basis = Bernstein::from_linear(values, parent)?;
        let slope = (exact(values[1]) - exact(values[0])) / (exact(parent[1]) - exact(parent[0]));
        for span in [
            parent,
            [-0.3, 0.7],
            [0.2, 1.2],
            [0.2, 0.7],
            [-0.3, (-0.3_f64).next_up()],
        ] {
            let child = basis.restrict(span)?;
            assert_eq!(child.span, span);
            assert_eq!(child.controls().len(), 2);
            for ([lo, hi], s) in child.controls().zip(span) {
                contains(
                    Interval(lo, hi),
                    &(exact(values[0]) + &slope * (exact(s) - exact(parent[0]))),
                );
            }
            let d = basis.derivative()?.restrict(span)?;
            check_controls(&d, std::slice::from_ref(&slope), 0.);
            assert_eq!(d.derivative()?.hull(), [0., 0.]);
        }
        for bad in [[-0.4, 0.7], [0., 1.3], [0., 0.], [f64::NAN, 1.]] {
            assert_eq!(basis.restrict(bad).unwrap_err(), Error::InvalidInput);
        }
    }
    Ok(())
}

#[test]
fn supplied_derivative_bounds_keep_original_units() -> Result<()> {
    let span = [7., 7.25];
    let bounds = [[-3., -2.], [4., 5.]];
    let qs = Bernstein::from_controls(&bounds, span)?;
    assert!(qs.controls().eq(bounds));
    let child = qs.restrict([7.0625, 7.125])?;
    for a in bounds[0] {
        for b in bounds[1] {
            let slope = (exact(b) - exact(a)) * integer(4);
            check_controls(&child, &[exact(a), slope], 7.);
        }
    }
    let qss = Bernstein::from_controls(&[[24., 32.]], span)?;
    assert_eq!(qss.restrict([7.1, 7.2])?.hull(), [24., 32.]);
    for bad in [[1., 0.], [f64::NAN, 1.], [0., f64::INFINITY]] {
        assert_eq!(
            Bernstein::from_controls(&[bad], span).unwrap_err(),
            Error::InvalidInput
        );
    }
    assert_eq!(
        Bernstein::from_controls(&[], span).unwrap_err(),
        Error::InvalidInput
    );
    assert_eq!(
        Bernstein::from_controls(&[span; MAX_DEGREE + 2], span).unwrap_err(),
        Error::UnsupportedDegree
    );
    Ok(())
}
