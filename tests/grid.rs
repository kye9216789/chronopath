use chronopath::{
    Error,
    grid::{Endpoint::*, Grid},
    physical::*,
};
fn row(a: f64, b: f64) -> Row {
    Row::new(a, b, Bounds::new(-4., 4.).unwrap()).unwrap()
}
#[test]
fn eliminate_controls() {
    let s = [0., 1e-12, 0.125, 0.9, 1., 2.];
    let mut g = Grid::new(&s, &[Some(0.), None, None, Some(0.), None, Some(1.)]).unwrap();
    let x = g.expand(&[1e-12, 0.25, 0.1]).unwrap();
    let mut worst = 0f64;
    for i in 0..s.len() - 1 {
        let u = (x[i + 1] - x[i]) / (2. * (s[i + 1] - s[i]));
        for side in [Left, Right] {
            g.add(i, side, row(-1.75, 0.3)).unwrap();
        }
        for (j, c) in g.stage(i).unwrap().iter().enumerate() {
            let expected = -1.75 * u + 0.3 * x[i + j];
            let (a, b) = c.coefficients().unwrap();
            for y in [c.value(x[i], x[i + 1]).unwrap(), a * x[i] + b * x[i + 1]] {
                worst = worst.max((y - expected).abs());
            }
        }
    }
    println!("max equation error {worst:e}");
    assert!(worst < 1e-13);
    assert!(g.expand(&[1.]).is_err());
    assert!(g.add(8, Left, row(1., 0.)).is_err());
}
#[test]
fn short_step_and_fixed() {
    let mut g = Grid::new(&[0., 1e-20], &[Some(1.), Some(1.)]).unwrap();
    g.add(0, Left, row(1., 1.)).unwrap();
    let c = g.stage(0).unwrap()[0];
    assert_eq!(c.value(1., 1.).unwrap(), 1.);
    assert_eq!(c.coefficients(), Err(Error::Numerical));
    assert_eq!(g.add(0, Right, row(0., 5.)), Err(Error::Infeasible));
    for nodes in [[0., 0.], [1., 0.], [0., f64::NAN]] {
        assert!(Grid::new(&nodes, &[None, None]).is_err());
    }
    assert!(Grid::new(&[0., 1.], &[Some(0.), Some(0.)]).is_err());
    assert!(Grid::new(&[0., 1.], &[None, Some(-1.)]).is_err());
}

#[test]
fn fixed_pair_decisions_match_rationals_at_both_bounds() {
    use num_rational::BigRational;
    let q = |v| BigRational::from_float(v).unwrap();
    for step in [0.1, 0.1f64.next_up(), 0.1f64.next_down()] {
        let (l, r) = (0.7f64, 0.8f64);
        for (at, state) in [(Left, l), (Right, r)] {
            let exact = (q(r) - q(l)) / q(2. * step) + q(0.3) * q(state);
            let y = (r - l) / (2. * step) + 0.3 * state;
            for bound in [y.next_down(), y, y.next_up()] {
                for (lo, hi) in [(-1., bound), (bound, 2.)] {
                    let mut g = Grid::new(&[0., step], &[Some(l), Some(r)]).unwrap();
                    let row = Row::new(1., 0.3, Bounds::new(lo, hi).unwrap()).unwrap();
                    let valid = q(lo) <= exact && exact <= q(hi);
                    assert_eq!(
                        g.add(0, at, row),
                        if valid {
                            Ok(())
                        } else {
                            Err(Error::Infeasible)
                        }
                    );
                    assert_eq!(g.stage(0).unwrap().len(), usize::from(valid));
                }
            }
        }
    }
}
