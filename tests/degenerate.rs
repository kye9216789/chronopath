use chronopath::{
    Error,
    barrier::*,
    budget::Budget,
    grid::{Endpoint::*, Grid},
    interior::PhaseFailure,
    physical::*,
};
fn row(a: f64, b: f64, lo: f64, hi: f64) -> Row {
    Row::new(a, b, Bounds::new(lo, hi).unwrap()).unwrap()
}

#[test]
fn duplicates_count_and_scale() {
    for k in [1, 2, 10] {
        let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
        for j in 0..k {
            let s = if j % 2 == 0 { 1. } else { 8. };
            g.add(0, Right, row(0., s, -s, s)).unwrap();
        }
        let p = g.barrier(Options::default()).unwrap();
        let z = p.x[1];
        let mu = p.mu;
        assert_eq!(p.inequalities, 2 * k + 1);
        let residual = -z.powf(-1.5) + mu * (k as f64 * 2. * z / (1. - z * z) - 1. / z);
        println!("copies {k} x {z} residual {residual:e}");
        assert!(z > 0. && z < 1. && residual.abs() < 1e-8);
        assert!(matches!(g.assess(&p, 0.1), Budget::Met(_)));
    }
}
#[test]
fn representable_sliver() {
    let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
    let mid = 1f64.next_up();
    g.add(0, Right, row(0., 1., 1., mid.next_up())).unwrap();
    let p = g.barrier(Options::default()).unwrap();
    assert_eq!(p.x[1], mid);
    assert!(p.min_slack.unwrap() > 0.);
    g.add(1, Left, row(0., 1., 1., 1.)).unwrap();
    assert_eq!(
        g.barrier(Options::default()).unwrap_err(),
        Failure::Phase(PhaseFailure::BoundaryOnly)
    );
}
#[test]
fn stops_and_constants() {
    let mut g = Grid::new(
        &[0., 0.5, 1., 1.5, 2.],
        &[Some(0.), None, Some(0.), None, Some(0.)],
    )
    .unwrap();
    for i in 0..4 {
        g.add(i, Left, row(1., 0., -1., 1.)).unwrap();
    }
    g.add(2, Left, row(0., 1., 0., 0.)).unwrap();
    let p = g.barrier(Options::default()).unwrap();
    assert_eq!(p.inequalities, 10);
    assert_eq!(p.x[2], 0.);
    assert_eq!(p.x[1], p.x[3]);
    assert!(Grid::new(&[0., 1.], &[Some(0.), Some(0.)]).is_err());
    let mut fixed = Grid::new(&[0., 1.], &[Some(0.), Some(4.)]).unwrap();
    fixed.add(0, Left, row(1., 0., 2., 2.)).unwrap();
    let (p, b) = fixed.barrier_budget(1e-12, 1).unwrap();
    assert_eq!(p.inequalities, 0);
    assert_eq!(p.seconds, 1.);
    assert!(matches!(b, Budget::Met(_)));
    assert_eq!(
        fixed.add(0, Left, row(1., 0., -1., 1.)),
        Err(Error::Infeasible)
    );
}
#[test]
fn physical_cancellation_in_constant() {
    let mut g = Grid::new(&[0., 0.5], &[None, Some(1.)]).unwrap();
    g.add(0, Left, row(0., 1., 1e18, 2e18)).unwrap();
    // Algebraically u+x_left=x_right. Rounded u loses the unit entirely.
    g.add(0, Left, row(1., 1., 1., 1.)).unwrap();
    assert!(g.barrier(Options::default()).is_err());
}
#[test]
fn equivalent_units_and_failure() {
    let mut reference = None;
    for scale in [1., 1e-60, 1e60] {
        let length: f64 = scale;
        let mut grid = Grid::new(
            &[0., 0.5 * length.sqrt(), length.sqrt()],
            &[Some(0.), None, Some(0.)],
        )
        .unwrap();
        grid.add(0, Right, row(0., 1., -scale, scale)).unwrap();
        let p = grid.barrier(Options::default()).unwrap();
        let normalized = p.x[1] / scale;
        let err = (normalized - *reference.get_or_insert(normalized)).abs();
        println!("scale {scale:e} normalized {normalized} error {err:e}");
        assert!(err < 1e-10);
        assert!(matches!(grid.assess(&p, 0.01), Budget::Met(_)));
    }
    for scale in [1e-250, 1e250] {
        let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
        g.add(0, Right, row(0., 1., -scale, scale)).unwrap();
        assert!(g.barrier(Options::default()).is_err());
    }
}

#[test]
fn unrepresentable_control_even_without_rows() {
    let g = Grid::new(&[0., 1.5e-307], &[Some(0.), Some(100.)]).unwrap();
    assert_eq!(g.phase_one().unwrap_err(), PhaseFailure::Unresolved);
}
