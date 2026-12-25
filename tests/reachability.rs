use chronopath::{
    Error,
    grid::{Endpoint::*, Grid},
    physical::*,
};
fn row(a: f64, b: f64, l: f64, h: f64) -> Row {
    Row::new(a, b, Bounds::new(l, h).unwrap()).unwrap()
}
#[test]
fn stops_and_zero_inertia() {
    let mut g = Grid::new(
        &[0., 0.25, 0.5, 0.75, 1.],
        &[None, None, Some(0.), None, Some(0.)],
    )
    .unwrap();
    for i in 0..4 {
        g.add(i, Left, row(1., 0., -1., 1.)).unwrap();
    }
    g.add(0, Right, row(0., 1., 0., 0.25)).unwrap();
    let p = g.solve(0.).unwrap();
    assert_eq!(p.x, [0., 0.25, 0., 0.5, 0.]);
    assert_eq!(p.u, [0.5, -0.5, 1., -1.]);
    assert_eq!(g.solve(2.).unwrap_err(), Error::Infeasible);
    assert_eq!(g.solve(-1.).unwrap_err(), Error::InvalidInput);
}
#[test]
fn coarse_greedy_is_suboptimal() {
    let mut g = Grid::new(&[0., 1., 2., 3.], &[None, None, None, Some(0.)]).unwrap();
    g.add(1, Left, row(0., 1., 0., 1.)).unwrap();
    g.add(1, Left, row(2., 3., 0., 3.)).unwrap(); // 2x1+x2 <= 3
    let p = g.solve(0.).unwrap();
    assert_eq!(p.x, [0., 1., 1., 0.]);
    let feasible = 2. / 0.9f64.sqrt() + 2. / (0.9f64.sqrt() + 1.2f64.sqrt()) + 2. / 1.2f64.sqrt();
    assert!(p.seconds > feasible);
    println!("greedy {} alternative {feasible}", p.seconds);
}
#[test]
fn infeasible_terminal() {
    let mut g = Grid::new(&[0., 1.], &[None, Some(1.)]).unwrap();
    g.add(0, Right, row(0., 1., 0., 0.5)).unwrap();
    assert_eq!(g.controllable().unwrap_err(), Error::Infeasible);
    let g = Grid::new(&[0., 1.], &[None, None]).unwrap();
    assert_eq!(g.solve(0.).unwrap_err(), Error::InvalidInput);
}
#[test]
fn backward_boundary_roundoff() {
    let s: Vec<_> = (0..=25).map(|i| i as f64 * 0.04).collect();
    let mut fixed = vec![None; 26];
    fixed[25] = Some(0.);
    let mut g = Grid::new(&s, &fixed).unwrap();
    for i in 0..25 {
        g.add(i, Left, row(1., 0., -1., 1.)).unwrap();
    }
    let p = g.solve(0.).unwrap();
    for (&v, t) in p.x.iter().zip(s) {
        assert!((v - 2. * t.min(1. - t)).abs() < 1e-14);
    }
}
#[test]
fn greedy_stop_is_not_a_proof_of_infeasibility() {
    let mut g = Grid::new(&[0., 1., 2., 3.], &[None, None, None, Some(0.)]).unwrap();
    g.add(1, Left, row(2., 2., 0., 1.)).unwrap(); // x1+x2 <= 1, e.g. (0.5,0.5)
    assert_eq!(g.solve(0.).unwrap_err(), Error::GreedyStop);
}

#[test]
fn positive_stage_time_must_be_representable() {
    for step in [f64::from_bits(1), f64::MIN_POSITIVE / 2.] {
        let g = Grid::new(&[0., step], &[Some(16.), Some(16.)]).unwrap();
        assert_eq!(g.solve(16.).unwrap_err(), Error::Numerical);
    }
    let g = Grid::new(&[0., f64::MIN_POSITIVE], &[Some(1.), Some(1.)]).unwrap();
    assert_eq!(g.solve(1.).unwrap().seconds, f64::MIN_POSITIVE);
}
