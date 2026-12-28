use chronopath::{
    Error,
    grid::ReachGrid,
    reachability::{Interval, Status},
};
fn point(x: f64) -> Interval {
    Interval::new(x, x).unwrap()
}
#[test]
fn stops_and_zero_inertia() {
    let mut g = ReachGrid::new(&[0., 0.25, 0.5, 0.75, 1.]).unwrap();
    for i in 0..4 {
        g.add(i, 1., 0., -1., 1.).unwrap();
    }
    g.add(2, 0., 1., 0., 0.).unwrap();
    g.add(1, 0., 1., 0., 0.25).unwrap();
    let p = g.reachability(point(0.), point(0.)).unwrap();
    assert_eq!(p.x, [0., 0.25, 0., 0.5, 0.]);
    assert_eq!(p.u, [0.5, -0.5, 1., -1.]);
    assert_eq!(
        g.reachability(point(2.), point(0.)).unwrap().status,
        Status::Infeasible
    );
    assert_eq!(Interval::new(-1., -1.).unwrap_err(), Error::InvalidInput);
}
#[test]
fn coarse_greedy_is_suboptimal() {
    let mut g = ReachGrid::new(&[0., 1., 2., 3.]).unwrap();
    g.add(1, 0., 1., 0., 1.).unwrap();
    g.add(1, 2., 3., 0., 3.).unwrap();
    let p = g.reachability(point(0.), point(0.)).unwrap();
    assert_eq!(p.x, [0., 1., 1., 0.]);
    let feasible = 2. / 0.9f64.sqrt() + 2. / (0.9f64.sqrt() + 1.2f64.sqrt()) + 2. / 1.2f64.sqrt();
    assert!(p.seconds.unwrap() > feasible);
    println!("greedy {} alternative {feasible}", p.seconds.unwrap());
}
#[test]
fn infeasible_terminal() {
    let mut g = ReachGrid::new(&[0., 1.]).unwrap();
    g.add(1, 0., 1., 0., 0.5).unwrap();
    assert_eq!(
        g.reachability(point(0.), point(1.)).unwrap().status,
        Status::Infeasible
    );
    let g = ReachGrid::new(&[0., 1.]).unwrap();
    assert_eq!(
        g.reachability(point(0.), Interval::new(0., f64::INFINITY).unwrap())
            .unwrap()
            .status,
        Status::Unbounded
    );
}
#[test]
fn backward_boundary_roundoff() {
    let s: Vec<_> = (0..=25).map(|i| i as f64 * 0.04).collect();
    let mut g = ReachGrid::new(&s).unwrap();
    for i in 0..25 {
        g.add(i, 1., 0., -1., 1.).unwrap();
    }
    let p = g.reachability(point(0.), point(0.)).unwrap();
    for (&v, t) in p.x.iter().zip(s) {
        assert!((v - 2. * t.min(1. - t)).abs() < 1e-14);
    }
}
#[test]
fn greedy_stop_is_not_a_proof_of_infeasibility() {
    let mut g = ReachGrid::new(&[0., 1., 2., 3.]).unwrap();
    g.add(1, 2., 2., 0., 1.).unwrap();
    assert_eq!(
        g.reachability(point(0.), point(0.)).unwrap().status,
        Status::GreedyStop
    );
}

#[test]
fn positive_stage_time_must_be_representable() {
    let g = ReachGrid::new(&[0., f64::from_bits(1)]).unwrap();
    assert_eq!(
        g.reachability(point(16.), point(16.)).unwrap().status,
        Status::UnresolvedPredicate
    );
    let g = ReachGrid::new(&[0., f64::MIN_POSITIVE / 2.]).unwrap();
    assert_eq!(
        g.reachability(point(16.), point(16.)).unwrap().seconds,
        Some(f64::MIN_POSITIVE / 8.)
    );
    let g = ReachGrid::new(&[0., f64::MIN_POSITIVE]).unwrap();
    assert_eq!(
        g.reachability(point(1.), point(1.))
            .unwrap()
            .seconds
            .unwrap(),
        f64::MIN_POSITIVE
    );
}
