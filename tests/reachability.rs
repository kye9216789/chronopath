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

#[test]
fn redundant_successor_cap_preserves_greedy_quality() {
    for cap in [0.375, 0.5, 1., 2., 2f64.powi(52)] {
        for narrow in [false, true] {
            let mut g = ReachGrid::new(&[0., 0.5, 1., 1.5]).unwrap();
            g.add(1, 0., 1., 0., 1.).unwrap();
            g.add(1, 3., 3., f64::NEG_INFINITY, 1.).unwrap();
            if narrow {
                let e = 2f64.powi(-51);
                g.add(1, 3., 3. - e, 1. - e, f64::INFINITY).unwrap();
            } else {
                g.add(1, 3., 0., -2., f64::INFINITY).unwrap();
            }
            g.add(2, 0., 1., 0., cap).unwrap();
            let r = g.reachability(point(0.), point(0.)).unwrap();
            if narrow {
                assert_eq!(r.status, Status::UnresolvedPredicate);
                assert!(r.x.is_empty() && r.seconds.is_none());
            } else {
                assert_eq!(r.status, Status::Ok);
                assert_eq!(r.x, [0., 1f64.next_down(), 1. / 3., 0.]);
            }
        }
    }
}

#[test]
fn inexact_subnormal_greedy_control_allows_exact_cruise() {
    let mut g = ReachGrid::new(&[0., 0.5]).unwrap();
    g.add(0, 3., 0., 0., 1e-310).unwrap();
    let r = g
        .reachability(point(1.), Interval::new(0., 2.).unwrap())
        .unwrap();
    assert_eq!(r.status, Status::Ok);
    assert_eq!(r.x, [1., 1.]);
    assert_eq!(r.u, [0.]);
}

#[test]
fn right_endpoint_projection_keeps_exact_coefficients_and_bounds() {
    use chronopath::{
        grid::{Endpoint, Grid},
        physical::{Bounds, Row},
    };
    for (a, b, bound, end) in [(1., 2f64.powi(54), 0., 0.), (0., 3., 1., 1. / 3.)] {
        let mut g = Grid::new(&[0., 0.5], &[None, Some(end)]).unwrap();
        let row = Row::new(a, b, Bounds::new(bound, bound).unwrap()).unwrap();
        g.add(0, Endpoint::Right, row).unwrap();
        let r = g.reachability(point(1.), point(end)).unwrap();
        assert_eq!(r.status, Status::Infeasible);
        assert!(r.seconds.is_none());
    }
}
