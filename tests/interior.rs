use chronopath::{
    grid::{Endpoint::*, Grid},
    interior::PhaseFailure::*,
    physical::*,
};
fn band(l: f64, h: f64) -> Row {
    Row::new(0., 1., Bounds::new(l, h).unwrap()).unwrap()
}
#[test]
fn distinguish_closure() {
    for (lower, upper, status) in [
        (1., 1., BoundaryOnly),
        (1.1, 1., Infeasible),
        (1., 1f64.next_up(), Unresolved),
    ] {
        let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
        g.add(0, Right, band(lower, 2.)).unwrap();
        g.add(1, Left, band(0., upper)).unwrap();
        assert_eq!(g.phase_one().unwrap_err(), status);
    }
}
#[test]
fn coupled_witness() {
    let mut g = Grid::new(&[0., 0.25, 0.75, 1.], &[Some(0.), None, None, Some(0.)]).unwrap();
    for i in 0..3 {
        g.add(
            i,
            Left,
            Row::new(1., 0., Bounds::new(-1., 1.).unwrap()).unwrap(),
        )
        .unwrap();
    }
    let p = g.phase_one().unwrap();
    assert_eq!(p.x, [0., 0.25, 0.25, 0.]);
    assert_eq!(p.min_slack, Some(0.25));
    assert_eq!(p.inequalities, 8);
    g.add(
        1,
        Left,
        Row::new(1., 0., Bounds::new(0., 0.).unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(g.phase_one().unwrap_err(), BoundaryOnly);
}
#[test]
fn constants() {
    let mut g = Grid::new(&[0., 1.], &[Some(1.), None]).unwrap();
    g.add(0, Left, band(0., 1.)).unwrap();
    assert_eq!(g.phase_one().unwrap().inequalities, 1);
    g.add(0, Left, band(2., 3.)).unwrap();
    assert_eq!(g.phase_one().unwrap_err(), Infeasible);
}
