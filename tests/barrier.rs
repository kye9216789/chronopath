use chronopath::{
    barrier::*,
    grid::{Endpoint::*, Grid},
    physical::*,
};
fn example() -> Grid {
    let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
    for i in 0..2 {
        g.add(
            i,
            Left,
            Row::new(1., 0., Bounds::new(-1., 1.).unwrap()).unwrap(),
        )
        .unwrap();
    }
    g
}
#[test]
fn scalar() {
    let g = example();
    let p = g.barrier(Options::default()).unwrap();
    assert_eq!(p.status, Status::Converged);
    assert_eq!(p.inequalities, 5);
    let z = p.x[1];
    let residual = -z.powf(-1.5) + p.mu * (2. / (1. - z) - 2. / (1. + z) - 1. / z);
    assert!(residual.abs() < 1e-8);
    assert!(p.min_slack.unwrap() > 0.);
    assert!(p.backtracks > 0);
    assert_eq!(
        g.barrier(Options {
            max_iterations: 0,
            ..Options::default()
        })
        .unwrap()
        .status,
        Status::IterationLimit
    );
}
#[test]
fn invalid() {
    let g = example();
    assert_eq!(
        g.barrier(Options {
            mu: 0.,
            ..Options::default()
        })
        .unwrap_err(),
        Failure::InvalidOptions
    );
    let g = Grid::new(&[0., 1.], &[Some(0.), None]).unwrap();
    assert_eq!(
        g.barrier(Options::default()).unwrap_err(),
        Failure::Unbounded
    );
}
