//! Deterministic acceleration-limited profiles for independent comparisons.
use chronopath::{
    barrier::Options,
    grid::{Endpoint::Left, Grid},
    physical::{Bounds, Row},
};
fn main() {
    for nodes in [&[0., 0.5, 1.][..], &[0., 0.25, 0.625, 1.][..]] {
        let n = nodes.len();
        let mut fixed = vec![None; n];
        fixed[0] = Some(0.);
        fixed[n - 1] = Some(0.);
        let mut grid = Grid::new(nodes, &fixed).unwrap();
        for i in 0..n - 1 {
            grid.add(
                i,
                Left,
                Row::new(1., 0., Bounds::new(-1., 1.).unwrap()).unwrap(),
            )
            .unwrap();
        }
        for mu in [0.1, 0.01, 0.001, 0.0001, 0.00001] {
            let p = grid
                .barrier(Options {
                    mu,
                    ..Options::default()
                })
                .unwrap();
            if std::env::args().nth(1).as_deref() == Some("--budget") {
                use chronopath::budget::Budget;
                for iterations in [0, 3, 100] {
                    let (s, b) = grid.barrier_budget(mu, iterations).unwrap();
                    let (met, gap) = match b {
                        Budget::Met(v) => (true, v),
                        Budget::BoundExceeded(v) => (false, v),
                        Budget::Unverified => panic!(),
                    };
                    println!(
                        "{n} {mu} {iterations} {met} {} {} {} {} {} {} {:?}",
                        s.mu,
                        s.seconds,
                        gap.barrier,
                        gap.finite_iteration,
                        gap.roundoff,
                        gap.total,
                        s.x
                    );
                }
                continue;
            }
            println!(
                "{} {mu} {:?} {} {} {} {} {} {} {} {} {:?}",
                n,
                p.status,
                p.iterations,
                p.backtracks,
                p.seconds,
                p.min_slack.unwrap(),
                p.residual_inf,
                p.scaled_residual,
                p.max_condition,
                p.max_linear_residual,
                p.x
            );
        }
    }
}
