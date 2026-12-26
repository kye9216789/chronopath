//! Validation fixture. Emit products for coordinate and mixed directions.
use chronopath::{
    barrier::{implicit::*, *},
    grid::{Endpoint::*, Grid},
    physical::*,
};
fn scalar() {
    for mu in [0.01, 0.001, 0.0001] {
        for p in [0.95, 1f64.next_down(), 1., 1f64.next_up(), 1.05] {
            let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
            for hi in [1., p] {
                g.add(
                    0,
                    Right,
                    Row::new(0., 1., Bounds::new(-1., hi).unwrap()).unwrap(),
                )
                .unwrap();
            }
            let l = g
                .linearize(Options {
                    mu,
                    tolerance: 1e-11,
                    ..Options::default()
                })
                .unwrap();
            let mut d = l.zeros();
            d.rows[1][3] = 1.;
            let j = l.jvp(&d).unwrap();
            let w = Profile {
                x: vec![0., 0.7, 0.],
                u: vec![0.1, -0.2],
                seconds: 1.3,
            };
            println!(
                "{:?}",
                [
                    mu,
                    p,
                    l.solution().x[1],
                    j.x[1],
                    j.seconds,
                    l.vjp(&w).unwrap().rows[1][3]
                ]
            );
        }
    }
}
fn main() {
    if std::env::args().nth(1).as_deref() == Some("scalar") {
        return scalar();
    }
    let mut g = Grid::new(&[0., 0.3, 0.85, 1.5], &[Some(0.25), None, None, Some(0.36)]).unwrap();
    for (i, [a, b, l, r]) in [[1., 0., -1., 1.], [1., 0.2, -1., 1.2], [1., 0., -1., 1.]]
        .into_iter()
        .enumerate()
    {
        g.add(
            i,
            if i == 1 { Right } else { Left },
            Row::new(a, b, Bounds::new(l, r).unwrap()).unwrap(),
        )
        .unwrap();
    }
    let op = Options {
        mu: 0.05,
        tolerance: 1e-12,
        ..Options::default()
    };
    let lin = g.linearize(op).unwrap();
    let w = Profile {
        x: vec![0.3, -0.1, 0.9, -0.6],
        u: vec![-0.5, 1.2, 0.3],
        seconds: 1.4,
    };
    let v = lin.vjp(&w).unwrap();
    let mut grad = vec![v.fixed[0], v.fixed[3]];
    grad.extend(v.rows.iter().flatten());
    println!("{grad:?}");
    for line in std::io::stdin().lines() {
        let a: Vec<f64> = line
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let mut d = lin.zeros();
        d.fixed[0] = a[0];
        d.fixed[3] = a[1];
        for (r, chunk) in d.rows.iter_mut().zip(a[2..].as_chunks::<4>().0) {
            r.copy_from_slice(chunk);
        }
        let p = lin.jvp(&d).unwrap();
        let mut y = p.x;
        y.extend(p.u);
        y.push(p.seconds);
        println!("{y:?}");
    }
}
