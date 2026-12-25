use chronopath::{
    barrier::{implicit::*, *},
    grid::{Endpoint::Left, Grid},
    physical::*,
};
#[derive(Clone, Copy)]
struct Case(usize, f64, f64, f64, f64);
const CASES: [Case; 3] = [
    Case(95, 10., 1., 1., 1e-4),
    Case(75, 10., 1., 1., 1e-5),
    Case(95, 5., 0.25, 2., 1e-4),
];
impl Case {
    fn grid(self, stage: usize, t: f64) -> Grid {
        let Case(n, length, v, a, _) = self;
        let nodes: Vec<_> = (0..=n).map(|i| length * i as f64 / n as f64).collect();
        let mut fixed = vec![None; n + 1];
        fixed[0] = Some(0.);
        fixed[n] = Some(0.);
        let mut g = Grid::new(&nodes, &fixed).unwrap();
        for i in 0..n {
            g.add(
                i,
                Left,
                Row::new(
                    1.,
                    0.,
                    Bounds::new(-a, a + if stage == i { t } else { 0. }).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
            if i > 0 {
                g.add(
                    i,
                    Left,
                    Row::new(0., 1., Bounds::new(0., v).unwrap()).unwrap(),
                )
                .unwrap();
            }
        }
        g
    }
    fn op(self) -> Options {
        Options {
            mu: self.4,
            ..Options::default()
        }
    }
    fn forward(self, stage: usize, t: f64) -> Profile {
        let p = self
            .grid(stage, t)
            .barrier(Options {
                tolerance: 1e-11,
                ..self.op()
            })
            .unwrap();
        assert_eq!(p.status, Status::Converged);
        let s = |i: usize| self.1 * i as f64 / self.0 as f64;
        let u =
            p.x.windows(2)
                .enumerate()
                .map(|(i, w)| (w[1] - w[0]) / (2. * (s(i + 1) - s(i))))
                .collect();
        Profile {
            x: p.x,
            u,
            seconds: p.seconds,
        }
    }
}
fn flat(p: &Profile) -> impl Iterator<Item = f64> + '_ {
    p.x.iter().chain(&p.u).copied().chain([p.seconds])
}
#[test]
fn sparse() {
    let mut failures = 0;
    for c in CASES {
        let n = c.0;
        let g = c.grid(0, 0.);
        let l = g.linearize(c.op()).unwrap();
        let mut d = l.zeros();
        d.rows[0][3] = 1.;
        let mut w = Profile {
            x: vec![0.; n + 1],
            u: vec![0.; n],
            seconds: 0.,
        };
        w.x[1] = 1.;
        let x = l.vjp(&w).map(|p| p.rows[0][3]);
        w.x[1] = 0.;
        w.u[0] = 1.;
        let u = l.vjp(&w).map(|p| p.rows[0][3]);
        let j = l.jvp(&d).map(|p| (p.x[1], p.u[0], p.seconds));
        println!("N {n} cond {} x {x:?} u {u:?} j {j:?}", l.condition());
        if let (Ok(a), Ok(b), Ok((r, s, _))) = (x, u, j) {
            assert!((a - r).abs() < 1e-13 && (b - s).abs() < 1e-13);
        } else {
            failures += 1;
        }
    }
    assert_eq!(failures, 0);
}
#[test]
fn sweeps() {
    for c in CASES {
        let n = c.0;
        let g = c.grid(0, 0.);
        let l = g.linearize(c.op()).unwrap();
        for i in [0, n / 2, n - 1] {
            let idx = (2 * i).saturating_sub(1);
            let mut d = l.zeros();
            d.rows[idx][3] = 1.;
            let y = l.jvp(&d).unwrap();
            let mut w = Profile {
                x: vec![0.; n + 1],
                u: vec![0.; n],
                seconds: 0.,
            };
            w.u[i] = 1.;
            let adj = l.vjp(&w).unwrap().rows[idx][3];
            w.u[i] = 0.;
            let node = (i + 1).min(n - 1);
            w.x[node] = 1.;
            let state = l.vjp(&w).unwrap().rows[idx][3];
            let transpose = (adj - y.u[i]).abs().max((state - y.x[node]).abs());
            assert!(transpose < 1e-13);
            for h in [1e-4, 1e-5, 1e-6] {
                let a = c.forward(i, h);
                let b = c.forward(i, -h);
                let err = flat(&a)
                    .zip(flat(&b))
                    .zip(flat(&y))
                    .map(|((a, b), v)| ((a - b) / (2. * h) - v).abs())
                    .fold(0., f64::max);
                let loss = ((a.u[i] - b.u[i]) / (2. * h) - adj)
                    .abs()
                    .max(((a.x[node] - b.x[node]) / (2. * h) - state).abs());
                println!("{n} {i} {h:e} {err:e} {loss:e} {transpose:e}");
                assert!(err < 1e-8 && loss < 1e-8);
            }
        }
        let mut d = l.zeros();
        d.rows.fill([0., 0., 0., 1.]);
        let w = Profile {
            x: vec![0.; n + 1],
            u: vec![0.; n],
            seconds: 1.,
        };
        let t = l.vjp(&w).unwrap().rows.iter().map(|v| v[3]).sum::<f64>();
        assert!((l.jvp(&d).unwrap().seconds - t).abs() < 1e-11);
    }
}

#[test]
fn diagnostic_and_range() {
    let c = CASES[0];
    let g = c.grid(0, 0.);
    let op = Options {
        tolerance: 0.1,
        ..c.op()
    };
    let p = g.barrier(op).unwrap();
    assert_eq!(p.status, Status::Converged);
    assert!(p.scaled_residual > 1e-9);
    assert!(matches!(g.linearize(op), Err(Error::InsufficientAccuracy)));
    let l = g.linearize(c.op()).unwrap();
    let mut d = l.zeros();
    d.rows[0][3] = f64::from_bits(1);
    assert!(matches!(l.jvp(&d), Err(Error::Range)));
    d.rows[0][3] = f64::NAN;
    assert!(matches!(l.jvp(&d), Err(Error::Range)));
    let mut w = Profile {
        x: vec![0.; c.0 + 1],
        u: vec![0.; c.0],
        seconds: 0.,
    };
    w.u[0] = f64::from_bits(1);
    assert!(matches!(l.vjp(&w), Err(Error::Range)));
    // Only a very weak, inactive upper bound moves. Its derivative
    // times the smallest normal input cannot be exported as binary64.
    let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
    for hi in [1., 1e60] {
        g.add(
            0,
            chronopath::grid::Endpoint::Right,
            Row::new(0., 1., Bounds::new(-1., hi).unwrap()).unwrap(),
        )
        .unwrap();
    }
    let l = g.linearize(Options::default()).unwrap();
    let mut d = l.zeros();
    d.rows[1][3] = f64::MIN_POSITIVE;
    assert!(matches!(l.jvp(&d), Err(Error::Range)));
}
