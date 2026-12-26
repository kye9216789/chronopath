use chronopath::{
    barrier::{
        Options,
        implicit::{Parameters, Profile},
    },
    grid::{Endpoint, Grid},
    metal::Metal,
    physical::{Bounds, Row},
};
use std::{
    hint::black_box,
    io::{self, BufRead},
    time::Instant,
};

fn measure<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let start = Instant::now();
    let value = black_box(f());
    (value, start.elapsed().as_secs_f64() * 1000.)
}

fn main() {
    let (engine, init) = measure(|| Metal::new().unwrap());
    println!("{init}");
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut fields = line.split_whitespace();
        let n: usize = fields.next().unwrap().parse().unwrap();
        let b: usize = fields.next().unwrap().parse().unwrap();
        let k: usize = fields.next().unwrap().parse().unwrap();
        let mu: f64 = fields.next().unwrap().parse().unwrap();
        let nodes: Vec<_> = (0..=n).map(|i| i as f64 / n as f64).collect();
        let mut stops = vec![None; n + 1];
        stops[0] = Some(0.);
        stops[n] = Some(0.);
        let mut number = || fields.next().unwrap().parse::<f64>().unwrap();
        let grids: Vec<_> = (0..b)
            .map(|_| {
                let mut grid = Grid::new(&nodes, &stops).unwrap();
                for i in 0..n * k {
                    let row =
                        Row::new(number(), number(), Bounds::new(number(), number()).unwrap())
                            .unwrap();
                    let endpoint = if k == 21 && i < k {
                        Endpoint::Right
                    } else {
                        Endpoint::Left
                    };
                    grid.add(i / k, endpoint, row).unwrap();
                }
                grid
            })
            .collect();
        assert!(fields.next().is_none());
        let options = Options {
            mu,
            ..Options::default()
        };
        let mut direction = Parameters {
            fixed: vec![0.; n + 1],
            rows: vec![[0.; 4]; n * k],
        };
        direction.rows[0][3] = 1.;
        let loss = Profile {
            x: vec![0.; n + 1],
            u: vec![0.; n],
            seconds: 1.,
        };
        let directions = vec![direction.clone(); b];
        let losses = vec![loss.clone(); b];
        let mus = vec![mu; b];
        let (forward, f) = measure(|| grids.iter().map(|g| g.barrier(options)).collect::<Vec<_>>());
        let (linear, l) = measure(|| {
            grids
                .iter()
                .map(|g| g.linearize(options))
                .collect::<Vec<_>>()
        });
        let (j, jt) = measure(|| {
            linear
                .iter()
                .map(|p| p.as_ref().ok()?.jvp(&direction).ok())
                .collect::<Vec<_>>()
        });
        let (v, vt) = measure(|| {
            linear
                .iter()
                .map(|p| p.as_ref().ok()?.vjp(&loss).ok())
                .collect::<Vec<_>>()
        });
        let (batch, wall) = measure(|| engine.solve(&grids, &mus).unwrap());
        let (dj, jw) = measure(|| batch.jvp(&directions).unwrap());
        let (dv, vw) = measure(|| batch.vjp(&losses).unwrap());
        let mut metrics = vec![f, l, jt, vt, wall, jw, vw];
        for t in [&batch.timing, &dj.timing, &dv.timing] {
            metrics.extend([
                1000. * t.device_seconds,
                t.upload as f64,
                t.readback as f64,
                t.buffer_bytes as f64,
            ]);
        }
        metrics.extend([
            forward.iter().filter(|p| !matches!(p, Ok(s) if s.status == chronopath::barrier::Status::Converged)).count(),
            linear.iter().filter(|p| p.is_err()).count(),
            j.iter().filter(|p| p.is_none()).count(),v.iter().filter(|p| p.is_none()).count(),
            batch.results().iter().filter(|p| p.is_err()).count(),
            dj.results.iter().filter(|p| p.is_err()).count(),
            dv.results.iter().filter(|p| p.is_err()).count(),
        ].map(|x| x as f64));
        println!("{metrics:?}");
    }
}
