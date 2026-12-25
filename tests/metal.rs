#![cfg(all(feature = "metal", target_os = "macos"))]
use chronopath::{
    barrier::Options,
    grid::{Endpoint::*, Grid},
    metal::*,
    physical::*,
};
fn grid(n: usize, a: f64) -> Grid {
    let nodes: Vec<_> = (0..=n).map(|i| i as f64 / n as f64).collect();
    let mut f = vec![None; n + 1];
    f[0] = Some(0.);
    f[n] = Some(0.);
    let mut g = Grid::new(&nodes, &f).unwrap();
    for i in 0..n {
        g.add(
            i,
            Left,
            Row::new(
                1.,
                0.,
                Bounds::new(-1., if i == 0 { a } else { 1. }).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    }
    g
}
#[test]
fn forward() {
    let gpu = Metal::new().unwrap();
    println!("{} {}", gpu.name, gpu.recommended_bytes);
    for (n, b) in [(2, 1), (8, 5), (16, 32), (32, 4)] {
        let grids: Vec<_> = (0..b).map(|i| grid(n, 1. + (i % 4) as f64 / 16.)).collect();
        let mut mu = vec![0.02; b];
        if b > 1 {
            mu[1] = f64::NAN;
        }
        let batch = gpu.solve(&grids, &mu).unwrap();
        let (mut dx, mut dt, mut res) = (0f64, 0f64, 0f64);
        for (i, y) in batch.results().iter().enumerate() {
            if i == 1 {
                assert!(matches!(y, Err(Error::Unsupported)));
                continue;
            }
            let y = y.as_ref().unwrap();
            let p = grids[i]
                .barrier(Options {
                    mu: mu[i],
                    ..Options::default()
                })
                .unwrap();
            for (x, z) in y.x.iter().zip(p.x) {
                dx = dx.max((x - z).abs());
            }
            for (j, w) in y.x.windows(2).enumerate() {
                for r in grids[i].stage(j).unwrap() {
                    assert!(r.bounds().contains(r.value(w[0], w[1]).unwrap()));
                }
            }
            dt = dt.max((p.seconds - y.seconds).abs());
            res = res.max(y.residual);
        }
        println!(
            "N={n} B={b} dx={dx:e} dt={dt:e} res={res:e} {:?}",
            batch.timing
        );
        assert!(dx < 1e-4 && dt < 1e-4 && res < 1e-4);
    }
}

#[test]
fn mixed_rows_and_status() {
    let gpu = Metal::new().unwrap();
    let mut g = Grid::new(&[0., 0.25, 0.625, 1.], &[Some(0.25), None, None, Some(0.)]).unwrap();
    for i in 0..3 {
        g.add(
            i,
            Left,
            Row::new(1., 0., Bounds::new(-2., 2.).unwrap()).unwrap(),
        )
        .unwrap();
    }
    g.add(
        0,
        Right,
        Row::new(0., 1., Bounds::new(0., 1.).unwrap()).unwrap(),
    )
    .unwrap();
    g.add(
        1,
        Right,
        Row::new(-0.5, 0.75, Bounds::new(-0.3, 0.9).unwrap()).unwrap(),
    )
    .unwrap();
    let bad = Grid::new(&[0., 0.25, 0.625, 1.], &[Some(0.), None, None, Some(0.)]).unwrap();
    let b = gpu
        .solve(
            &[g.clone(), bad, g.clone(), g.clone()],
            &[0.03, 0.03, 1e-50, 0.03],
        )
        .unwrap();
    let p = b.results()[0].as_ref().unwrap();
    assert_eq!(p.x, b.results()[3].as_ref().unwrap().x);
    for i in [1, 2] {
        assert!(matches!(b.results()[i], Err(Error::Unsupported)));
    }
    let cpu = g
        .barrier(Options {
            mu: 0.03,
            ..Options::default()
        })
        .unwrap();
    assert!((cpu.seconds - p.seconds).abs() < 1e-4);
    assert!(gpu.solve(&[g, grid(2, 1.)], &[0.03; 2]).is_err());
}
