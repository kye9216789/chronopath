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

use chronopath::barrier::implicit::{Parameters, Profile};
fn flat(y: &Profile) -> impl Iterator<Item = f64> + '_ {
    y.x.iter().chain(&y.u).copied().chain([y.seconds])
}
fn params(d: &Parameters) -> impl Iterator<Item = f64> + '_ {
    d.fixed.iter().chain(d.rows.iter().flatten()).copied()
}
#[test]
fn products() {
    let gpu = Metal::new().unwrap();
    for n in [2, 8, 16, 32] {
        let g = grid(n, 1.);
        let cpu = g
            .linearize(Options {
                mu: 0.02,
                ..Options::default()
            })
            .unwrap();
        let batch = gpu
            .solve(&vec![g.clone(); 4], &[0.02, 0.02, f64::NAN, 0.02])
            .unwrap();
        let mut d = vec![cpu.zeros(); 4];
        d[0].rows[0][3] = 1.;
        d[1].rows.fill([0.1, 0.2, -0.3, 0.4]);
        d[3].rows[0][0] = f64::NAN;
        let mut w = vec![
            Profile {
                x: vec![0.; n + 1],
                u: vec![0.; n],
                seconds: 0.
            };
            4
        ];
        w[0].x[1] = 1.;
        w[0].u[0] = 0.25;
        w[1].seconds = 1.;
        w[1].u.fill(0.2);
        w[3].seconds = f64::NAN;
        let j = batch.jvp(&d).unwrap();
        let v = batch.vjp(&w).unwrap();
        for i in [2, 3] {
            assert!(j.results[i].is_err() && v.results[i].is_err())
        }
        for i in 0..2 {
            let a = j.results[i].as_ref().unwrap();
            let b = v.results[i].as_ref().unwrap();
            let dj = flat(a)
                .zip(flat(&cpu.jvp(&d[i]).unwrap()))
                .map(|(x, y)| (x - y).abs())
                .fold(0., f64::max);
            let dv = params(b)
                .zip(params(&cpu.vjp(&w[i]).unwrap()))
                .map(|(x, y)| (x - y).abs())
                .fold(0., f64::max);
            let adj = (flat(a).zip(flat(&w[i])).map(|(x, y)| x * y).sum::<f64>()
                - params(b)
                    .zip(params(&d[i]))
                    .map(|(x, y)| x * y)
                    .sum::<f64>())
            .abs();
            println!("n={n} i={i} dj={dj:e} dv={dv:e} adj={adj:e}");
            assert!(dj < 5e-4 && dv < 5e-4 && adj < 1e-4);
        }
        assert_eq!(
            batch.jvp(&d).unwrap().results[0].as_ref().unwrap().x,
            j.results[0].as_ref().unwrap().x
        );
    }
}

fn perturbed(t: f64) -> Grid {
    let mut g = Grid::new(
        &[0., 0.25, 0.625, 1.],
        &[Some(0.25 + 0.25 * t), None, None, Some(0.5 - 0.125 * t)],
    )
    .unwrap();
    for i in 0..3 {
        let a = if i == 1 { t } else { 0. };
        g.add(
            i,
            Right,
            Row::new(
                1. + 0.25 * a,
                0.5 - 0.5 * a,
                Bounds::new(-1. + 0.25 * a, 1.25 + 0.5 * a).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    }
    g
}
#[test]
fn directional() {
    let gpu = Metal::new().unwrap();
    let mu = 0.05;
    let op = Options {
        mu,
        tolerance: 1e-12,
        ..Options::default()
    };
    let cpu = perturbed(0.);
    let lin = cpu.linearize(op).unwrap();
    let mut d = lin.zeros();
    d.fixed = vec![0.25, 0., 0., -0.125];
    d.rows[1] = [0.25, -0.5, 0.25, 0.5];
    let w = Profile {
        x: vec![0.3, -0.1, 0.9, -0.6],
        u: vec![-0.5, 1.2, 0.3],
        seconds: 1.4,
    };
    let batch = gpu.solve(&[perturbed(0.)], &[mu]).unwrap();
    let j = batch.jvp(std::slice::from_ref(&d)).unwrap();
    let v = batch.vjp(std::slice::from_ref(&w)).unwrap();
    let y = j.results[0].as_ref().unwrap();
    let grad = v.results[0].as_ref().unwrap();
    let adj = params(grad)
        .zip(params(&d))
        .map(|(a, b)| a * b)
        .sum::<f64>();
    let dv = params(grad)
        .zip(params(&lin.vjp(&w).unwrap()))
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    println!("coupled dv {dv:e} {:?}", v.timing);
    assert!(dv < 1e-4);
    for h in [1. / 64., 1. / 256., 1. / 1024.] {
        let inputs = [perturbed(h), perturbed(-h)];
        let side = gpu.solve(&inputs, &[mu; 2]).unwrap();
        for device in [false, true] {
            let eval = |i: usize| {
                let (x, seconds) = if device {
                    let a = side.results()[i].as_ref().unwrap();
                    (a.x.clone(), a.seconds)
                } else {
                    let a = inputs[i].barrier(op).unwrap();
                    assert_eq!(a.status, chronopath::barrier::Status::Converged);
                    (a.x, a.seconds)
                };
                let u = x
                    .windows(2)
                    .zip([0.5, 0.75, 0.75])
                    .map(|(w, h)| (w[1] - w[0]) / h)
                    .collect();
                Profile { x, u, seconds }
            };
            let a = eval(0);
            let b = eval(1);
            let err = flat(&a)
                .zip(flat(&b))
                .zip(flat(y))
                .map(|((a, b), j)| ((a - b) / (2. * h) - j).abs())
                .fold(0., f64::max);
            let loss = |a: &Profile| flat(a).zip(flat(&w)).map(|(x, y)| x * y).sum::<f64>();
            let dl = ((loss(&a) - loss(&b)) / (2. * h) - adj).abs();
            println!("device={device} h={h} err={err:e} loss={dl:e}");
            let tolerance = if device { 0.002 } else { 0.0002 };
            assert!(err < tolerance && dl < tolerance);
        }
    }
}

#[test]
fn invalid_products() {
    let gpu = Metal::new().unwrap();
    let b = gpu.solve(&[grid(2, 1.)], &[0.02]).unwrap();
    assert!(b.jvp(&[]).is_err());
    let mut d = Parameters {
        fixed: vec![1., 0., 0.],
        rows: vec![[0.; 4]; 2],
    };
    assert!(b.jvp(&[d.clone()]).unwrap().results[0].is_err());
    d.fixed.pop();
    assert!(matches!(b.jvp(&[d]).unwrap().results[0], Err(Error::Shape)));
    let w = Profile {
        x: vec![0.; 3],
        u: vec![0.; 2],
        seconds: f64::INFINITY,
    };
    assert!(b.vjp(&[w]).unwrap().results[0].is_err());
}

#[test]
fn long_chain_products() {
    let gpu = Metal::new().unwrap();
    for n in [154, 192, 256, 512] {
        let t: Vec<_> = (0..=n).map(|i| i as f64 / n as f64).collect();
        let nodes: Vec<_> = t.iter().map(|s| s * (0.65 + 0.35 * s)).collect();
        let mut fixed = vec![None; n + 1];
        fixed[0] = Some(0.);
        fixed[n] = Some(0.);
        let mut graded = Grid::new(&nodes, &fixed).unwrap();
        for i in 0..n {
            for (end, a, b) in [(Left, 1., 0.), (Right, 0.4, 0.25)] {
                graded
                    .add(
                        i,
                        end,
                        Row::new(a, b, Bounds::new(-1., 1.).unwrap()).unwrap(),
                    )
                    .unwrap();
            }
        }
        let grids = [grid(n, 1.), graded];
        let batch = gpu.solve(&grids, &[0.02; 2]).unwrap();
        let cpu = grids.each_ref().map(|g| {
            g.linearize(Options {
                mu: 0.02,
                ..Options::default()
            })
            .unwrap()
        });
        let directions = cpu.each_ref().map(|l| {
            let mut d = l.zeros();
            d.rows.fill([1., 0., 0., 0.]);
            d
        });
        let losses = vec![
            Profile {
                x: vec![1.; n + 1],
                u: t[..n].to_vec(),
                seconds: 1.
            };
            2
        ];
        let j = batch.jvp(&directions).unwrap();
        let v = batch.vjp(&losses).unwrap();
        for i in 0..2 {
            let reference = cpu[i].jvp(&directions[i]).unwrap();
            for (a, b) in flat(j.results[i].as_ref().unwrap()).zip(flat(&reference)) {
                assert!((a - b).abs() < 5e-4, "JVP n={n} lane={i} {a} vs {b}");
            }
            let reference = cpu[i].vjp(&losses[i]).unwrap();
            for (a, b) in params(v.results[i].as_ref().unwrap()).zip(params(&reference)) {
                assert!((a - b).abs() < 2e-4, "VJP n={n} lane={i} {a} vs {b}");
            }
        }
    }
}

#[test]
fn inflated_curvature_overflow_is_lane_local() {
    use chronopath::budget::Budget;

    let gpu = Metal::new().unwrap();
    let mut grids = vec![grid(2, 1.)];
    let mut mus = vec![0.02];
    let d = Parameters {
        fixed: vec![0.; 3],
        rows: vec![[0., 0., 0., 1.], [0.; 4]],
    };
    for (e, h, m) in [
        (-79, 0, None),
        (-81, 0, None),
        (-56, -14, Some(-25)),
        (-58, -14, Some(-26)),
    ] {
        let span = 2f64.powi(e);
        let hi = 2f64.powi(h);
        let scale = (2. * span / hi).sqrt();
        let mu = m.map_or(f64::from((0.02 * scale) as f32), |k| 2f64.powi(k));
        let mut g = Grid::new(&[0., span, 2. * span], &[Some(0.), None, Some(0.)]).unwrap();
        for i in 0..2 {
            g.add(
                i,
                Left,
                Row::new(1., 0., Bounds::new(-hi, hi).unwrap()).unwrap(),
            )
            .unwrap();
        }
        let target = scale * if h == 0 { 0.04 } else { 0.1 };
        let (batch, audit) = gpu.solve_budget(std::slice::from_ref(&g), target).unwrap();
        let products = batch.jvp(std::slice::from_ref(&d)).unwrap();
        if e == -81 {
            assert!(matches!(batch.results()[0], Err(Error::Numerical)));
            assert!(matches!(products.results[0], Err(Error::Numerical)));
            assert!(matches!(audit[0], Budget::Unverified));
        } else {
            assert_eq!(batch.results()[0].as_ref().unwrap().mu, target / 10.);
            assert!(matches!(audit[0], Budget::Met(_)));
            assert!(products.results[0].as_ref().unwrap().x[1] > 0.);
        }
        grids.push(g);
        mus.push(mu);
    }
    let batch = gpu.solve(&grids, &mus).unwrap();
    let products = batch.jvp(&vec![d.clone(); grids.len()]).unwrap();
    for (i, g) in grids.iter().enumerate() {
        let p = batch.results()[i].as_ref().unwrap();
        assert_eq!(p.mu, mus[i]);
        assert!(p.residual <= 1e-4);
        let cpu = g
            .linearize(Options {
                mu: mus[i],
                ..Options::default()
            })
            .unwrap();
        let reference = cpu.jvp(&d).unwrap();
        let j = products.results[i].as_ref().unwrap();
        assert!((j.x[1] / reference.x[1] - 1.).abs() < 1e-5);
    }
}

#[test]
fn owned_batch_serializes_shared_scratch() {
    use chronopath::barrier::implicit::{Parameters, Profile};
    let batch = Metal::new()
        .unwrap()
        .solve(&[grid(16, 1.)], &[0.02])
        .unwrap();
    let product = |i: usize| {
        let scale = (i + 1) as f64;
        if i.is_multiple_of(2) {
            let seed = Parameters {
                rows: vec![[0., 0., 0., scale]; 16],
                fixed: vec![0.; 17],
            };
            let p = batch.jvp(&[seed]).unwrap().results.remove(0).unwrap();
            p.x.into_iter()
                .chain(p.u)
                .chain([p.seconds])
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        } else {
            let loss = Profile {
                x: vec![0.; 17],
                u: vec![0.; 16],
                seconds: scale,
            };
            let d = batch.vjp(&[loss]).unwrap().results.remove(0).unwrap();
            d.rows
                .into_iter()
                .flatten()
                .chain(d.fixed)
                .map(f64::to_bits)
                .collect()
        }
    };
    let expected: Vec<_> = (0..8).map(product).collect();
    std::thread::scope(|scope| {
        for (i, reference) in expected.iter().enumerate() {
            scope.spawn(move || {
                for _ in 0..4 {
                    assert_eq!(&product(i), reference);
                }
            });
        }
    });
}

#[test]
fn constant_rows_keep_mixed_partials_and_reject_nonpositive_slack() {
    let gpu = Metal::new().unwrap();
    let problem = |a, b, lo, hi| {
        let mut g = grid(4, 1.);
        g.add(
            1,
            Right,
            Row::new(a, b, Bounds::new(lo, hi).unwrap()).unwrap(),
        )
        .unwrap();
        g
    };
    let opts = Options {
        mu: 0.02,
        ..Options::default()
    };
    for upper in [1., 5.] {
        for exponent in [-99, 0, 80] {
            let scale = 2_f64.powi(exponent);
            let g = problem(0., 0., -scale, upper * scale);
            let cpu = g.linearize(opts).unwrap();
            let batch = gpu.solve(&[g], &[opts.mu]).unwrap();
            let w = Profile {
                x: vec![0., 0., 1., 0., 0.],
                u: vec![0.; 4],
                seconds: 0.,
            };
            let reference = cpu.vjp(&w).unwrap();
            let pull = batch.vjp(&[w]).unwrap();
            let row = pull.results[0].as_ref().unwrap().rows[2];
            assert_eq!(row[2..], [0., 0.]);
            for (k, &column) in row[..2].iter().enumerate() {
                let mut d = cpu.zeros();
                d.rows[2][k] = scale;
                let value = |h: f64| {
                    let [a, b, _, _] = d.rows[2].map(|v| v * h);
                    problem(a, b, -scale, upper * scale)
                        .barrier(opts)
                        .unwrap()
                        .x[2]
                };
                let fd = (value(1e-4) - value(-1e-4)) / 2e-4;
                let expected = cpu.jvp(&d).unwrap().x[2];
                let push = batch.jvp(&[d]).unwrap().results[0].as_ref().unwrap().x[2];
                let pull = column * scale;
                println!(
                    "upper={upper} exponent={exponent} k={k} fd={fd:e} cpu={expected:e} jvp={push:e} vjp={pull:e}"
                );
                assert!((expected - fd).abs() < 1e-7);
                assert!((reference.rows[2][k] * scale - expected).abs() < 1e-12);
                assert!((push - expected).abs() < 1e-7 && (pull - expected).abs() < 1e-7);
            }
        }
    }
    for (lo, hi) in [(1., 2.), (-2., -1.)] {
        assert_eq!(
            Row::new(0., 0., Bounds::new(lo, hi).unwrap()).unwrap_err(),
            chronopath::Error::Infeasible
        );
    }
    for (lo, hi) in [(0., 1.), (-1., 0.)] {
        let batch = gpu.solve(&[problem(0., 0., lo, hi)], &[opts.mu]).unwrap();
        assert!(matches!(batch.results()[0], Err(Error::Unsupported)));
    }
}
