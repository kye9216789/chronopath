#![cfg(all(feature = "cuda", target_os = "linux"))]
use chronopath::{
    barrier::Options,
    cuda::*,
    grid::{Endpoint::*, Grid},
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
    let gpu = Cuda::new().unwrap();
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
    let gpu = Cuda::new().unwrap();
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
    let gpu = Cuda::new().unwrap();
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
    let gpu = Cuda::new().unwrap();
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
    let gpu = Cuda::new().unwrap();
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
    let gpu = Cuda::new().unwrap();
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

    let gpu = Cuda::new().unwrap();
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
    let batch = Cuda::new()
        .unwrap()
        .solve(&[grid(16, 1.)], &[0.02])
        .unwrap();
    let product = |i: usize| {
        let scale = (i + 1) as f64;
        if i % 2 == 0 {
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
    let gpu = Cuda::new().unwrap();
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

#[test]
fn alternating_precision_primary_context() {
    let g = grid(8, 1.);
    let d = [Parameters {
        fixed: vec![0.; 9],
        rows: vec![[0.1, 0.2, -0.3, 0.4]; 8],
    }];
    let w = [Profile {
        x: vec![0.3; 9],
        u: vec![0.1; 8],
        seconds: 1.4,
    }];
    let bits = |y: &Forward, j: Products<Profile>, v: Products<Parameters>| {
        y.x.iter()
            .chain([&y.seconds, &y.residual, &y.device_residual])
            .copied()
            .chain(flat(j.results[0].as_ref().unwrap()))
            .chain(params(v.results[0].as_ref().unwrap()))
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    let fp32 = || {
        let batch = Cuda::new()
            .unwrap()
            .solve(std::slice::from_ref(&g), &[0.02])
            .unwrap();
        bits(
            batch.results()[0].as_ref().unwrap(),
            batch.jvp(&d).unwrap(),
            batch.vjp(&w).unwrap(),
        )
    };
    let fp64 = || {
        let gpu = CudaF64::new().unwrap();
        let batch = gpu.solve_f64(std::slice::from_ref(&g), &[0.02]).unwrap();
        let seed = gpu.phase_one(std::slice::from_ref(&g)).unwrap();
        (
            seed,
            bits(
                batch.results()[0].as_ref().unwrap(),
                batch.jvp_f64(&d).unwrap(),
                batch.vjp_f64(&w).unwrap(),
            ),
        )
    };
    let single = fp32();
    let double = fp64();
    let loaded = initializations();
    assert_eq!(loaded, 2);
    let alternate = || {
        for _ in 0..8 {
            assert_eq!(fp32(), single);
            assert_eq!(fp64(), double);
        }
    };
    alternate();
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(alternate);
        }
    });
    assert_eq!(initializations(), loaded);
}

#[test]
fn phase_one_f64_thin_intersections() {
    use chronopath::interior::PhaseFailure::*;
    let gpu = CudaF64::new().unwrap();
    let mut cases = Vec::new();
    for e in [-900, -100, 0, 100, 900] {
        let scale = 2f64.powi(e);
        for ulps in [-2i64, -1, 0, 1, 2, 3, 4, 16, 256] {
            let mut g = Grid::new(&[0., 0.125, 1.], &[Some(0.), None, Some(0.)]).unwrap();
            let hi = f64::from_bits(scale.to_bits().checked_add_signed(ulps).unwrap());
            for (i, at, lo, high) in [(0, Right, scale, 2. * scale), (1, Left, 0., hi)] {
                g.add(
                    i,
                    at,
                    Row::new(0., scale, Bounds::new(lo, high).unwrap()).unwrap(),
                )
                .unwrap();
            }
            cases.push((g, ulps, scale, hi));
        }
    }
    let grids: Vec<_> = cases.iter().map(|c| c.0.clone()).collect();
    for ((g, ulps, scale, hi), result) in cases.into_iter().zip(gpu.phase_one(&grids).unwrap()) {
        let cpu = g.phase_one().map(|p| p.x);
        assert_eq!(result, cpu, "{scale:e} {ulps}");
        match ulps {
            ..=-1 => assert_eq!(result, Err(Infeasible)),
            0 => assert_eq!(result, Err(BoundaryOnly)),
            1 => assert_eq!(result, Err(Unresolved)),
            _ => {
                let x = result.unwrap();
                assert_eq!((x[0], x[2]), (0., 0.));
                assert!(x[1] > 1. && rational(scale) * rational(x[1]) < rational(hi));
            }
        }
    }
}

fn rational(x: f64) -> num_rational::BigRational {
    num_rational::BigRational::from_float(x).unwrap()
}

#[test]
fn phase_one_f64_uneven_multistage() {
    let gpu = CudaF64::new().unwrap();
    let nodes = [0., 0.13, 0.45, 0.5, 1.];
    let mut grids = Vec::new();
    let mut raw = Vec::new();
    for k in 1..=64 {
        let mut g = Grid::new(&nodes, &[Some(0.25), None, None, None, Some(0.5)]).unwrap();
        let mut rows = Vec::new();
        for i in 0..4 {
            for j in 0..k {
                let right = (i + j) % 2 == 0;
                let scale = 2f64.powi((j * 37 % 101) as i32 - 50);
                let a = if right { scale } else { -scale };
                let b = scale * (j as f64 - 32.) / 64.;
                let row = Row::new(a, b, Bounds::new(-4. * scale, 4. * scale).unwrap()).unwrap();
                g.add(i, if right { Right } else { Left }, row).unwrap();
                rows.push((i, right, row));
            }
        }
        raw.push(rows);
        grids.push(g);
    }
    for ((g, rows), result) in grids.iter().zip(raw).zip(gpu.phase_one(&grids).unwrap()) {
        g.phase_one().unwrap();
        let x = result.unwrap();
        assert_eq!((x[0], x[4]), (0.25, 0.5));
        assert!(x.iter().all(|v| v.is_finite() && *v > 0.));
        for (i, right, row) in rows {
            let span = rational(2. * (nodes[i + 1] - nodes[i]));
            let u = (rational(x[i + 1]) - rational(x[i])) / span;
            let value = rational(row.a) * u + rational(row.b) * rational(x[i + usize::from(right)]);
            assert!(rational(row.bounds.lower) < value && value < rational(row.bounds.upper));
        }
    }
}

#[test]
fn phase_one_f64_constants_and_limits() {
    use chronopath::interior::PhaseFailure::Unresolved;
    let gpu = CudaF64::new().unwrap();
    let mut g = Grid::new(&[0., 0.5], &[None, None]).unwrap();
    let add = |g: &mut Grid, a, b, lo, hi| {
        g.add(
            0,
            Left,
            Row::new(a, b, Bounds::new(lo, hi).unwrap()).unwrap(),
        )
        .unwrap()
    };
    let empty = g.clone();
    add(&mut g, 0., 0., -1., 1.);
    let interior = g.clone();
    add(&mut g, 0., 0., 0., 1.);
    let mut overflow = Grid::new(&[0., f64::MIN_POSITIVE], &[None, None]).unwrap();
    add(&mut overflow, f64::MAX, 0., -1., 1.);
    let cases = [empty, interior, g.clone(), overflow];
    for case in &cases[..3] {
        case.phase_one().unwrap();
    }
    assert_eq!(
        gpu.phase_one(&cases).unwrap(),
        [
            Ok(vec![1., 1.]),
            Ok(vec![1., 1.]),
            Err(Unresolved),
            Err(Unresolved)
        ]
    );
    for rows in 3..=129 {
        add(&mut g, 0., 1., 0., 2.);
        if matches!(rows, 63 | 64 | 65 | 127 | 128) {
            assert_eq!(
                gpu.phase_one(std::slice::from_ref(&g)).unwrap(),
                [Err(Unresolved)]
            );
        }
    }
    assert_eq!(gpu.phase_one(&[g]), Err(Error::Shape));
    assert_eq!(gpu.phase_one(&[]), Err(Error::Shape));
    assert_eq!(
        gpu.phase_one(&[grid(2, 1.), grid(3, 1.)]),
        Err(Error::Shape)
    );
    assert_eq!(gpu.phase_one(&[grid(1024, 1.)]), Err(Error::Shape));
}

#[test]
fn phase_one_f64_padded_byte_limit() {
    let gpu = CudaF64::new().unwrap();
    let nodes: Vec<_> = (0..=128).map(f64::from).collect();
    let empty = Grid::new(&nodes, &[None; 129]).unwrap();
    let mut grids = vec![empty; 384];
    for i in 0..128 {
        for _ in 0..64 {
            grids[0]
                .add(
                    i,
                    Left,
                    Row::new(1., 0., Bounds::new(-1., 1.).unwrap()).unwrap(),
                )
                .unwrap();
        }
    }
    assert_eq!(gpu.phase_one(&grids), Err(Error::Allocation));
}

#[test]
fn phase_one_f64_cancellation() {
    use chronopath::interior::PhaseFailure::*;
    let gpu = CudaF64::new().unwrap();
    let grids = [1f64.next_down(), 1., 1f64.next_up()].map(|b| {
        let mut g = Grid::new(&[0., 0.5], &[None, Some(1.)]).unwrap();
        g.add(
            0,
            Left,
            Row::new(1., b, Bounds::new(1., 2.).unwrap()).unwrap(),
        )
        .unwrap();
        g
    });
    assert_eq!(grids[0].phase_one().unwrap_err(), BoundaryOnly);
    assert!(grids[1].phase_one().is_ok());
    assert!(grids[2].phase_one().is_ok());
    let result = gpu.phase_one(&grids).unwrap();
    assert_eq!(result[0], Err(BoundaryOnly));
    assert_eq!(result[1], Err(Unresolved));
    let x = result[2].as_ref().unwrap();
    let value = rational(x[1]) - rational(x[0]) + rational(1f64.next_up()) * rational(x[0]);
    assert!(rational(1.) < value && value < rational(2.));
}

fn graded_f64(n: usize, k: usize) -> Grid {
    let nodes: Vec<_> = (0..=n)
        .map(|i| {
            let x = i as f64 / n as f64;
            x * (0.65 + 0.35 * x)
        })
        .collect();
    let mut fixed = vec![None; n + 1];
    fixed[0] = Some(0.);
    fixed[n] = Some(0.);
    let mut g = Grid::new(&nodes, &fixed).unwrap();
    for i in 0..n {
        for j in 0..k {
            let (a, b) = match j {
                0 => (1., 0.),
                1 => (0.4, 0.25),
                _ => (0., 0.),
            };
            g.add(
                i,
                Right,
                Row::new(a, b, Bounds::new(-1., 1.).unwrap()).unwrap(),
            )
            .unwrap();
        }
    }
    g
}

fn cancellation_f64() -> Grid {
    let ds = 0.1;
    let mut g = Grid::new(
        &[0., ds, 2. * ds, 3. * ds],
        &[Some(0.), None, None, Some(0.)],
    )
    .unwrap();
    let small = 2f64.powi(-12);
    for (i, end, a, b, limit) in [
        (0, Left, 2. * ds, 0., small),
        (1, Right, 1., -5., 20. * small),
        (2, Left, 2. * ds, 0., 2f64.powi(15)),
    ] {
        g.add(
            i,
            end,
            Row::new(a, b, Bounds::new(-limit, limit).unwrap()).unwrap(),
        )
        .unwrap();
    }
    g
}

fn max_scaled_error(a: impl Iterator<Item = f64>, b: impl Iterator<Item = f64>) -> f64 {
    a.zip(b)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs() / (1. + y.abs())
        })
        .fold(0., f64::max)
}

#[test]
fn fp64_sweep() {
    let gpu = CudaF64::new().unwrap();
    for mu in [4e-3, 1e-3, 1e-6] {
        for n in [2, 8, 32, 128, 512] {
            let k = if n <= 32 { 64 } else { 2 };
            for (kind, g) in [("uniform", grid(n, 1.)), ("graded", graded_f64(n, k))] {
                compare_fp64(&gpu, &g, mu, n, kind);
            }
        }
        compare_fp64(&gpu, &cancellation_f64(), mu, 3, "cp39");
    }
}

fn compare_fp64(gpu: &CudaF64, g: &Grid, mu: f64, n: usize, kind: &str) {
    let batch = gpu.solve_f64(std::slice::from_ref(g), &[mu]).unwrap();
    let options = Options {
        mu,
        tolerance: 2f64.powi(-45),
        ..Options::default()
    };
    let cpu = g.barrier(options);
    let got = &batch.results()[0];
    println!(
        "case {kind} n={n} mu={mu:e} cpu={:?} gpu={:?}",
        cpu.as_ref().map(|p| (p.status, p.scaled_residual)),
        got.as_ref().map(|p| p.residual)
    );
    let y = got.as_ref().unwrap();
    let cpu = cpu.unwrap();
    let dx = max_scaled_error(y.x.iter().copied(), cpu.x.iter().copied());
    let dt = (y.seconds - cpu.seconds).abs();
    let lin = g
        .linearize(Options {
            tolerance: cpu.scaled_residual.max(options.tolerance).min(1e-9),
            ..options
        })
        .unwrap();
    let mut d = lin.zeros();
    d.rows.fill([0.1, 0.2, -0.3, 0.4]);
    let w = Profile {
        x: vec![0.3; n + 1],
        u: vec![0.1; n],
        seconds: 1.4,
    };
    let j = batch.jvp_f64(std::slice::from_ref(&d)).unwrap();
    let v = batch.vjp_f64(std::slice::from_ref(&w)).unwrap();
    let dj = max_scaled_error(
        flat(j.results[0].as_ref().unwrap()),
        flat(&lin.jvp(&d).unwrap()),
    );
    let dv = max_scaled_error(
        params(v.results[0].as_ref().unwrap()),
        params(&lin.vjp(&w).unwrap()),
    );
    println!(
        "errors {kind} {n} {mu:e} {dx:e} {dt:e} {dj:e} {dv:e} {:e} {:e} {:e}",
        y.residual,
        y.device_residual,
        lin.condition()
    );
    assert!(dx < 1e-12 && dt < 1e-12 && dv < 2e-11);
    assert!(dj < if n >= 128 { 5e-11 } else { 1e-11 });
    assert!(y.residual <= 1e-9 && (y.device_residual - y.residual).abs() < 1e-13);
}

#[test]
fn fp64_restart_at_target() {
    let span = 2f64.powi(-506);
    let hi = 2f64.powi(-10);
    let mu = 2f64.powi(-20);
    let mut g = Grid::new(&[0., span, 2. * span], &[Some(0.), None, Some(0.)]).unwrap();
    for i in 0..2 {
        g.add(
            i,
            Left,
            Row::new(1., 0., Bounds::new(-hi, hi).unwrap()).unwrap(),
        )
        .unwrap();
    }
    let cpu = g
        .linearize(Options {
            mu,
            ..Options::default()
        })
        .unwrap();
    let mut d = cpu.zeros();
    d.rows[0][3] = 1.;
    let gpu = CudaF64::new().unwrap();
    let batch = gpu.solve_f64(&[g.clone(), g], &[mu, 0.02]).unwrap();
    assert!(matches!(batch.results()[1], Err(Error::Numerical)));
    let j = batch.jvp_f64(&[d.clone(), d.clone()]).unwrap();
    let x = j.results[0].as_ref().unwrap().x[1];
    assert!((x / cpu.jvp(&d).unwrap().x[1] - 1.).abs() < 1e-10);
    assert!(matches!(j.results[1], Err(Error::Numerical)));
}

#[test]
fn fp64_phase_rejects_equal_subnormal_free_nodes() {
    let mut g = Grid::new(&[0., 0.5], &[None, None]).unwrap();
    for end in [Left, Right] {
        g.add(
            0,
            end,
            Row::new(
                0.,
                2f64.powi(1000),
                Bounds::new(0., 2f64.powi(-50)).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    }
    assert_eq!(
        CudaF64::new().unwrap().phase_one(&[g]).unwrap(),
        vec![Err(chronopath::interior::PhaseFailure::Unresolved)]
    );
}

#[test]
fn fp64_rejection_gates() {
    let make = |lo, hi, limit: f64| {
        let mut g = Grid::new(&[0., 0.5], &[None, None]).unwrap();
        for end in [Left, Right] {
            g.add(
                0,
                end,
                Row::new(0., 1., Bounds::new(lo, hi).unwrap()).unwrap(),
            )
            .unwrap();
        }
        g.add(
            0,
            Left,
            Row::new(1., 0., Bounds::new(-limit, limit).unwrap()).unwrap(),
        )
        .unwrap();
        g
    };
    let grids = [
        make(0., 2., 1.),
        make(1., 1f64.next_up(), 1.),
        make(0., 2., 1e-8),
        make(0., 2., 1.),
        make(0., 2., 1.),
    ];
    let gpu = CudaF64::new().unwrap();
    let batch = gpu
        .solve_f64(&grids, &[1e-3, 1e-3, 1e-3, f64::NAN, 1e-25])
        .unwrap();
    println!("gates {:?}", batch.results());
    let mut d = vec![
        Parameters {
            fixed: vec![0.; 2],
            rows: vec![[0.1, 0.2, -0.3, 0.4]; 3]
        };
        5
    ];
    let mut w = vec![
        Profile {
            x: vec![0.3; 2],
            u: vec![0.1],
            seconds: 1.4
        };
        5
    ];
    let j = batch.jvp_f64(&d).unwrap();
    let v = batch.vjp_f64(&w).unwrap();
    assert!(batch.results()[0].is_ok() && j.results[0].is_ok() && v.results[0].is_ok());
    for (i, err) in [
        (1, Error::PrecisionLimit),
        (2, Error::IllConditioned),
        (3, Error::Unsupported),
        (4, Error::PrecisionLimit),
    ] {
        assert_eq!(batch.results()[i].as_ref().unwrap_err(), &err);
        assert_eq!(j.results[i].as_ref().unwrap_err(), &err);
        assert_eq!(v.results[i].as_ref().unwrap_err(), &err);
    }
    d[0].rows[0][2] = f64::NAN;
    w[0].seconds = f64::INFINITY;
    assert!(batch.jvp_f64(&d).unwrap().results[0].is_err());
    assert!(batch.vjp_f64(&w).unwrap().results[0].is_err());
    assert!(matches!(batch.jvp_f64(&[]), Err(Error::Shape)));
}

#[test]
fn fp64_decimal_central_differences() {
    let mut g = Grid::new(&[0., 0.5], &[Some(0.25), None]).unwrap();
    g.add(
        0,
        Right,
        Row::new(1., 0.5, Bounds::new(-1., 1.25).unwrap()).unwrap(),
    )
    .unwrap();
    let batch = CudaF64::new().unwrap().solve_f64(&[g], &[1e-3]).unwrap();
    let d = Parameters {
        fixed: vec![0.25, 0.],
        rows: vec![[0.25, -0.5, 0.25, 0.5]],
    };
    let w = Profile {
        x: vec![0.3, -0.1],
        u: vec![-0.5],
        seconds: 1.4,
    };
    let j = batch.jvp_f64(&[d]).unwrap();
    let v = batch.vjp_f64(&[w]).unwrap();
    let expected_j = [
        0.25,
        0.7032104558863959,
        0.4532104558863958,
        -0.2685241820554764,
    ];
    let expected_v = [
        -0.4240722621628997,
        0.,
        0.454003125552728,
        0.605340172496966,
        -5.343519990842471e-6,
        -0.6053428442569615,
    ];
    let dj = max_scaled_error(flat(j.results[0].as_ref().unwrap()), expected_j.into_iter());
    let dv = max_scaled_error(
        params(v.results[0].as_ref().unwrap()),
        expected_v.into_iter(),
    );
    println!("decimal fd {dj:e} {dv:e}");
    assert!(dj < 1e-13 && dv < 1e-13);
}

#[test]
fn fp64_full_row_capacity() {
    let gpu = CudaF64::new().unwrap();
    let g = graded_f64(512, 64);
    let y = gpu.solve_f64(&[g], &[1e-3]).unwrap();
    let p = y.results()[0].as_ref().unwrap();
    assert!(p.residual <= 1e-9);
    let d = Parameters {
        fixed: vec![0.; 513],
        rows: vec![[0.; 4]; 512 * 64],
    };
    let j = y.jvp_f64(&[d]).unwrap();
    assert!(flat(j.results[0].as_ref().unwrap()).all(|v| v == 0.));
    assert_eq!(
        ParamsF64::forward(65536, 513, 512 * 64),
        Err(Error::Allocation)
    );
}

#[test]
fn fp64_equivalent_row_scaling() {
    let scales = [1., 2f64.powi(-600), 2f64.powi(600)];
    let grids = scales.map(|scale| {
        let mut g = Grid::new(&[0., 0.5, 1.], &[Some(0.), None, Some(0.)]).unwrap();
        for i in 0..2 {
            g.add(
                i,
                Left,
                Row::new(scale, 0., Bounds::new(-scale, scale).unwrap()).unwrap(),
            )
            .unwrap();
        }
        g
    });
    let batch = CudaF64::new()
        .unwrap()
        .solve_f64(&grids, &[1e-3; 3])
        .unwrap();
    let d = scales.map(|scale| Parameters {
        fixed: vec![0.; 3],
        rows: vec![[0., 0., 0., scale], [0.; 4]],
    });
    let w = Profile {
        x: vec![0., 1., 0.],
        u: vec![0.; 2],
        seconds: 0.,
    };
    let j = batch.jvp_f64(&d).unwrap();
    let v = batch.vjp_f64(&[w.clone(), w.clone(), w]).unwrap();
    let reference = grids[0]
        .linearize(Options::default())
        .unwrap()
        .jvp(&d[0])
        .unwrap()
        .x[1];
    for (i, scale) in scales.into_iter().enumerate() {
        assert!((j.results[i].as_ref().unwrap().x[1] - reference).abs() < 1e-11);
        assert!((v.results[i].as_ref().unwrap().rows[0][3] * scale - reference).abs() < 1e-11);
    }
}

fn cancellation_residual(x: f64, width: f64, mu: f64) -> f64 {
    use num_traits::{Signed, ToPrimitive};
    let mut speed = rational(x.sqrt());
    let x = rational(x);
    speed = (&speed + &x / &speed) / rational(2.);
    let span = rational(0.2);
    let c = rational(5.) - rational(1.) / &span;
    let value = &c * &x;
    let mu = rational(mu);
    let terms = [
        -span / (rational(2.) * &x * speed),
        -&mu / &x,
        -&mu / (rational(1.) + &x),
        &mu / (rational(1.) - &x),
        -&mu * &c / (rational(width) + &value),
        &mu * &c / (rational(width) - &value),
    ];
    let sum: num_rational::BigRational = terms.iter().sum();
    let scale: num_rational::BigRational = terms.iter().map(Signed::abs).sum();
    (sum.abs() / scale).to_f64().unwrap()
}

#[test]
fn fp64_cancelling_slacks_match_rational_gradient_and_decimal_differences() {
    let gpu = CudaF64::new().unwrap();
    let widths = [10., 37., 99., 300.].map(|i| i * 1e-16);
    let grids = widths.map(|w| {
        let mut g = Grid::new(&[0., 0.1, 0.6], &[None, Some(0.), Some(1.)]).unwrap();
        for (a, b, limit) in [(0., 1., 1.), (1., 5., w)] {
            g.add(
                0,
                Left,
                Row::new(a, b, Bounds::new(-limit, limit).unwrap()).unwrap(),
            )
            .unwrap();
        }
        g
    });
    let direction = Parameters {
        fixed: vec![0.; 3],
        rows: vec![[0.; 4], [0., 1., 0., 0.]],
    };
    let loss = Profile {
        x: vec![1., 0., 0.],
        u: vec![0.; 2],
        seconds: 0.,
    };
    for (mu, decimal_fd) in [
        (
            4e-3,
            [
                -1522844624004.915,
                -96005217299.5606,
                -13281745366.45166,
                -1444378320.828882,
            ],
        ),
        (
            1e-3,
            [
                -119916478305.2128,
                -7547534176.945327,
                -1044054333.120476,
                -113538420.48148428,
            ],
        ),
        (
            1e-6,
            [
                -130318.15392349307,
                -8201.087549201136,
                -1134.4514581353747,
                -123.36874814968478,
            ],
        ),
    ] {
        let batch = gpu.solve_f64(&grids, &[mu; 4]).unwrap();
        let j = batch.jvp_f64(&vec![direction.clone(); 4]).unwrap();
        let v = batch.vjp_f64(&vec![loss.clone(); 4]).unwrap();
        for (i, &w) in widths.iter().enumerate() {
            let p = batch.results()[i].as_ref().unwrap();
            let residual = cancellation_residual(p.x[0], w, mu);
            assert!(residual <= 1e-9, "{mu} {w} {residual}");
            assert!((p.residual - residual).abs() < 1e-14);
            assert!((p.device_residual - residual).abs() < 1e-14);
            for d in [
                j.results[i].as_ref().unwrap().x[0],
                v.results[i].as_ref().unwrap().rows[1][1],
            ] {
                assert!((d / decimal_fd[i] - 1.).abs() < 5e-11, "{mu} {w} {d}");
            }
        }
    }
}

struct ScalarCase<'a> {
    span: f64,
    free: usize,
    fixed: f64,
    right: bool,
    rows: &'a [[f64; 4]],
    tangent: &'a [[f64; 4]],
}

impl ScalarCase<'_> {
    fn check(&self, root: f64, derivative: f64, allow_limit: bool) {
        let mut fixed = [Some(self.fixed); 2];
        fixed[self.free] = None;
        let mut grid = Grid::new(&[0., self.span / 2.], &fixed).unwrap();
        for &[a, b, lo, hi] in self.rows {
            grid.add(
                0,
                if self.right { Right } else { Left },
                Row::new(a, b, Bounds::new(lo, hi).unwrap()).unwrap(),
            )
            .unwrap();
        }
        let batch = CudaF64::new().unwrap().solve_f64(&[grid], &[1e-3]).unwrap();
        let jvp = batch
            .jvp_f64(&[Parameters {
                fixed: vec![0.; 2],
                rows: self.tangent.to_vec(),
            }])
            .unwrap();
        let stream = self.stream_result();
        match &batch.results()[0] {
            Ok(y) => {
                let dx = jvp.results[0].as_ref().unwrap().x[self.free];
                assert_eq!(stream, Some((y.x[self.free], dx)));
                assert!((y.x[self.free] - root).abs() < 1e-14);
                assert!((dx - derivative).abs() < 1e-13, "{dx} {derivative}");
            }
            Err(Error::PrecisionLimit) if allow_limit => {
                assert_eq!(stream, None);
                assert!(matches!(jvp.results[0], Err(Error::PrecisionLimit)));
            }
            Err(e) => panic!("{e:?}"),
        }
    }

    fn stream_result(&self) -> Option<(f64, f64)> {
        use std::ffi::{c_char, c_void};
        use std::ptr::{from_mut, null_mut};
        type Handle = *mut c_void;
        #[link(name = "dl")]
        unsafe extern "C" {
            fn dlopen(name: *const c_char, flags: i32) -> Handle;
            fn dlsym(lib: Handle, name: *const c_char) -> Handle;
            fn dlclose(lib: Handle) -> i32;
        }
        let m = self.rows.len();
        let mut dims = ParamsF64::forward(1, 2, m).unwrap();
        let mut prod = ParamsF64::products(1, 2, m).unwrap();
        let mut data = vec![f64::NAN; dims.stride as usize];
        let input = data.len();
        let mut kind = [-1.; 2];
        kind[self.free] = 0.;
        if self.fixed != 0. {
            kind[1 - self.free] = 1.;
            data.push(self.fixed);
        }
        let count = data.len() - input;
        data.extend(self.rows.as_flattened());
        let layout = data.len();
        data.extend([
            1e-3,
            (layout - input) as f64,
            count as f64,
            kind[0],
            self.span,
            0.,
            kind[1],
            0.,
            m as f64,
        ]);
        data.extend(std::iter::repeat_n(f64::from(self.right), m));
        let result = data.len();
        let jvp = result + dims.width as usize;
        let profile = jvp + prod.width as usize;
        let mask = profile + 4;
        data.resize(mask + 1, 0.);
        data[jvp] = 1.;
        data[jvp + 3..jvp + 3 + 4 * m].copy_from_slice(self.tangent.as_flattened());
        let bytes = std::mem::size_of_val(data.as_slice());
        unsafe {
            let lib = dlopen(c"libcuda.so.1".as_ptr(), 2);
            assert!(!lib.is_null());
            macro_rules! call {
                ($name:ident, ($($ty:ty),+), $($arg:expr),+) => {{
                    let name = concat!(stringify!($name), "\0");
                    let symbol = dlsym(lib, name.as_ptr().cast());
                    assert!(!symbol.is_null());
                    let function = std::mem::transmute::<Handle, unsafe extern "C" fn($($ty),+) -> i32>(symbol);
                    assert_eq!(function($($arg),+), 0, stringify!($name));
                }};
            }
            let mut ctx = null_mut();
            let mut stream = null_mut();
            let mut base = 0usize;
            call!(cuDevicePrimaryCtxRetain, (*mut Handle, i32), &mut ctx, 0);
            call!(cuCtxPushCurrent_v2, (Handle), ctx);
            call!(cuStreamCreate, (*mut Handle, u32), &mut stream, 1);
            let gpu = CudaF64::for_stream(stream, 0).unwrap();
            call!(cuMemAlloc_v2, (*mut usize, usize), &mut base, bytes);
            call!(
                cuMemcpyHtoD_v2,
                (usize, *const c_void, usize),
                base,
                data.as_ptr().cast(),
                bytes
            );
            call!(cuStreamSynchronize, (Handle), null_mut());
            let mut ptrs =
                [0, input, layout, result, jvp, profile, mask].map(|i| base + i * size_of::<f64>());
            let [s, p, l, o, j, y, ok] = ptrs.each_mut().map(|x| from_mut(x).cast());
            let f = from_mut(&mut dims).cast();
            let launch = |kernel, args: &mut [Handle]| gpu.launch(kernel, 1, stream, args).unwrap();
            launch(Kernel::PackSmall, &mut [s, p, l, f]);
            launch(Kernel::Forward, &mut [s, o, f]);
            launch(Kernel::UnpackForward, &mut [y, ok, o, p, l, f, s]);
            launch(Kernel::Products, &mut [s, j, from_mut(&mut prod).cast()]);
            call!(cuStreamSynchronize, (Handle), stream);
            call!(
                cuMemcpyDtoH_v2,
                (Handle, usize, usize),
                data.as_mut_ptr().cast(),
                base,
                bytes
            );
            call!(cuMemFree_v2, (usize), base);
            call!(cuStreamDestroy_v2, (Handle), stream);
            call!(cuCtxPopCurrent_v2, (*mut Handle), &mut ctx);
            call!(cuDevicePrimaryCtxRelease_v2, (i32), 0);
            assert_eq!(dlclose(lib), 0);
        }
        if data[mask].to_ne_bytes()[0] == 1 {
            assert_eq!(data[jvp], 1.);
            Some((data[profile + self.free], data[profile - 4 + self.free]))
        } else {
            assert_eq!(data[result], 5.);
            assert!(
                data[..input]
                    .iter()
                    .chain(&data[jvp..profile])
                    .all(|&x| x == 0.)
            );
            assert!(data[profile..mask].iter().all(|x| x.is_nan()));
            None
        }
    }
}

#[test]
fn fp64_tiny_span_coefficients_match_decimal_roots_and_differences() {
    for (base, root, dx) in [
        (1., 0.05773502691896258, 0.6220084679281462),
        (1.2, 0.05773344545531706, 0.6219619183911799),
        (1.7, 0.05772753472101222, 0.6217879192611995),
    ] {
        for exponent in [-1019, -1018, -1010, -970] {
            let span = base * 2f64.powi(exponent);
            for right in [false, true] {
                let a = if right { -0.3 * span } else { 0.3 * span };
                ScalarCase {
                    span,
                    free: usize::from(right),
                    fixed: 0.,
                    right,
                    rows: &[[0., 1., -0.1, 0.1], [a, 0.3, -1e-16, 1e-16]],
                    tangent: &[[0., 0., 0., 1.], [0.; 4]],
                }
                .check(root, dx, false);
            }
        }
    }
}

#[test]
fn fp64_rescaling_and_nearby_directions_match_decimal_differences() {
    for exponent in [30, 42, 48, 50] {
        for b in [1., 2f64.powi(exponent)] {
            let radius = b * 2f64.powi(-exponent);
            for right in [false, true] {
                let a = if right { -radius } else { radius };
                let row = [a, b, b - radius, b + radius];
                let mut upper = row;
                upper[3] += radius / 4.;
                let mut slope = row;
                slope[0] *= 1.125;
                for (direction, dx) in [
                    (row, 0.),
                    (upper, 0.24782421122443193),
                    (slope, -0.12390396876745953),
                ] {
                    ScalarCase {
                        span: 1.,
                        free: usize::from(!right),
                        fixed: 1.,
                        right,
                        rows: &[row],
                        tangent: &[direction],
                    }
                    .check(1.9839233324267953, dx, exponent >= 48);
                }
            }
        }
    }
}

#[test]
fn directed_reachability_mixed_batch() {
    use chronopath::{
        grid::ReachGrid,
        reachability::{Interval, Status},
    };
    let mut grid = ReachGrid::new(&[0., 0.5, 1.]).unwrap();
    grid.add(0, -1., 0., -1., f64::INFINITY).unwrap();
    grid.add(1, 1., 0., -1., 1.).unwrap();
    grid.add(2, 0., 1., 0., 1.).unwrap();
    let zero = Interval::new(0., 0.).unwrap();
    let mut thin = grid.clone();
    thin.add(0, 3., 0., 1., 1.).unwrap();
    thin.add(1, 0., 1., 1. / 3., 1. / 3.).unwrap();
    let lanes = [
        (grid.clone(), zero, zero),
        (thin, zero, zero),
        (grid, zero, zero),
    ];
    for precision in [ReachPrecision::F64, ReachPrecision::F32] {
        let gpu = ReachCuda::new(precision).unwrap();
        let batch = gpu.solve(&lanes).unwrap();
        for i in [0, 2] {
            let r = &batch.results[i];
            assert_eq!(r.status, Status::Ok);
            assert_eq!(r.unresolved_predicates, 0);
            assert_eq!(r.x, [0., 1., 0.]);
            assert!(r.active_ties);
            assert_eq!(r.controllable[1].unwrap().hi, 1.);
            assert_eq!(r.reachable[2].unwrap().hi, 1.);
        }
        assert_eq!(batch.results[1].status, Status::Infeasible);
        assert!(batch.results[1].unresolved_predicates > 0);
    }
}

#[test]
fn reachability_ambiguous_greedy_predicates() {
    use chronopath::{
        grid::ReachGrid,
        reachability::{Interval, Status},
    };
    let cap = |hi| Interval::new(0., hi).unwrap();
    let mut stop = ReachGrid::new(&[0., 0.5, 1.]).unwrap();
    stop.add(0, 0., 13., 0., 1.).unwrap();
    stop.add(0, 1., 14., f64::NEG_INFINITY, 1.).unwrap();
    stop.add(1, 1., 0., -1., 1.).unwrap();
    let mut floor = ReachGrid::new(&[0., 0.5, 1.]).unwrap();
    floor.add(0, 0., 3., 0., 4.).unwrap();
    floor.add(0, 1., 4., f64::NEG_INFINITY, 4.).unwrap();
    floor.add(1, 0., 1., 1e-17, 1.).unwrap();
    floor.add(1, 1., 0., -1., 1.).unwrap();
    let mut lanes = vec![(stop, cap(10.), cap(0.)), (floor, cap(10.), cap(0.))];
    for p in [53, 24] {
        let mut grid = ReachGrid::new(&[0., 0.5, 1.]).unwrap();
        grid.add(0, 0., 3., 0., 1.).unwrap();
        grid.add(0, 1., 0., f64::NEG_INFINITY, -1. / 3. + 2f64.powi(-p))
            .unwrap();
        grid.add(1, 1., 0., -1., 1.).unwrap();
        lanes.push((grid, cap(1.), cap(0.)));
    }
    let tiny = 2f64.powi(-150);
    let m = f64::from_bits(1);
    let single = |a, b, d| {
        let mut g = ReachGrid::new(&[0., 0.5]).unwrap();
        g.add(0, a, b, f64::NEG_INFINITY, d).unwrap();
        g
    };
    let a = 2f64.powi(44).next_up();
    let end = Interval::new(2f64.powi(-50).next_down(), 1.).unwrap();
    let short = [
        (ReachGrid::new(&[0., 0.5]).unwrap(), cap(tiny), cap(0.)),
        (single(0., 2., 3. * m), cap(1.), cap(0.)),
        (
            single(a, a + 2f64.powi(-8), 2f64.powi(-6).next_up()),
            cap(1.),
            end,
        ),
        (single(3., 0., 3f64.next_up()), cap(0.), cap(1.)),
        (single(3., 0., 3.), cap(0.), cap(1.)),
        (single(3., 0., 3f64.next_down()), cap(0.), cap(1.)),
    ];
    for precision in [ReachPrecision::F64, ReachPrecision::F32] {
        let gpu = ReachCuda::new(precision).unwrap();
        let batch = gpu.solve(&lanes).unwrap();
        let r = &batch.results;
        assert_eq!(
            (r[0].status, r[0].greedy_stop_stage),
            (Status::GreedyStop, Some(1))
        );
        assert_eq!(r[0].x[1].to_bits(), 0);
        for i in [0, 1, 2] {
            assert_eq!(r[i].unresolved_predicates, 1);
        }
        assert!((r[1].seconds.unwrap() / 316227766.8828633 - 1.).abs() < 1e-9);
        for (v, p) in r[2..].iter().zip([53, 24]) {
            let x = 1_f64 / 3.;
            let y = 2f64.powi(-p);
            let t = 1. / (x.sqrt() + y.sqrt()) + 1. / y.sqrt();
            if v.unresolved_predicates != 0 {
                assert_eq!(v.x, [x, y, 0.]);
                assert_eq!(v.u[0], y - x);
            }
            assert!((v.seconds.unwrap() / t - 1.).abs() < 1e-9);
        }
        let short = gpu.solve(&short).unwrap();
        let s = &short.results;
        assert_eq!(s[0].seconds, Some(2f64.powi(75)));
        if matches!(precision, ReachPrecision::F32) {
            assert_eq!(s[0].unresolved_predicates, 1);
            assert_eq!(r[3].unresolved_predicates, 1);
        }
        assert_eq!(s[1].status, Status::UnresolvedPredicate);
        assert!((s[2].seconds.unwrap() / 19655731.187874224 - 1.).abs() < 1e-14);
        for i in [1, 2, 3] {
            assert_eq!(s[i].unresolved_predicates, 1);
        }
        assert!(!s[3].active_ties && s[4].active_ties && !s[5].active_ties);
        assert_eq!(s[4].unresolved_predicates, 0);
    }
}

#[test]
fn reachability_fp32_cruise_and_adjacent_caps() {
    use chronopath::{
        grid::ReachGrid,
        reachability::{Interval, Status},
    };
    let gpu = ReachCuda::new(ReachPrecision::F32).unwrap();
    let range = Interval::new(0., 1.).unwrap();
    let cap = 0.64f64;
    let limits = [
        cap,
        cap.next_up(),
        cap.next_down(),
        cap + 1e-5,
        cap + 1e-6,
        cap - 1e-6,
    ];
    let lanes = limits.map(|limit| {
        let mut g = ReachGrid::new(&[0., 0.5]).unwrap();
        g.add(0, 0., 1., 0., cap).unwrap();
        g.add(1, 0., 1., 0., limit).unwrap();
        (g, range, range)
    });
    let batch = gpu.solve(&lanes).unwrap();
    let cruise = &batch.results[0];
    assert_eq!(cruise.unresolved_predicates, 0);
    assert_eq!(cruise.u, [0.]);
    assert_eq!(cruise.seconds, Some(0.625));
    for (r, limit) in batch.results.iter().zip(limits) {
        assert_eq!(r.status, Status::Ok);
        assert!(!r.active_ties);
        let tol = f64::from(f32::EPSILON);
        assert!((r.u[0] - (limit - cap)).abs() <= tol);
        assert!((r.seconds.unwrap() - 1. / (cap.sqrt() + limit.sqrt())).abs() <= tol);
    }

    let nodes: Vec<_> = (0..=16).map(|i| (f64::from(i) / 16.).powf(1.25)).collect();
    let mut g = ReachGrid::new(&nodes).unwrap();
    for i in 0..=16 {
        g.add(i, 0., 1., 0., 0.8 * 0.8).unwrap();
        if i < 16 {
            g.add(i, 1., 0., -1.5, 1.5).unwrap();
        }
    }
    let zero = Interval::new(0., 0.).unwrap();
    let reference = g.reachability(zero, zero).unwrap();
    let batch = gpu.solve(&vec![(g, zero, zero); 512]).unwrap();
    assert_eq!(batch.results.len(), 512);
    for r in batch.results {
        assert_eq!(r.status, Status::Ok);
        assert_eq!(r.unresolved_predicates, 0);
        assert!((r.seconds.unwrap() - reference.seconds.unwrap()).abs() < 3e-6);
        assert!(
            r.u.iter()
                .zip(&reference.u)
                .all(|(a, b)| (a - b).abs() < 3e-6)
        );
    }
}

#[test]
fn quadratic_cost_and_time_certificate() {
    use chronopath::{barrier::QuadraticCost, budget::Budget};
    let g = grid(4, 1.);
    let cost = QuadraticCost {
        time_weight: 0.,
        stages: vec![[1., 0.5, 0.25, 0., -0.25]; 4],
    };
    let options = Options {
        mu: 0.0625,
        tolerance: 1e-13,
        ..Options::default()
    };
    let cpu = g
        .clone()
        .prepare_with_cost(options, Some(cost.clone()))
        .unwrap();
    assert!(matches!(cpu.assess(10.), Budget::Unverified));
    assert!(matches!(g.assess(cpu.solution(), 10.), Budget::Unverified));
    let grids = [g];
    let costs = [cost];
    let single = Cuda::new()
        .unwrap()
        .solve_with_cost(&grids, &[options.mu], Some(&costs))
        .unwrap();
    let double = CudaF64::new()
        .unwrap()
        .solve_with_cost(&grids, &[options.mu], Some(&costs))
        .unwrap();
    for (batch, tol) in [(single.results(), 2e-5), (double.results(), 1e-12)] {
        let y = batch[0].as_ref().unwrap();
        assert!(matches!(y.assess(&grids[0], 10.), Budget::Unverified));
        assert!((y.objective - cpu.solution().objective).abs() < tol);
        for (a, b) in y.x.iter().zip(&cpu.solution().x) {
            assert!((a - b).abs() < tol);
        }
    }
}

#[test]
fn cost_tangent_round_trip_and_constant_shift() {
    use chronopath::barrier::{QuadraticCost, implicit::Parameters};
    let mut g = Grid::new(&[0., 0.5, 1.], &[Some(1.), None, Some(1.)]).unwrap();
    for i in 0..2 {
        g.add(
            i,
            Left,
            Row::new(1., 0., Bounds::new(-3., 3.).unwrap()).unwrap(),
        )
        .unwrap();
    }
    let stage = |s| [s, s, s, 0., -1.];
    let primal = |s| QuadraticCost {
        time_weight: 0.,
        stages: vec![[1., 0., 0., 0., 0.], stage(s)],
    };
    let grids = [g];
    let gpu = Cuda::new().unwrap();
    let batch = gpu
        .solve_with_cost(&grids, &[0.0625], Some(&[primal(0.)]))
        .unwrap();
    let d = [Parameters {
        fixed: vec![0.; 3],
        rows: vec![[0.; 4]; 2],
    }];
    let derivative = |stages| {
        let costs = [QuadraticCost {
            time_weight: 0.,
            stages,
        }];
        batch
            .jvp_with_cost(&d, Some(&costs))
            .unwrap()
            .results
            .pop()
            .unwrap()
    };
    let delta = 2f64.powi(-25);
    let offset = |k| vec![[0., 0., 0., k, 0.], [0., 0., 0., k + delta, 0.]];
    assert!((derivative(offset(0.)).unwrap().x[1] - delta * 128. / 135.).abs() < 1e-14);
    assert!(matches!(derivative(offset(1.)), Err(Error::Unsupported)));
    let s = 2f64.powi(26);
    assert!((derivative(vec![[0.; 5], stage(s)]).unwrap().x[1] - 128. / 135.).abs() < 1e-6);
    let double = CudaF64::new().unwrap();
    let fp64 = double
        .solve_with_cost(&grids, &[0.0625], Some(&[primal(0.)]))
        .unwrap();
    for k in [14, 26, 29, 45, 55] {
        let shift = 2f64.powi(k);
        let mut cost = primal(0.);
        cost.stages[0][3] = shift;
        cost.stages[1] = [0., 0., 0., shift, 0.];
        let costs = [cost.clone()];
        let a = gpu
            .solve_with_cost(&grids, &[0.0625], Some(&costs))
            .unwrap();
        let b = double
            .solve_with_cost(&grids, &[0.0625], Some(&costs))
            .unwrap();
        for (result, tol) in [(a.results(), 2e-6), (b.results(), 1e-12)] {
            assert!((result[0].as_ref().unwrap().x[1] - 1.057503548642828).abs() < tol);
        }
        cost.stages[0][0] = 0.;
        cost.stages[1][4] = -1.;
        let single = derivative(cost.stages.clone()).unwrap();
        let dual = fp64.jvp_with_cost(&d, Some(&[cost])).unwrap();
        assert!((single.x[1] - 128. / 135.).abs() < 1e-6);
        assert!((dual.results[0].as_ref().unwrap().x[1] - 128. / 135.).abs() < 1e-12);
    }
    let shifted = gpu
        .solve_with_cost(&grids, &[0.0625], Some(&[primal(s)]))
        .unwrap();
    assert!((shifted.results()[0].as_ref().unwrap().x[1] - 2.).abs() < 1e-6);
}

#[test]
fn duration_batch() {
    use chronopath::{duration::DurationStatus::*, grid::ReachGrid, reachability::Interval};
    let nodes: Vec<_> = (0..=128).map(|i| i as f64 / 128.).collect();
    let mut g = ReachGrid::new(&nodes).unwrap();
    for i in 0..128 {
        g.add(i, 1., 0., -1., 1.).unwrap();
        g.add(i, 0., 1., 0., 4.).unwrap();
    }
    let rest = Interval::new(0., 0.).unwrap();
    let lane = (g, rest, rest);
    for precision in [ReachPrecision::F64, ReachPrecision::F32] {
        let gpu = DurationCuda::new(precision).unwrap();
        let batch = gpu
            .solve(&vec![lane.clone(); 4], &[1., 3., 2., f64::NAN])
            .unwrap();
        let r = &batch.results;
        assert_eq!(
            r.iter().map(|v| v.status).collect::<Vec<_>>(),
            [BelowMinimumDuration, Ok, Ok, InvalidInput]
        );
        assert!(!r[0].escalated && !r[1].escalated && r[2].escalated);
        assert!(r[2].d_alpha_dt.is_none());
        let tol = if matches!(precision, ReachPrecision::F64) {
            1e-12
        } else {
            1e-5
        };
        assert!((r[1].seconds.unwrap() - 3.).abs() < tol);
        assert!((r[1].d_alpha_dt.unwrap() + 8. / 27.).abs() < tol);
    }
}

#[test]
fn duration_direct_projection() {
    use chronopath::{duration::DurationStatus, grid::ReachGrid, reachability::Interval};
    let rest = Interval::new(0., 0.).unwrap();
    for precision in [ReachPrecision::F64, ReachPrecision::F32] {
        let gpu = DurationCuda::new(precision).unwrap();
        for (n, speed, acc, coupling, irregular) in [
            (100, 2., 1., 0., false),
            (128, 1.7, 1.3, 0., false),
            (64, 2., 1., 0.25, false),
            (128, 2., 1., 0., true),
        ] {
            let nodes: Vec<_> = (0..=n)
                .map(|i| {
                    let t = i as f64 / n as f64;
                    if irregular { t * (0.65 + 0.35 * t) } else { t }
                })
                .collect();
            let mut g = ReachGrid::new(&nodes).unwrap();
            for i in 0..n {
                g.add(i, 1., coupling, -acc, acc).unwrap();
                g.add(i, 0., 1., 0., speed * speed).unwrap();
            }
            let batch = gpu.solve(&[(g, rest, rest)], &[3.]).unwrap();
            let r = &batch.results[0];
            assert_eq!(r.status, DurationStatus::Ok);
            assert!(!r.escalated);
        }
    }
}

#[test]
fn duration_projected_stage_tangent() {
    use chronopath::{
        duration::{DurationStatus, solve_duration},
        grid::ReachGrid,
        reachability::Interval,
    };
    let z = Interval::new(0., 1.).unwrap();
    for precision in [ReachPrecision::F64, ReachPrecision::F32] {
        let gpu = DurationCuda::new(precision).unwrap();
        for (k, j) in [(52, 52), (28, 52), (14, 23)] {
            let h = 2f64.powi(-k);
            let length = if k == 52 { 1. } else { h };
            let a = 2f64.powi(k - j - 1);
            for limit in [a.next_down(), a, a.next_up(), 2.] {
                let mut g = ReachGrid::new(&[0., h / 2., length]).unwrap();
                g.add(0, 1., 0., -2., limit).unwrap();
                if limit == 2. {
                    g.add(1, 0., 3., 0., 3. + 2f64.powi(1 - j)).unwrap();
                } else {
                    g.add(1, 0., 1., 0., 2.).unwrap();
                }
                let t = 1.5 * length;
                let cpu = solve_duration(&g, z, z, t);
                let batch = gpu.solve(&[(g.clone(), z, z)], &[t]).unwrap();
                let r = &batch.results[0];
                assert_eq!(r.status, DurationStatus::Ok);
                if k != 14 || matches!(precision, ReachPrecision::F32) {
                    assert!(r.escalated);
                }
                assert!((r.u[0] / cpu.u[0] - 1.).abs() < 1e-14);
                assert!((r.du_dt[0] / cpu.du_dt[0] - 1.).abs() < 1e-14);
                assert_eq!(r.jvp(&g, &[0.; 3], &[0.; 3], 1.).unwrap().u, r.du_dt);
            }
        }
    }
}

#[test]
fn fp64_wave_continuation() {
    let n = 200;
    let nodes: Vec<_> = (0..=n).map(|i| i as f64 / n as f64).collect();
    let mut fixed = vec![None; n + 1];
    fixed[0] = Some(0.);
    fixed[n] = Some(0.);
    let mut g = Grid::new(&nodes, &fixed).unwrap();
    let mut original = Vec::new();
    for (i, &s) in nodes[..n].iter().enumerate() {
        let joint = Joint {
            tangent: 0.7 + 0.3 * (3.1 * s).sin(),
            curvature: 0.93 * (3.1 * s).cos(),
            velocity: Bounds::new(-1.3, 1.3).unwrap(),
            acceleration: Bounds::new(-2.1, 2.1).unwrap(),
        };
        for row in rows(&[joint], &[]).unwrap() {
            original.push((i, row));
            if i > 0 || row.a != 0. {
                g.add(i, Left, row).unwrap();
            }
        }
    }
    let mus = [0.004, 1e-4, 1e-6, 1e-8, 1e-9, 1e-10];
    let batch = CudaF64::new()
        .unwrap()
        .solve_f64(&vec![g.clone(); mus.len()], &mus)
        .unwrap();
    for (&mu, result) in mus.iter().zip(batch.results()) {
        let cpu = g
            .barrier(Options {
                mu,
                ..Options::default()
            })
            .unwrap();
        assert!(cpu.min_slack.unwrap() > 0.);
        println!(
            "wave {mu:e} CPU {} {} CUDA {:?}",
            cpu.seconds,
            cpu.scaled_residual,
            result
                .as_ref()
                .map(|p| (p.seconds, p.residual, p.device_residual, p.iterations))
        );
        let y = match result {
            Ok(y) => y,
            Err(Error::PrecisionLimit | Error::IterationLimit) if mu <= 1e-8 => continue,
            Err(e) => panic!("mu={mu} {e:?}"),
        };
        assert!(y.residual <= 1e-9 && y.device_residual <= 1e-9 && y.iterations <= 100);
        assert!((y.seconds - cpu.seconds).abs() < 1e-9);
        for &(i, r) in &original {
            let u = (y.x[i + 1] - y.x[i]) / (2. * (nodes[i + 1] - nodes[i]));
            assert!(r.bounds.contains(r.a.mul_add(u, r.b * y.x[i])));
        }
    }
}

#[test]
fn fp64_psd_continuation() {
    use chronopath::barrier::QuadraticCost;
    let gpu = CudaF64::new().unwrap();
    for (h, widths, a, c, d, time_weight) in [
        (
            0.04971498466121203,
            [
                1.5778939214234375,
                2.030586846290974e-8,
                1.8453281254733875,
                1.1552614825892622,
            ],
            0.0004031840729796042,
            0.004901659233248946,
            -0.0014331160812914522,
            0.0009338113568995225,
        ),
        (
            0.0019626134785464674,
            [
                1.7265009021764768,
                6.157978242965197e-8,
                1.4177784019330963,
                1.9593006491469231,
            ],
            1.2938791042519128e-7,
            2.347012365833834e-7,
            -2.8602461146603743e-8,
            0.0017317055012756755,
        ),
    ] {
        let mut g = Grid::new(
            &[0., h, 2. * h, 3. * h, 4. * h],
            &[Some(1.), None, None, None, Some(1.)],
        )
        .unwrap();
        for (i, w) in widths.into_iter().enumerate() {
            g.add(
                i,
                Left,
                Row::new(2. * h, 0., Bounds::new(-w, w).unwrap()).unwrap(),
            )
            .unwrap();
        }
        let cost = QuadraticCost {
            time_weight,
            stages: vec![[a, 0., c, 0., d]; 4],
        };
        let batch = gpu.solve_with_cost(&[g], &[1e-10], Some(&[cost])).unwrap();
        let y = batch.results()[0].as_ref().unwrap();
        assert!(y.residual <= 1e-9 && y.device_residual <= 1e-9 && y.iterations <= 100);
        for (x, w) in y.x.windows(2).zip(widths) {
            assert!((x[1] - x[0]).abs() < w);
        }
    }
}

#[test]
fn fp64_coupled_minimum_time_retry() {
    let gpu = CudaF64::new().unwrap();
    for (id, h, widths, mu) in [
        (
            283,
            0.00037914742421234384,
            [
                6.544282227711653e-07,
                0.002620198229357208,
                0.011220098086048413,
                1.8225469608978112e-07,
                4.859037017903013e-07,
                1.06181261267044e-07,
                3.181331394208993e-07,
                0.00015389954559672447,
            ],
            1e-07,
        ),
        (
            3215,
            0.0006441369669794036,
            [
                1.0057435118595221e-07,
                3.638968885729633e-05,
                0.5681922575891064,
                0.00039671422590123917,
                1.528098126671068e-07,
                3.667634636234745e-07,
                3.124905549887404e-07,
                0.00012524929115026678,
            ],
            0.0001,
        ),
        (
            3427,
            0.0003832128722303474,
            [
                0.0001412197832787907,
                0.009636878422182358,
                0.6722113739646532,
                4.7587882181516286e-08,
                1.3288608526681492e-05,
                8.046031578142437e-07,
                0.00014451609740436105,
                2.386337250633858e-06,
            ],
            1e-05,
        ),
    ] {
        let nodes: Vec<_> = (0..=8).map(|i| i as f64 * h).collect();
        let mut f = vec![None; 9];
        f[0] = Some(1.);
        f[8] = Some(1.);
        let mut g = Grid::new(&nodes, &f).unwrap();
        for (i, w) in widths.into_iter().enumerate() {
            g.add(
                i,
                Left,
                Row::new(2. * h, 0., Bounds::new(-w, w).unwrap()).unwrap(),
            )
            .unwrap();
        }
        let batch = gpu.solve_f64(&[g], &[mu]).unwrap();
        let y = batch.results()[0]
            .as_ref()
            .unwrap_or_else(|err| panic!("lane {id}: {err:?}"));
        assert!(y.residual <= 1e-9 && y.device_residual <= 1e-9 && y.iterations <= 100);
        assert!(y.x.iter().all(|&x| x > 0.));
        for ((x, span), width) in y.x.windows(2).zip(nodes.windows(2)).zip(widths) {
            let u = (x[1] - x[0]) / (2. * (span[1] - span[0]));
            assert!((2. * h * u).abs() < width);
        }
    }
}

#[test]
fn fp64_row_and_workspace_edges() {
    for n in [17, 33, 65] {
        let rows = 128 * (n - 1);
        for m in [rows - 1, rows] {
            let batch = (1 << 25) / (3 + 21 * n + 15 * m);
            assert!(ParamsF64::products(batch, n, m).is_ok());
            assert_eq!(ParamsF64::products(batch + 1, n, m), Err(Error::Allocation));
        }
        assert_eq!(ParamsF64::forward(1, n, rows + 1), Err(Error::Shape));
    }
    assert_eq!(
        ParamsF64::products(1, usize::MAX, usize::MAX),
        Err(Error::Shape)
    );
    let gpu = CudaF64::new().unwrap();
    let mut g = graded_f64(65, 126);
    for rows in 8191..=8193 {
        g.add(
            (rows - 8191) / 2,
            Left,
            Row::new(1., 0., Bounds::new(-1., 1.).unwrap()).unwrap(),
        )
        .unwrap();
        let result = gpu.phase_one(std::slice::from_ref(&g));
        if rows <= 8192 {
            assert!(result.unwrap()[0].is_ok());
        } else {
            assert_eq!(result, Err(Error::Shape));
        }
    }
}
