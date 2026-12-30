use chronopath::jerk::*;
const MODELS: [Model; 3] = [Model::A, Model::B, Model::CThenB];
fn grid(n: usize, power: f64) -> Vec<f64> {
    (0..n)
        .map(|i| (i as f64 / (n - 1) as f64).powf(power))
        .collect()
}
fn data(s: &[f64], d: usize, ends: [f64; 2]) -> Vec<f64> {
    let mut p = vec![2.; d];
    p.extend(vec![3.; d]);
    p.extend(vec![20.; d]);
    p.extend(ends);
    for order in 0..3 {
        for &t in s {
            for j in 0..d {
                let jet = if j == 0 {
                    [1., 0., 0.]
                } else if d <= 3 {
                    if j == 1 {
                        [2. * t, 2., 0.]
                    } else {
                        [3. * t * t, 6. * t, 6.]
                    }
                } else {
                    let mut a = [0.3 + 0.08 * j as f64, 0., 0.];
                    for knot in [0., 0.31, 0.64] {
                        if t >= knot {
                            let k = 0.04 * (j as f64 + 3. * knot).sin();
                            let z = t - knot;
                            a[0] += 3. * k * z * z;
                            a[1] += 6. * k * z;
                            a[2] += 6. * k;
                        }
                    }
                    a
                };
                p.push(jet[order]);
            }
        }
    }
    p
}
fn spec(s: &[f64], d: usize, stops: &[usize], model: Model, beta: f64) -> Spec {
    Spec::new(
        s,
        d,
        stops,
        Options {
            model,
            beta,
            ..Options::default()
        },
    )
    .unwrap()
}
fn solve(s: &Spec, p: &[f64]) -> Prepared {
    let sol = s.solve(Inputs::new(p, true)).unwrap();
    assert!(sol.result().feasible(), "{:?}", sol.result());
    assert!(sol.result().diagnostics.residual < 1e-9);
    assert!(sol.result().diagnostics.min_pivot > 0.);
    sol
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}, tolerance {tol}")
}
#[test]
fn unbounded_constant_path() {
    let g = grid(3, 1.);
    let mut p = data(&g, 1, [0.; 2]);
    p[5..8].fill(0.);
    for model in MODELS {
        let sol = spec(&g, 1, &[], model, 0.05)
            .solve(Inputs::new(&p, true))
            .unwrap();
        assert_ne!(sol.result().status, Status::Ok, "{model:?}");
        assert!(!sol.has_sensitivities());
        let mut y = [f64::NAN; 8];
        let mut dp = [f64::NAN; 14];
        sol.jvp(&[1.; 14], &mut y).unwrap();
        sol.vjp(&[1.; 8], &mut dp).unwrap();
        assert_eq!(y, [0.; 8]);
        assert_eq!(dp, [0.; 14]);
    }
}

#[test]
fn small_line_jerk_sensitivity() {
    let g = grid(3, 1.);
    let mut p = data(&g, 1, [0.; 2]);
    p[5..8].fill(1e-10);
    for model in [Model::B, Model::CThenB] {
        let s = spec(&g, 1, &[], model, 0.05);
        let mut run = |j| {
            p[2] = j;
            solve(&s, &p)
        };
        let sol = run(1e6);
        assert!(sol.has_sensitivities());
        close(sol.x().unwrap()[1] / 8_420_730_130.647_243, 1., 1e-8);
        let h = 10.;
        let fd = (run(1e6 + h).x().unwrap()[1] - run(1e6 - h).x().unwrap()[1]) / (2. * h);
        let mut d = [0.; 14];
        d[2] = 1.;
        let mut w = [0.; 8];
        w[2] = 1.;
        let mut y = [0.; 8];
        let mut dp = [0.; 14];
        sol.jvp(&d, &mut y).unwrap();
        sol.vjp(&w, &mut dp).unwrap();
        for derivative in [y[2], dp[2]] {
            close(derivative / 2_325.722_15, 1., 1e-5);
            close(derivative / fd, 1., 1e-5);
        }
    }
}

#[test]
fn bounded_stationary_center() {
    let g = grid(3, 1.);
    let mut p = data(&g, 1, [0.; 2]);
    p[5..8].copy_from_slice(&[-1., 0., 1.]);
    p[8..11].fill(2.);
    for model in [Model::B, Model::CThenB] {
        let sol = solve(&spec(&g, 1, &[], model, 0.05), &p);
        assert!(sol.x().unwrap()[1] < 1.5);
    }
}

#[test]
fn braking_and_status() {
    let g = grid(3, 1.);
    let s = spec(&g, 1, &[], Model::B, 0.05);
    for ends in [[1., 0.], [0., 1.]] {
        let mut p = data(&g, 1, ends);
        p[2] = 0.25;
        let sol = solve(&s, &p);
        close(sol.x().unwrap()[1], 0.5750297677216659, 1e-10);
        p[1] = 1.;
        p[3] *= 1.8;
        p[4] *= 1.8;
        let mut input = Inputs::new(&p, true);
        assert_eq!(s.solve(input).unwrap().result().status, Status::Infeasible);
        for a in [[1., 0.], [0., -1.]] {
            input.accelerations = a;
            assert_eq!(s.solve(input).unwrap().result().status, Status::Unresolved);
        }
        assert_eq!(
            s.solve(Inputs::new(&p, false)).unwrap().result().status,
            Status::Unresolved
        );
    }
    for (v, status) in [
        (-0.1, Status::Infeasible),
        (2., Status::Unresolved),
        (2.1, Status::Infeasible),
    ] {
        assert_eq!(
            s.solve(Inputs::new(&data(&g, 1, [v, 0.]), true))
                .unwrap()
                .result()
                .status,
            status
        );
    }
}
#[test]
fn structure_and_stops() {
    let g = grid(9, 1.);
    for stops in [&[0, 3], &[2, 2], &[4, 3], &[3, 8]] {
        assert!(Spec::new(&g, 1, stops, Options::default()).is_err())
    }
    for d in [0, usize::MAX] {
        assert!(Spec::new(&g, d, &[], Options::default()).is_err())
    }
    for g in [&[0., 0., 1.], &[0., f64::NAN, 1.], &[0., 1., 2.]] {
        assert!(Spec::new(g, 1, &[], Options::default()).is_err())
    }
    let p = data(&g, 1, [0.; 2]);
    for stops in [&[1, 4], &[4, 5], &[3, 7]] {
        assert_eq!(
            spec(&g, 1, stops, Model::A, 0.05)
                .solve(Inputs::new(&p, true))
                .unwrap()
                .result()
                .status,
            Status::Unresolved
        );
    }
    for model in MODELS {
        let s = spec(&g, 1, &[2, 5], model, 0.05);
        assert_eq!(
            s.free_indices(),
            [
                None,
                Some(0),
                None,
                Some(1),
                Some(2),
                None,
                Some(3),
                Some(4),
                None
            ]
        );
        let sol = solve(&s, &p);
        for i in [2, 5] {
            assert_eq!(sol.x().unwrap()[i], 0.);
            assert_eq!(sol.result().output[18 + i - 1], 0.);
        }
        for k in 0..p.len() {
            let mut bad = p.clone();
            bad[k] = f64::NAN;
            assert!(matches!(
                s.solve(Inputs::new(&bad, true)),
                Err(JerkError::InvalidInput(_))
            ))
        }
    }
}
#[test]
fn multistart() {
    for n in [13, 25, 49] {
        for power in [1., 1.6] {
            for d in [2, 3, 7] {
                for stop in [false, true] {
                    let g = grid(n, power);
                    let p = data(&g, d, if stop { [0.; 2] } else { [0.1; 2] });
                    let stops = if stop { vec![n / 2] } else { vec![] };
                    for model in MODELS {
                        let run = |beta| solve(&spec(&g, d, &stops, model, beta), &p);
                        println!("case {n} {power} {d} {stop} {model:?}");
                        let a = run(0.05);
                        let b = run(0.3);
                        let diag = &a.result().diagnostics;
                        let mut max = 0.0_f64;
                        for (u, v) in a.result().output.iter().zip(&b.result().output) {
                            max = max.max((u - v).abs());
                        }
                        println!(
                            "result {} {:.3e} {:.3e} {:.3e} {:.3e} {} {}",
                            a.result().duration(),
                            diag.residual,
                            diag.condition,
                            diag.scaled_condition,
                            max,
                            diag.shifts,
                            diag.anchors
                        );
                        close(a.result().duration(), b.result().duration(), 1e-9);
                        assert!(max < 1e-8);
                    }
                }
            }
        }
    }
}

#[test]

fn shifted() {
    let g = grid(4, 1.);
    let mut p = data(&g, 1, [0.; 2]);
    let t = 0.3 * g[2] * (1. - g[2]);
    p[15] = -0.5;
    p[2] = 1.0001 * t.sqrt() * (0.3 + 0.5 * t);
    let s = spec(&g, 1, &[], Model::B, 0.3);
    let sol = solve(&s, &p);
    assert!(sol.result().diagnostics.shifts > 0);
    let mut w = vec![0.; s.output_len()];
    w[0] = 1.;
    let mut grad = vec![0.; p.len()];
    let residual = sol.vjp(&w, &mut grad).unwrap();
    assert!(residual <= 128. * f64::EPSILON);
    let h = 1e-6;
    p[2] += h;
    let a = solve(&s, &p).result().duration();
    p[2] -= 2. * h;
    let b = solve(&s, &p).result().duration();
    close(grad[2], (a - b) / (2. * h), 1e-7);
    println!(
        "shift count {} backward residual {residual:e}",
        sol.result().diagnostics.shifts
    );
}
fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn products(s: &Spec, p: &[f64], d: usize) {
    let sol = solve(s, p);
    let mut seed = 103u64;
    let mut draw = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 11) as f64) * 2_f64.powi(-52) - 1.
            })
            .collect::<Vec<_>>()
    };
    let mut jvp = vec![0.; s.output_len()];
    let mut vjp = vec![0.; p.len()];
    let mut gap = 0.0_f64;
    let mut weights = Vec::new();
    for _ in 0..6 {
        let dir = draw(p.len());
        weights = draw(jvp.len());
        assert!(sol.jvp(&dir, &mut jvp).unwrap() <= 128. * f64::EPSILON);
        assert!(sol.vjp(&weights, &mut vjp).unwrap() <= 128. * f64::EPSILON);
        gap = gap.max((inner(&jvp, &weights) - inner(&dir, &vjp)).abs());
    }
    assert!(gap < 1e-12, "{gap:e}");
    let mut max = 0.0_f64;
    let mut weighted = 0.0_f64;
    for col in 0..p.len() {
        let mut dir = vec![0.; p.len()];
        dir[col] = 1.;
        sol.jvp(&dir, &mut jvp).unwrap();
        let shifted = |delta| {
            let mut q = p.to_vec();
            q[col] += delta;
            solve(s, &q)
        };
        let right = (3 * d..3 * d + 2).contains(&col) && p[col] == 0.;
        let mut coarse = vec![0.; jvp.len()];
        for h in [1e-5, 2e-6] {
            let plus = shifted(h);
            let other = shifted(if right { 2. * h } else { -h });
            let third = right.then(|| shifted(3. * h));
            let fd = plus
                .result()
                .output
                .iter()
                .zip(&other.result().output)
                .zip(&sol.result().output)
                .enumerate()
                .map(|(i, ((&a, &b), &v))| {
                    if let Some(c) = &third {
                        (18. * (a - v) - 9. * (b - v) + 2. * (c.result().output[i] - v)) / (6. * h)
                    } else {
                        (a - b) / (2. * h)
                    }
                })
                .collect::<Vec<_>>();
            for (row, (&a, &b)) in jvp.iter().zip(&fd).enumerate() {
                let err = (a - b).abs();
                max = max.max(err);
                assert!(
                    err < 2e-7 + 2e-6 * b.abs(),
                    "column {col} row {row} {a} {b}"
                );
                if h == 1e-5 {
                    coarse[row] = b
                } else if row == 0 || row == fd.len() - 1 {
                    let scale = if right { 125. } else { 25. };
                    close(a, b + (b - coarse[row]) / (scale - 1.), 1e-8)
                }
            }
            if h != 1e-5 {
                let b = inner(&weights, &fd);
                let a = inner(&weights, &coarse);
                let scale = if right { 125. } else { 25. };
                weighted = weighted.max((b + (b - a) / (scale - 1.) - vjp[col]).abs());
            }
        }
    }
    assert!(weighted < 5e-7);
    println!(
        "derivatives {:?} {d} {:?} {:?} {max:e} {weighted:e} {gap:e}",
        sol.result().model,
        &p[3 * d..3 * d + 2],
        s.free_indices()
    );
}
#[test]
fn every_column() {
    for model in MODELS {
        for d in [1, 2] {
            for stops in [vec![], vec![3]] {
                for ends in [[0., 0.], [0.08, 0.09]] {
                    let g = grid(7, 1.6);
                    let mut p = data(&g, d, ends);
                    if d == 2 {
                        p[1] = 0.55;
                        p[3] = 1.2;
                        p[5] = 6.;
                    }
                    products(&spec(&g, d, &stops, model, 0.05), &p, d);
                }
            }
        }
    }
}

#[test]
fn mask_and_parallel_parity() {
    let g = grid(13, 1.);
    let s = spec(&g, 1, &[], Model::B, 0.05);
    let p = data(&g, 1, [0.; 2]);
    let mut bad = p.clone();
    bad[3] = -1.;
    let mut invalid = p.clone();
    invalid[0] = f64::NAN;
    let lanes = [
        Inputs::new(&p, true),
        Inputs::new(&bad, true),
        Inputs::new(&p, false),
        Inputs::new(&invalid, true),
    ]
    .repeat(8);
    let batch = s.prepare_batch(&lanes).unwrap();
    let y = s.output_len();
    let mut weights = vec![f64::NAN; y * lanes.len()];
    let mut directions = vec![f64::NAN; p.len() * lanes.len()];
    let mut reference = vec![0.; p.len()];
    for (i, sol) in batch.lanes().iter().enumerate() {
        assert_eq!(
            sol.result().status,
            [
                Status::Ok,
                Status::Infeasible,
                Status::Unresolved,
                Status::InvalidInput
            ][i % 4]
        );
        if i % 4 != 3 {
            assert_eq!(
                sol.result().output,
                s.solve(lanes[i]).unwrap().result().output
            )
        }
        if i % 4 == 0 {
            weights[i * y..(i + 1) * y].fill(1.);
            directions[i * p.len()..(i + 1) * p.len()].fill(1.);
            sol.vjp(&vec![1.; y], &mut reference).unwrap();
        } else {
            assert_eq!(sol.result().output, vec![0.; y]);
            if i % 4 == 1 {
                weights[i * y..(i + 1) * y].fill(123.);
            }
        }
    }
    let j = batch.jvp(&directions).unwrap();
    let v = batch.vjp(&weights).unwrap();
    for (i, lane) in batch.lanes().iter().enumerate() {
        let mut jref = vec![1.; y];
        let mut vref = vec![1.; p.len()];
        lane.jvp(&directions[i * p.len()..(i + 1) * p.len()], &mut jref)
            .unwrap();
        lane.vjp(&weights[i * y..(i + 1) * y], &mut vref).unwrap();
        assert_eq!(j[i * y..(i + 1) * y], jref);
        assert_eq!(v[i * p.len()..(i + 1) * p.len()], vref);
    }
    assert_eq!(
        batch.batch_reduce(&weights).unwrap(),
        reference.iter().map(|v| 8. * v).collect::<Vec<_>>()
    );
    weights[0] = f64::NAN;
    assert!(batch.batch_reduce(&weights).is_err());
    let failed = s.prepare_batch(&lanes[1..4]).unwrap();
    assert_eq!(
        failed.batch_reduce(&weights[y..4 * y]).unwrap(),
        vec![0.; p.len()]
    );
    assert!(failed.batch_reduce(&[]).is_err());
}
#[test]
fn cap_switch_stationary_and_reversal() {
    let g = grid(13, 1.);
    let mut p = data(&g, 2, [0.; 2]);
    let s = spec(&g, 2, &[], Model::A, 0.05);
    for i in 0..g.len() {
        p[8 + 2 * i + 1] = 1.;
    }
    let tied = solve(&s, &p);
    assert!(!tied.has_sensitivities());
    assert!(
        s.prepare_batch(&[Inputs::new(&p, true)])
            .unwrap()
            .batch_reduce(&vec![0.; s.output_len()])
            .is_err()
    );
    p[8 + 12] = 0.;
    p[8 + 13] = 0.;
    assert_eq!(
        s.solve(Inputs::new(&p, true)).unwrap().result().status,
        Status::InsufficientAccuracy
    );
    solve(&spec(&g, 2, &[], Model::B, 0.05), &p);
    for model in MODELS {
        for reverse in [false, true] {
            let mut p = data(&g, 2, [0.; 2]);
            for (i, &t) in g.iter().enumerate() {
                p[9 + 2 * i] = if reverse { 2. * t - 1. } else { 0. };
                p[9 + 2 * g.len() + 2 * i] = if reverse { 2. } else { 0. };
            }
            let s = spec(&g, 2, &[], model, 0.05);
            let before = solve(&s, &p);
            for pair in p[8..].chunks_exact_mut(2) {
                pair.swap(0, 1)
            }
            let after = solve(&s, &p);
            close(before.result().duration(), after.result().duration(), 1e-10);
        }
    }
}

#[test]
fn restoration_snapshot_and_sample_motion() {
    let g = grid(3, 1.);
    for model in MODELS {
        let s = spec(&g, 1, &[], model, 0.05);
        let mut p = data(&g, 1, [1., 0.]);
        p[6] = 3.;
        let sol = solve(&s, &p);
        assert!(sol.result().diagnostics.restoration_iterations > 0);
        let mut dir = vec![0.; p.len()];
        dir[3] = 1.;
        let mut dy = vec![0.; s.output_len()];
        sol.jvp(&dir, &mut dy).unwrap();
        let h = 1e-5;
        p[3] += h;
        let plus = solve(&s, &p);
        p[3] -= 2. * h;
        let minus = solve(&s, &p);
        let end = dy.len() - 1;
        close(
            dy[end],
            (plus.result().output[end] - minus.result().output[end]) / (2. * h),
            1e-8,
        );
        let tau = 0.37 * sol.result().duration();
        let frozen = tau + 0.5 * tau * tau * dy[4];
        assert!((frozen - dy[end]).abs() > 1e-4);
        p.fill(f64::NAN);
        let mut again = vec![0.; dy.len()];
        sol.jvp(&dir, &mut again).unwrap();
        assert_eq!(dy, again);
    }
}
#[test]
fn full_two_span_and_moving_cap() {
    let g = grid(3, 1.);
    for model in MODELS {
        let s = spec(&g, 1, &[], model, 0.05);
        let mut p = data(&g, 1, [0.; 2]);
        p[2] = 1.;
        products(&s, &p, 1);
    }
    let s = spec(&g, 2, &[], Model::A, 0.05);
    let mut p = data(&g, 2, [0.; 2]);
    p[1] = 0.8;
    let sol = solve(&s, &p);
    let mut dir = vec![0.; p.len()];
    dir[1] = 1.;
    let mut y = vec![0.; s.output_len()];
    sol.jvp(&dir, &mut y).unwrap();
    let h = 1e-5;
    p[1] += h;
    let plus = solve(&s, &p);
    p[1] -= 2. * h;
    let minus = solve(&s, &p);
    close(
        y[0],
        (plus.result().duration() - minus.result().duration()) / (2. * h),
        1e-8,
    );
    let t = sol.x().unwrap()[1];
    let velocity_only = 0.02 * 0.8 / (0.8_f64.powi(2) - t).powi(2);
    let mut velocity_seed = vec![0.; p.len()];
    velocity_seed[0] = 1.;
    let mut other = vec![0.; y.len()];
    sol.jvp(&velocity_seed, &mut other).unwrap();
    let frozen = other[0] * velocity_only / (0.04 / (4. - t).powi(2));
    assert!((y[0] - frozen).abs() > 1e-5);
}

const LIMITS: [[f64; 3]; 4] = [[3., 5., 4.], [2., 1., 4.], [0.5, 1., 4.], [0.25, 3., 4.]];

#[test]
fn auto_profiles() {
    for model in MODELS {
        for (n, d, power, ends, stops) in [
            (3, 1, 1., [0.; 2], vec![]),
            (13, 2, 1.2, [0.1, 0.2], vec![]),
            (49, 2, 1., [0.; 2], vec![24]),
            (49, 2, 1., [0.; 2], vec![]),
            (193, 7, 1., [0.; 2], vec![]),
            (256, 1, 1., [0.; 2], vec![]),
            (257, 1, 1., [0.; 2], vec![]),
            (1024, 1, 1., [0.; 2], vec![]),
        ] {
            let g = grid(n, power);
            let p = data(&g, d, ends);
            let a = spec(&g, d, &stops, model, 1.)
                .solve_auto(Inputs::new(&p, true))
                .unwrap();
            eprintln!(
                "{model:?} n={n} d={d} stops={stops:?} T={} kappa={}",
                a.duration(),
                a.diagnostics[12]
            );
            if d == 2 {
                let k7 = match (n, stops.is_empty(), model == Model::A) {
                    (13, _, true) => 1.2879763449120054,
                    (13, _, false) => 1.2692392334490716,
                    (_, true, true) => 1.435322460667265,
                    (_, true, false) => 1.3963236311567813,
                    (_, false, true) => 2.0127772773235653,
                    (_, false, false) => 1.873433292674901,
                };
                close(a.duration() / k7, 1., 0.005);
            }
            assert!(a.feasible() && a.diagnostics[21] > 0.);
            assert!(a.output.iter().chain(&a.diagnostics).all(|x| x.is_finite()));
            assert!(a.converged());
            for i in stops {
                assert_eq!(a.output[1 + i], 0.);
            }
        }
    }
}
#[test]
fn auto_line_scaling() {
    let g = grid(49, 1.);
    for model in MODELS {
        let s = spec(&g, 1, &[], model, 1.);
        let k7 = if model == Model::A {
            [
                2.2404388065838554,
                2.0705202331495176,
                2.5113119205161376,
                4.2983722729474385,
            ]
        } else {
            [
                1.4534806166320593,
                2.02084880179434,
                2.510901568158746,
                4.292338046417713,
            ]
        };
        for (limits, reference) in LIMITS.into_iter().zip(k7) {
            let mut p = data(&g, 1, [0.; 2]);
            p[..3].copy_from_slice(&limits);
            let base = s.solve_auto(Inputs::new(&p, true)).unwrap();
            eprintln!("{model:?} {limits:?} T={}", base.duration());
            close(base.duration() / reference, 1., 0.005);
            assert!(base.converged());
            for (unit, h) in [(0.01, 1.), (100., 1.), (1., 0.01), (1., 100.)] {
                let mut q = p.clone();
                for (i, v) in q[..3].iter_mut().enumerate() {
                    *v *= unit / f64::powi(h, i as i32 + 1)
                }
                for v in &mut q[5..] {
                    *v *= unit
                }
                let b = s.solve_auto(Inputs::new(&q, true)).unwrap();
                assert!(
                    b.converged(),
                    "{model:?} {limits:?} {unit} {h} {:?}",
                    b.diagnostics
                );
                close(base.duration(), b.duration() / h, 1e-8);
                close(base.mu_final(), b.mu_final() / h, 1e-15);
            }
        }
    }
}

#[test]
fn auto_lane_isolation() {
    let g = grid(3, 1.);
    let p = data(&g, 1, [0.; 2]);
    let mut slow = p.clone();
    slow[0] = 0.25;
    let mut missing = p.clone();
    missing[5..8].fill(0.);
    let mut invalid = p.clone();
    invalid[0] = f64::NAN;
    for model in MODELS {
        let s = spec(&g, 1, &[], model, 0.01);
        let paths = [&p, &missing, &slow, &invalid].map(|p| Inputs::new(p, true));
        let baseline = paths[..3]
            .iter()
            .map(|&p| s.solve_auto(p).unwrap())
            .collect::<Vec<_>>();
        assert!(baseline[0].duration() < baseline[2].duration());
        assert_ne!(baseline[0].mu_final(), baseline[2].mu_final());
        assert_eq!(baseline[1].status, Status::InsufficientAccuracy);
        for b in [1, 32, 256] {
            let inputs = paths.into_iter().cycle().take(b).collect::<Vec<_>>();
            let lanes = s.prepare_auto_batch(&inputs).unwrap();
            assert_eq!(lanes.len(), b);
            for (i, lane) in lanes.iter().enumerate() {
                if i % 4 == 3 {
                    assert_eq!(lane.status, Status::InvalidInput)
                } else {
                    assert_eq!(lane.output, baseline[i % 4].output);
                    assert_eq!(lane.diagnostics, baseline[i % 4].diagnostics);
                }
                if !lane.feasible() {
                    assert_eq!(lane.output, [0.; 8]);
                    assert_eq!(lane.diagnostics[23], 7.);
                    assert!(lane.diagnostics.iter().all(|v| v.is_finite()));
                }
            }
        }
    }
}
