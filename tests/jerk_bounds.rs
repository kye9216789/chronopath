use EndpointKind::*;
use chronopath::jerk::*;
const MODELS: [Model; 3] = [Model::A, Model::B, Model::CThenB];

fn spec(
    grid: &[f64],
    d: usize,
    stops: &[usize],
    model: Model,
    endpoints: [EndpointKind; 2],
    velocity: VelocityLayout,
) -> Spec {
    Spec::with_layout(
        grid,
        d,
        stops,
        Options {
            model,
            mu: 0.002,
            beta: 0.04,
            tolerance: Some(2e-13),
            ..Default::default()
        },
        Layout {
            endpoints,
            velocity,
        },
    )
    .unwrap()
}
fn solve(s: &Spec, p: &[f64]) -> Prepared {
    let z = s.solve(Inputs::new(p, true)).unwrap();
    assert!(z.result().feasible(), "{:?} {:?}", s.packing(), z.result());
    z
}
fn six(model: Model, ends: [EndpointKind; 2], payload: &[f64], dip: f64) -> (Spec, Vec<f64>) {
    let grid = (0..25).map(|i| i as f64 / 24.).collect::<Vec<_>>();
    let s = spec(&grid, 6, &[], model, ends, VelocityLayout::Node);
    let mut p = vec![];
    for &t in &grid {
        p.push(1.48 - dip * (-((t - 0.5) / 0.112).powi(2)).exp());
        p.extend([1.6; 5]);
    }
    for base in [4., 40.] {
        p.extend((0..6).map(|j| base + j as f64))
    }
    p.extend(payload);
    for k in 0..3 {
        for &t in &grid {
            for [a, b, c] in [
                [0.86, 0.19, -0.27],
                [0.22, -0.74, 1.13],
                [-0.12, 0.14, 0.36],
                [0.24, -0.27, 0.18],
                [-0.16, 0.25, -0.22],
                [0.11, 0.13, -0.38],
            ] {
                p.push([a + b * t + c * t * t / 2., b + c * t, c][k]);
            }
        }
    }
    assert_eq!(p.len(), s.param_len());
    (s, p)
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn direction(n: usize, phase: f64) -> Vec<f64> {
    let mut a = (0..n)
        .map(|i| ((i as f64 + 1.) * phase).sin())
        .collect::<Vec<_>>();
    let norm = dot(&a, &a).sqrt();
    for v in &mut a {
        *v /= norm
    }
    a
}
fn products(s: &Spec, p: &[f64], z: &Prepared, d: &[f64], w: &[f64]) -> [f64; 3] {
    let mut j = vec![0.; s.output_len()];
    let mut g = vec![0.; p.len()];
    z.jvp(d, &mut j).unwrap();
    z.vjp(w, &mut g).unwrap();
    let adj = (dot(&j, w) - dot(&g, d)).abs();
    let h = if d.contains(&1.) { 0.00015 } else { 0.001 };
    let [a, b, c, e] = [-2., -1., 1., 2.].map(|k| {
        let q = p
            .iter()
            .zip(d)
            .map(|(v, u)| v + h * k * u)
            .collect::<Vec<_>>();
        solve(s, &q).result().output.clone()
    });
    let fd = (0..j.len())
        .map(|i| ((a[i] - e[i]) + 8. * (c[i] - b[i])) / (12. * h))
        .collect::<Vec<_>>();
    let forward = fd
        .iter()
        .zip(&j)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    let reverse = (dot(&fd, w) - dot(&g, d)).abs();
    assert!(
        adj <= 1e-12 && forward <= 1e-7 && reverse <= 1e-7,
        "adj {adj:e} jvp {forward:e} vjp {reverse:e}"
    );
    [adj, forward, reverse]
}
#[test]
fn six_axis_products_and_continuation() {
    let cases: &[([EndpointKind; 2], &[f64])] = &[
        ([Fixed, Free], &[0.6]),
        ([Fixed, Free], &[0.6]),
        ([Fixed, Box], &[0.6, 0.28, 1.18]),
        ([Box, Box], &[0., 1.3, 0.27, 1.17]),
        ([Free, Free], &[]),
        ([Box, Fixed], &[0.12, 1.2, 0.6]),
        ([Box, Free], &[0.25, 1.24]),
        ([Fixed, Free], &[0.]),
        ([Box, Fixed], &[0.12, 1.2, 0.]),
    ];
    let mut peaks = [0f64; 3];
    for (case, &(ends, payload)) in cases.iter().enumerate() {
        for model in MODELS {
            let (s, p) = six(model, ends, payload, if case == 0 { 0. } else { 0.78 });
            let z = solve(&s, &p);
            assert_eq!(z.result().output.len(), 189);
            let reference = Reference { model, ends, p: &p };
            reference.check(&z);

            if case < 2 && model == Model::B {
                assert!((z.result().duration() - [0.742199097, 0.909922413][case]).abs() < 1e-8);
            }
            let mut d = direction(p.len(), 1.71 + case as f64);
            for k in 162..162 + payload.len() {
                if p[k] == 0. {
                    d[k] = 0.
                }
            }
            let w = direction(189, 2.17 + case as f64);
            for (peak, v) in peaks.iter_mut().zip(products(&s, &p, &z, &d, &w)) {
                *peak = peak.max(v)
            }
            if case == 3 {
                for k in [0, 72, 74, 144, 163, 164, 165, 238, 388, 538] {
                    let mut axis = vec![0.; p.len()];
                    axis[k] = 1.;
                    for (peak, v) in peaks.iter_mut().zip(products(&s, &p, &z, &axis, &w)) {
                        *peak = peak.max(v)
                    }
                }
            }
            let auto = s.solve_auto(Inputs::new(&p, true)).unwrap();
            assert!(
                auto.converged(),
                "{model:?} case {case} {} {:?}",
                auto.reason,
                auto.diagnostics
            );
            let (_, margin) =
                reference.gradient(&auto.output[1..=25], auto.mu_final(), Some(&auto.output));
            assert!((margin - auto.diagnostics[21]).abs() < 1e-11);
            let boxes = ends.iter().filter(|&&k| k == Box).count();
            let terms = z.resolved_indices().iter().flatten().count()
                + boxes
                + 6 * (25 + 96 + if model == Model::A { 46 } else { 23 });
            let ratio = auto.mu_final() * terms as f64 / auto.duration();
            if model == Model::A {
                assert!(auto.diagnostics[19] >= ratio - 1e-15)
            } else {
                assert_eq!(ratio, auto.diagnostics[19])
            }
            assert!(auto.diagnostics[19] <= 0.0025 && auto.diagnostics[21] > 0.);
        }
    }
    println!("six-axis adjoint, JVP, VJP maxima {peaks:?}");
}
#[test]
fn restore_dip() {
    for payload in [[1.15, 1.46, 0.92, 1.3], [1.12, 1.35, 0.39, 0.58]] {
        for model in MODELS {
            let (s, p) = six(model, [Box, Box], &payload, 0.78);
            let z = solve(&s, &p);
            println!("stress {model:?} {:?}", z.result().diagnostics);
            assert!(z.result().diagnostics.restoration_iterations > 0)
        }
    }
}

struct Reference<'a> {
    model: Model,
    ends: [EndpointKind; 2],
    p: &'a [f64],
}
impl Reference<'_> {
    fn gradient(&self, x: &[f64], mu: f64, y: Option<&[f64]>) -> ([f64; 25], f64) {
        let p = self.p;
        let offset = p.len() - 450;
        let mut g = [0.; 25];
        let mut time = 0.;
        let mut payload = 162;
        let mut margin = 1f64;
        for (i, kind) in [0, 24].into_iter().zip(self.ends) {
            match kind {
                Fixed => assert_eq!(x[i], p[payload].powi(2)),
                Box => {
                    let lo = p[payload];
                    let hi = p[payload + 1];
                    assert!(x[i] > lo * lo && x[i] < hi * hi);
                    let v = x[i].sqrt();
                    margin = margin.min((v - lo) / v).min((hi - v) / hi);
                    g[i] += mu / (hi * hi - x[i]) - mu / (x[i] - lo * lo);
                }
                Free => {
                    assert!(x[i] > 0.);
                    g[i] -= mu / x[i]
                }
                Lower => unreachable!(),
            }
            payload += kind.width()
        }
        let h = 1. / 12.;
        for i in 0..25 {
            let v = x[i].sqrt();
            let mut alpha = 0f64;
            for j in 0..6 {
                let k = 6 * i + j;
                let q = p[offset + k];
                alpha = alpha.max((q / p[k]).abs());
                margin = margin.min(1. - q.abs() * v / p[k]);
                let slack = p[k].powi(2) - q * q * x[i];
                assert!(slack > 0.);
                g[i] += mu * q * q / slack;
            }
            if i < 24 {
                let u = (x[i + 1] - x[i]) / h;
                let sum = v + x[i + 1].sqrt();
                time += h / sum;
                if let Some(y) = y {
                    assert!((u - y[26 + i]).abs() < 1e-12)
                }
                for k in [i, i + 1] {
                    if x[k] > 0. {
                        g[k] -= h / (2. * x[k].sqrt() * sum * sum)
                    }
                    for j in 0..6 {
                        let q = p[offset + 6 * k + j];
                        let r = p[offset + 150 + 6 * k + j];
                        let a = q * u + r * x[k];
                        let limit = p[150 + j];
                        margin = margin.min(1. - a.abs() / limit);
                        assert!(a.abs() < limit);
                        let c = 2. * mu * a / (limit * limit - a * a);
                        g[i] -= c * q / h;
                        g[i + 1] += c * q / h;
                        g[k] += c * r;
                    }
                }
            }
            if i == 0 || i == 24 {
                continue;
            }
            assert!(x[i] > 0.);
            g[i] -= mu / x[i];
            for j in 0..6 {
                let k = offset + i * 6 + j;
                let [q, r, b] = [p[k], p[k + 150], p[k + 300]];
                let coeff = [288. * q - 18. * r, b - 576. * q, 288. * q + 18. * r];
                let a = dot(&coeff, &x[i - 1..=i + 1]);
                let limit = p[156 + j];
                margin = margin.min(1. - v * a.abs() / limit);
                if let Some(y) = y {
                    assert!((y[50 + 6 * (i - 1) + j] - v * a).abs() < 1e-10)
                }
                let (slack, extra) = if self.model == Model::A {
                    let bound = limit * alpha * (1.5 - 0.5 * x[i] * alpha * alpha);
                    assert!(bound > a.abs());
                    (bound * bound - a * a, bound * limit * alpha.powi(3))
                } else {
                    (limit * limit / x[i] - a * a, a * a / x[i])
                };
                assert!(slack > 0.);
                for l in 0..3 {
                    g[i - 1 + l] += 2. * mu * a * coeff[l] / slack
                }
                g[i] += mu * extra / slack;
            }
        }
        assert!(margin > 0.);
        if let Some(y) = y {
            assert!((time - y[0]).abs() < 1e-12);
            let mut t = time * 0.37;
            for i in 0..24 {
                let dt = h / (x[i].sqrt() + x[i + 1].sqrt());
                if t <= dt {
                    let sigma = i as f64 / 24. + x[i].sqrt() * t + 0.5 * y[26 + i] * t * t;
                    assert!((sigma - y[188]).abs() < 1e-12);
                    break;
                }
                t -= dt;
            }
        }
        (g, margin)
    }
    fn check(&self, z: &Prepared) {
        let x: [f64; 25] = z.x().unwrap().try_into().unwrap();
        let (g, _) = self.gradient(&x, 0.002, Some(&z.result().output));
        let mut h = [[0.; 25]; 25];
        for (k, id) in z.resolved_indices().iter().enumerate() {
            if id.is_none() {
                h[k][k] = 1.;
                continue;
            }
            assert!(g[k].abs() < 1e-10, "dense gradient {}", g[k]);
            let [a, b] = [-1e-7, 1e-7].map(|step| {
                let mut perturbed = x;
                perturbed[k] += step;
                self.gradient(&perturbed, 0.002, None).0
            });
            for (l, idx) in z.resolved_indices().iter().enumerate() {
                if idx.is_none() {
                    continue;
                }
                h[l][k] = (b[l] - a[l]) / 2e-7;
                if k.abs_diff(l) > 2 {
                    assert_eq!(h[l][k], 0.)
                }
            }
        }
        for i in 0..25 {
            for j in 0..=i {
                let a = h[i][j] - dot(&h[i][..j], &h[j][..j]);
                h[i][j] = if i == j {
                    assert!(a > 0.);
                    a.sqrt()
                } else {
                    a / h[j][j]
                };
            }
        }
    }
}

fn line(n: usize, payload: &[f64]) -> Vec<f64> {
    let mut p = vec![2., 3., 20.];
    p.extend(payload);
    p.extend(vec![1.; n]);
    p.extend(vec![0.; 2 * n]);
    p
}
#[test]
fn packing_flags_and_widths() {
    for f in 0..32 {
        let layout = Layout::from_flags(f).unwrap();
        assert_eq!(layout.flags(), f);
        let pack = layout.packing(25, 6).unwrap();
        let e = layout.endpoints.iter().map(|k| k.width()).sum::<usize>();
        assert_eq!(pack.param_len(), if f < 16 { 468 + e } else { 612 + e });
        assert_eq!(pack.jet(24, 5)[2] + 1, pack.param_len());
        assert_eq!(pack.output_len(), 189);
    }
    assert!(Layout::from_flags(32).is_err());
    assert!(Layout::default().packing(usize::MAX, 2).is_err());
}
#[test]
fn lane_pins_and_right_derivatives() {
    let grid = [0., 0.31, 1.];
    let fixed = line(3, &[0., 0.6]);
    let tied = line(3, &[0., 0., 0.6, 0.6]);
    let open = line(3, &[0.1, 1.2, 0.3, 1.4]);
    let bad = line(3, &[1.2, 0.1, 0.3, 1.4]);
    for model in MODELS {
        let old = Spec::new(
            &grid,
            1,
            &[],
            Options {
                model,
                mu: 0.002,
                beta: 0.04,
                tolerance: Some(2e-13),
                ..Default::default()
            },
        )
        .unwrap();
        let s = spec(&grid, 1, &[], model, [Box, Box], VelocityLayout::Constant);
        let inputs = [&tied, &open, &bad].map(|p| Inputs::new(p, true));
        let batch = s.prepare_batch(&inputs).unwrap();
        let auto = s.prepare_auto_batch(&inputs).unwrap();
        let a = solve(&old, &fixed);
        let b = &batch.lanes()[0];
        assert_eq!(a.result().output, b.result().output);
        assert_eq!(
            old.solve_auto(Inputs::new(&fixed, true)).unwrap().output,
            auto[0].output
        );
        assert_eq!(auto[2].status, Status::InvalidInput);
        assert_eq!(b.resolved_indices(), &[None, Some(0), None]);
        assert_eq!(batch.lanes()[1].resolved_indices(), s.free_indices());
        assert_eq!(s.free_indices(), &[Some(0), Some(1), Some(2)]);
        assert_eq!(batch.lanes()[2].result().status, Status::InvalidInput);
        let mut d = vec![0.; fixed.len()];
        d[3] = 1.;
        let mut y = vec![0.; old.output_len()];
        a.jvp(&d, &mut y).unwrap();
        let mut dt = vec![0.; tied.len()];
        dt[3] = 2.;
        let dy = batch.jvp(&dt.repeat(3)).unwrap();
        assert_eq!(y, dy[..y.len()]);
        assert!(dy[2 * y.len()..].iter().all(|a| *a == 0.));
        let mut w = vec![0.; y.len()];
        w[0] = 1.;
        let mut g = vec![0.; fixed.len()];
        a.vjp(&w, &mut g).unwrap();
        let gt = batch.vjp(&w.repeat(3)).unwrap();
        assert_eq!(gt[3..7], [g[3] / 2., g[3] / 2., g[4] / 2., g[4] / 2.]);
        let [f1, f2] =
            [1e-5, 2e-5].map(|h| solve(&s, &line(3, &[h, h, 0.6, 0.6])).result().duration());
        assert!(((4. * f1 - f2 - 3. * a.result().duration()) / 2e-5 - y[0]).abs() < 1e-7);
        let z = &batch.lanes()[1];
        products(
            &s,
            &open,
            z,
            &direction(open.len(), 2.35),
            &direction(y.len(), 1.6),
        );
    }
}
#[test]
fn screens_and_strict_interior() {
    let s = spec(
        &[0., 0.5, 1.],
        1,
        &[],
        Model::A,
        [Box, Lower],
        VelocityLayout::Constant,
    );
    for payload in [
        [-1., 1., 0.],
        [1., 0., 0.],
        [0., 1., -1.],
        [0., f64::INFINITY, 0.],
    ] {
        assert!(matches!(
            s.solve(Inputs::new(&line(3, &payload), true)),
            Err(JerkError::InvalidInput(_))
        ));
    }
    let status = |p: &[f64]| s.solve(Inputs::new(p, true)).unwrap().result().status;
    for a in [1f64, 1e-180] {
        let b = f64::from_bits(a.to_bits() + 1);
        assert_eq!(status(&line(3, &[a, b, 0.])), Status::InsufficientAccuracy)
    }
    let mut p = line(3, &[0., 0.2, 1.]);
    p[1] = 0.1;
    assert_eq!(status(&p), Status::Infeasible);
    assert_eq!(status(&line(3, &[0., 1., 2.1])), Status::Infeasible);
    let z = s.solve(Inputs::new(&line(3, &[0., 1., 2.]), true)).unwrap();
    assert_eq!(z.result().status, Status::Unresolved);
    assert!(z.result().diagnostics.restoration_iterations > 0);
    for (v, expected) in [(2., Status::Unresolved), (2.1, Status::Infeasible)] {
        assert_eq!(status(&line(3, &[v, v, 0.])), expected)
    }
    for a in [1e-200, 1e200] {
        let mut p = line(3, &[0., 1., 0.]);
        p[0] = a;
        assert_eq!(status(&p), Status::InsufficientAccuracy);
    }
}
#[test]
fn stops_caps_and_missing_upper() {
    let grid = [0., 0.3, 1.];
    let s = spec(
        &grid,
        1,
        &[1],
        Model::A,
        [Free, Lower],
        VelocityLayout::Constant,
    );
    let mut p = line(3, &[0.3]);
    let z = solve(&s, &p);
    assert_eq!(z.result().output[6], 0.);
    products(&s, &p, &z, &direction(p.len(), 0.8), &direction(8, 0.9));
    assert!(s.solve_auto(Inputs::new(&p, true)).unwrap().converged());
    p[4] = 0.;
    p[5] = 0.;
    let failed = s.solve_auto(Inputs::new(&p, true)).unwrap();
    assert_eq!(failed.status, Status::InsufficientAccuracy);
    assert!(!failed.converged());
    assert_eq!(failed.diagnostics[17], 0.);
    let pin = spec(
        &grid,
        1,
        &[1],
        Model::A,
        [Box, Free],
        VelocityLayout::Constant,
    );
    assert_eq!(
        pin.solve(Inputs::new(&line(3, &[0., 0.]), true))
            .unwrap()
            .result()
            .status,
        Status::Unresolved
    );
    let s = spec(
        &grid,
        1,
        &[],
        Model::A,
        [Free, Lower],
        VelocityLayout::Constant,
    );
    p[5] = 1.;
    assert!(s.solve_auto(Inputs::new(&p, true)).unwrap().converged());
    assert!(solve(&s, &p).has_sensitivities());
}
#[test]
fn winner_ties_and_constant_reduction() {
    for model in MODELS {
        let make = |vel| spec(&[0., 0.42, 1.], 2, &[], model, [Free, Box], vel);
        let s = make(VelocityLayout::Constant);
        let t = make(VelocityLayout::Node);
        let mut p = vec![2., 2., 3., 4., 20., 21., 0.2, 1.1, 1., 1., 1., 0.4, 1., 1.];
        p.extend([0.; 12]);
        let a = solve(&s, &p);
        assert!(a.has_sensitivities());
        let mut q = vec![2.; 4];
        q.extend(&p);
        let b = solve(&t, &q);
        assert_eq!(a.result().output, b.result().output);
        let w = direction(t.output_len(), 1.9);
        let mut g = vec![0.; p.len()];
        let mut h = vec![0.; q.len()];
        a.vjp(&w, &mut g).unwrap();
        b.vjp(&w, &mut h).unwrap();
        for j in 0..2 {
            assert!((g[j] - h[j] - h[j + 2] - h[j + 4]).abs() < 1e-12)
        }
        q[15] = 1.;
        assert_eq!(solve(&t, &q).has_sensitivities(), model != Model::A);
    }
}

#[test]
fn auto_keeps_last_conditioned_box() {
    let s = spec(
        &[0., 0.5, 1.],
        1,
        &[1],
        Model::A,
        [Box, Free],
        VelocityLayout::Constant,
    );
    let p = line(3, &[0., 1. / 64.]);
    let a = s.solve_auto(Inputs::new(&p, true)).unwrap();
    assert!(a.feasible() && !a.converged());
    assert_eq!(a.diagnostics[17..19], [2., 4.]);
    assert_eq!(a.diagnostics[23], 1.);
    assert_eq!(a.mu_final(), 2. / 7.);
    assert!(a.output[1] > 0. && a.output[1] < 1. / 4096.);
    assert_eq!(a.output[2], 0.);
    assert!(a.output[3] > 0. && a.output[3] < 3.);
    assert!((a.duration() - 1. / a.output[1].sqrt() - 1. / a.output[3].sqrt()).abs() < 1e-12);
}
