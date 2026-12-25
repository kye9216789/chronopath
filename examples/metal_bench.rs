#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("Metal unavailable on this target");
    std::process::exit(1)
}
#[cfg(target_os = "macos")]
fn main() {
    bench::run()
}

#[cfg(target_os = "macos")]
mod bench {
    use chronopath::{
        barrier::{
            Options,
            implicit::{Parameters, Profile},
        },
        grid::{Endpoint, Grid},
        metal::Metal,
        physical::{Bounds, Row},
    };
    use std::{hint::black_box, time::Instant};
    const WARM: usize = 3;
    const RUNS: usize = 11;
    const LABELS: [&str; 12] = [
        "cpu_setup",
        "cpu_jvp",
        "cpu_vjp",
        "cpu_total",
        "gpu_setup",
        "gpu_jvp",
        "gpu_vjp",
        "gpu_total",
        "device_forward",
        "device_jvp",
        "device_vjp",
        "cpu_forward_only",
    ];
    fn input(n: usize, lane: usize) -> Grid {
        let s: Vec<_> = (0..=n).map(|i| i as f64 / n as f64).collect();
        let mut fixed = vec![None; n + 1];
        fixed[0] = Some(0.);
        fixed[n] = Some(0.);
        let mut g = Grid::new(&s, &fixed).unwrap();
        for i in 0..n {
            let a = if i == 0 {
                1. + (lane % 4) as f64 / 16.
            } else {
                1.
            };
            g.add(
                i,
                Endpoint::Left,
                Row::new(1., 0., Bounds::new(-1., a).unwrap()).unwrap(),
            )
            .unwrap();
        }
        g
    }
    fn profile(y: &Profile) -> impl Iterator<Item = f64> + '_ {
        y.x.iter().chain(&y.u).copied().chain([y.seconds])
    }
    fn params(p: &Parameters) -> impl Iterator<Item = f64> + '_ {
        p.fixed.iter().chain(p.rows.iter().flatten()).copied()
    }
    fn case(gpu: &Metal, n: usize, b: usize, mu: f64) {
        let g: Vec<_> = (0..b).map(|i| input(n, i)).collect();
        let mus = vec![mu; b];
        let d = vec![
            Parameters {
                fixed: vec![0.; n + 1],
                rows: vec![[0.1, 0.2, -0.3, 0.4]; n]
            };
            b
        ];
        let w = vec![
            Profile {
                x: vec![0.; n + 1],
                u: vec![0.; n],
                seconds: 1.
            };
            b
        ];
        let mut samples = Vec::new();
        let mut maxima = [f64::NAN; 5];
        let mut causes = std::collections::BTreeMap::new();
        let mut failed = [0usize; 4];
        let mut bytes = [0; 5];
        for rep in 0..WARM + RUNS {
            let a = Instant::now();
            let reference: Vec<_> = g
                .iter()
                .map(|r| {
                    r.barrier(Options {
                        mu,
                        ..Options::default()
                    })
                    .unwrap()
                })
                .collect();
            let forward = a.elapsed().as_secs_f64();
            assert!(
                reference
                    .iter()
                    .all(|p| p.status == chronopath::barrier::Status::Converged)
            );
            black_box(&reference);
            let a = Instant::now();
            let cpu: Vec<_> = g
                .iter()
                .map(|r| {
                    r.linearize(Options {
                        mu,
                        ..Options::default()
                    })
                })
                .collect();
            let t1 = a.elapsed().as_secs_f64();
            let j: Vec<_> = cpu
                .iter()
                .zip(&d)
                .map(|(l, v)| l.as_ref().ok()?.jvp(v).ok())
                .collect();
            let t2 = a.elapsed().as_secs_f64();
            let v: Vec<_> = cpu
                .iter()
                .zip(&w)
                .map(|(l, v)| l.as_ref().ok()?.vjp(v).ok())
                .collect();
            let t3 = a.elapsed().as_secs_f64();
            let a = Instant::now();
            let batch = gpu.solve(&g, &mus).unwrap();
            let p1 = a.elapsed().as_secs_f64();
            let dj = batch.jvp(&d).unwrap();
            let p2 = a.elapsed().as_secs_f64();
            let dv = batch.vjp(&w).unwrap();
            let p3 = a.elapsed().as_secs_f64();
            black_box((&j, &v, &dj, &dv));
            if rep < WARM {
                continue;
            }
            samples.push([
                t1,
                t2 - t1,
                t3 - t2,
                t3,
                p1,
                p2 - p1,
                p3 - p2,
                p3,
                batch.timing.device_seconds,
                dj.timing.device_seconds,
                dv.timing.device_seconds,
                forward,
            ]);
            bytes = [
                batch.timing.upload,
                batch.timing.readback,
                dj.timing.upload,
                dj.timing.readback,
                dj.timing.buffer_bytes.max(batch.timing.buffer_bytes),
            ];
            for i in 0..b {
                if let Err(e) = &batch.results()[i] {
                    *causes.entry(format!("{e:?}")).or_insert(0usize) += 1;
                }
                let ok = cpu[i].is_ok() && j[i].is_some() && v[i].is_some();
                failed[0] += usize::from(!ok);
                failed[1] += usize::from(batch.results()[i].is_err());
                failed[2] += usize::from(dj.results[i].is_err());
                failed[3] += usize::from(dv.results[i].is_err());
                if let (Ok(l), Ok(p)) = (&cpu[i], &batch.results()[i]) {
                    let r = l.solution();
                    for (x, y) in r.x.iter().zip(&p.x) {
                        maxima[0] = maxima[0].max((x - y).abs());
                    }
                    maxima[1] = maxima[1].max((r.seconds - p.seconds).abs());
                    maxima[4] = maxima[4].max(p.residual);
                }
                if let (Some(x), Ok(y)) = (&j[i], &dj.results[i]) {
                    for (a, b) in profile(x).zip(profile(y)) {
                        maxima[2] = maxima[2].max((a - b).abs());
                    }
                }
                if let (Some(x), Ok(y)) = (&v[i], &dv.results[i]) {
                    for (a, b) in params(x).zip(params(y)) {
                        maxima[3] = maxima[3].max((a - b).abs());
                    }
                }
            }
        }
        println!(
            "stages={n} batch={b} mu={mu} lane_runs={} failures={failed:?} bytes={bytes:?} maxima={maxima:?} forward_errors={causes:?}",
            b * RUNS
        );
        for (i, label) in LABELS.iter().enumerate() {
            let mut t: Vec<_> = samples.iter().map(|s| s[i] * 1e6).collect();
            t.sort_by(f64::total_cmp);
            println!("{label} {:.3} {:.3} {:.3}", t[1], t[5], t[9]);
        }
    }
    pub fn run() {
        let gpu = Metal::new().unwrap();
        println!(
            "{} recommended={} warm={WARM} runs={RUNS} p10/p50/p90 us",
            gpu.name, gpu.recommended_bytes
        );
        for (n, b) in [(2, 1), (8, 1), (8, 32), (16, 32), (32, 8)] {
            case(&gpu, n, b, 0.02);
        }
        case(&gpu, 16, 4, 1e-6);
    }
}
