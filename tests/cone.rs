use chronopath::{
    barrier::Options,
    cone::*,
    grid::Endpoint::*,
    interior::PhaseFailure,
    physical::{Bounds, Row},
};
fn fixture() -> ConeGrid {
    let mut g = ConeGrid::new(&[0., 0.5, 1., 1.5]).unwrap();
    for i in 0..3 {
        g.add_linear(
            i,
            Right,
            Row::new(1., 0.1, Bounds::new(-2., 2.).unwrap()).unwrap(),
        )
        .unwrap();
        g.add(
            i,
            Left,
            ConeRow {
                a: 0.05,
                b: 0.15,
                rhs: 1.3,
                p: vec![[1., 0.1, 0.], [0., 0.4, 0.2], [0., 0., 0.1], [0.1, 0., 0.]],
            },
        )
        .unwrap();
    }
    g
}
#[test]
fn curved() {
    let g = fixture();
    let r = g
        .reachability(
            Interval::new(0.3, 0.3).unwrap(),
            Interval::new(0.4, 0.4).unwrap(),
        )
        .unwrap();
    assert_eq!(r.status, ConeStatus::Ok, "{r:?}");
    let p = g.prepare(0.3, 0.4, Options::default()).unwrap();
    assert!(p.min_cone_margin > 0.);
    let d: Vec<_> = (0..p.parameters()).map(|j| (j as f64).cos()).collect();
    let w: Vec<_> = (0..8).map(|j| (j as f64).sin()).collect();
    let dot = |a: Vec<f64>, b: Vec<f64>| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    assert!((dot(p.jvp(&d).unwrap(), w.clone()) - dot(p.vjp(&w).unwrap(), d)).abs() < 1e-12)
}
#[test]
fn domain() {
    let mut g = ConeGrid::new(&[0., 0.5, 1.]).unwrap();
    let mut r = ConeRow {
        a: 0.,
        b: 0.,
        rhs: 0.,
        p: vec![[1., 0., 0.]],
    };
    assert!(g.add(2, Left, r.clone()).is_err());
    g.add(0, Left, r.clone()).unwrap();
    assert_eq!(g.phase_one(1., 1.), Err(PhaseFailure::BoundaryOnly));
    r.rhs = -1.;
    g.add(1, Right, r).unwrap();
    assert_eq!(g.phase_one(1., 1.), Err(PhaseFailure::Infeasible));
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
fn nonblocking_batch() {
    use chronopath::cuda::{ConeCuda, ReachPrecision};
    use std::ffi::{c_char, c_void};
    use std::ptr::null_mut;
    type Handle = *mut c_void;
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(name: *const c_char, flags: i32) -> Handle;
        fn dlsym(lib: Handle, name: *const c_char) -> Handle;
        fn dlclose(lib: Handle) -> i32;
    }
    let good = fixture();
    let mut bad = fixture();
    bad.add(
        1,
        Left,
        ConeRow {
            a: 0.,
            b: 0.,
            rhs: -1.,
            p: vec![[0.; 3]],
        },
    )
    .unwrap();
    let op = Options {
        mu: 0.01,
        tolerance: 0.0002,
        ..Options::default()
    };
    let jobs = [(&good, 0.5, 0.5), (&bad, 0.5, 0.5), (&good, 0.5, 0.5)];
    let fixed = Interval::new(0.5, 0.5).unwrap();
    let rows = jobs
        .iter()
        .map(|(g, _, _)| ((*g).clone(), fixed, fixed))
        .collect::<Vec<_>>();
    for precision in [ReachPrecision::F32, ReachPrecision::F64] {
        let gpu = ConeCuda::new(precision).unwrap();
        let batch = gpu.prepare_batch(&jobs, op).unwrap();
        assert!(batch[1].is_err());
        assert_eq!(batch[0].as_ref().unwrap().x, batch[2].as_ref().unwrap().x);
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
            call!(cuDevicePrimaryCtxRetain, (*mut Handle, i32), &mut ctx, 0);
            call!(cuCtxPushCurrent_v2, (Handle), ctx);
            call!(cuStreamCreate, (*mut Handle, u32), &mut stream, 1);
            let gpu = ConeCuda::for_stream(precision, stream, 0).unwrap();
            for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1., 1e30] {
                for (barrier, products) in [(true, false), (false, false), (false, true)] {
                    let (layout, mut data) = if barrier {
                        let (a, b, _) = ConeCuda::pack_barrier(&jobs, op).unwrap();
                        (a, b)
                    } else {
                        ConeCuda::pack_reachability(&rows).unwrap()
                    };
                    let [_, n, stride, width] = layout.dimensions();
                    let n = n as usize;
                    let width = if products { 3 * n } else { width as usize };
                    if products {
                        data = vec![0.; 6 * n];
                        for (i, lane) in data.chunks_exact_mut(2 * n).enumerate() {
                            lane[..n].fill(if i == 1 { f64::NAN } else { 2. });
                        }
                    } else {
                        data[stride as usize + 7] = f64::NAN;
                    }
                    let offset = data.len() * 8;
                    let mut output = vec![poison; 3 * width];
                    if products {
                        for lane in output.chunks_exact_mut(width) {
                            lane[..n].fill(4.);
                        }
                    }
                    match precision {
                        ReachPrecision::F64 => data.extend(output),
                        ReachPrecision::F32 => {
                            data.resize(data.len() + output.len().div_ceil(2), 0.);
                            for (i, value) in output.into_iter().enumerate() {
                                data.as_mut_ptr()
                                    .add(offset / 8)
                                    .cast::<f32>()
                                    .add(i)
                                    .write(value as f32);
                            }
                        }
                    }
                    let bytes = data.len() * 8;
                    let mut base = 0usize;
                    call!(cuMemAlloc_v2, (*mut usize, usize), &mut base, bytes);
                    call!(
                        cuMemcpyHtoD_v2,
                        (usize, *const c_void, usize),
                        base,
                        data.as_ptr().cast(),
                        bytes
                    );
                    call!(cuStreamSynchronize, (Handle), null_mut());
                    if products {
                        gpu.launch_products(stream, base, base + offset, layout)
                            .unwrap();
                    } else {
                        gpu.launch(stream, base, base + offset, layout, barrier)
                            .unwrap();
                    }
                    call!(cuStreamSynchronize, (Handle), stream);
                    call!(
                        cuMemcpyDtoH_v2,
                        (*mut c_void, usize, usize),
                        data.as_mut_ptr().cast(),
                        base,
                        bytes
                    );
                    call!(cuMemFree_v2, (usize), base);
                    let out = match precision {
                        ReachPrecision::F64 => data[offset / 8..].to_vec(),
                        ReachPrecision::F32 => std::slice::from_raw_parts(
                            data.as_ptr().add(offset / 8).cast::<f32>(),
                            3 * width,
                        )
                        .iter()
                        .map(|a| *a as f64)
                        .collect(),
                    };
                    if products {
                        assert_eq!(out[..n], vec![2.; n]);
                        assert_eq!(out[n..2 * n], vec![2.; n]);
                        assert_eq!(out[2 * n..width], vec![0.; n]);
                        assert!(out[width..width + n].iter().all(|x| x.is_nan()));
                        assert_eq!(out[..width], out[2 * width..]);
                        continue;
                    }
                    assert_eq!(out[0], 0., "barrier={barrier} {out:?}");
                    assert_eq!(out[width], 4.);
                    assert!(out[width + 1..2 * width].iter().all(|a| *a == 0.));
                    assert_eq!(out[..width], out[2 * width..]);
                    assert!(out.iter().all(|a| !a.is_nan()));
                }
            }
            call!(cuStreamDestroy_v2, (Handle), stream);
            call!(cuCtxPopCurrent_v2, (*mut Handle), &mut ctx);
            call!(cuDevicePrimaryCtxRelease_v2, (i32), 0);
            dlclose(lib);
        }
    }
}

#[test]
fn scaling_and_stops() {
    for e in [-700, 0, 700] {
        let m = 2f64.powi(e);
        let mut g = ConeGrid::new(&[0., 0.5, 1.]).unwrap();
        for i in 0..2 {
            g.add(
                i,
                Right,
                ConeRow {
                    a: 0.,
                    b: 0.,
                    rhs: m,
                    p: vec![[m, 0., 0.]],
                },
            )
            .unwrap();
        }
        let stop = Interval::new(0., 0.).unwrap();
        let r = g.reachability(stop, stop).unwrap();
        assert_eq!(r.status, ConeStatus::Ok);
        assert_eq!(r.x, [0., 1., 0.]);
        let p = g.prepare(0., 0., Options::default()).unwrap();
        assert!(p.x[1] > 0.99 && p.x[1] < 1.);
        let mut w = vec![0.; 6];
        w[5] = 1.;
        let v = p.vjp(&w).unwrap();
        assert_eq!(v[..2], [0., 0.]);
        assert!(v[4] * m < 0.);
    }
}

#[test]
fn affine_offset_and_terminal() {
    let mut g = ConeGrid::new(&[0., 0.5]).unwrap();
    g.add(
        0,
        Left,
        ConeRow {
            a: 1.,
            b: 0.,
            rhs: 2.,
            p: vec![[0., 0., 0.5]],
        },
    )
    .unwrap();
    g.add(
        1,
        Left,
        ConeRow {
            a: 0.,
            b: 0.,
            rhs: 3.,
            p: vec![[0., 1., 0.]],
        },
    )
    .unwrap();
    let r = g
        .reachability(
            Interval::new(0., 0.).unwrap(),
            Interval::new(0., 4.).unwrap(),
        )
        .unwrap();
    assert_eq!(r.status, ConeStatus::Ok);
    assert_eq!(r.x, [0., 1.5]);
    assert_eq!(r.reachable[1].unwrap().hi, 1.5);
}

#[test]
fn rank_one_phase() {
    for rhs in [0., 1e-16, 1.] {
        let mut grid = ConeGrid::new(&[0., 0.5, 1.]).unwrap();
        for i in 0..2 {
            grid.add(
                i,
                Left,
                ConeRow {
                    a: 0.,
                    b: 0.,
                    rhs,
                    p: vec![[1., 0., 0.]; 2],
                },
            )
            .unwrap();
        }
        let seed = grid.phase_one(0.5, 0.5);
        if rhs == 0. {
            assert_eq!(seed, Err(PhaseFailure::BoundaryOnly));
        } else {
            let x = seed.unwrap();
            assert!((x[1] - 0.5).abs() * 2f64.sqrt() < rhs);
        }
    }
}

#[test]
fn parallel_phase_at_fixed_neighbors() {
    for (a, direction, x) in [
        (0., vec![3., 4.], 0.7),
        (-0.5, vec![1., 1.], 1.),
        (0.5, vec![1., 1.], 0.5),
        (-0.5, vec![1., 2.], 0.5),
        (-0.5, vec![1., 2., 3.], 0.5),
    ] {
        for rhs in [0., 1e-16] {
            let mut grid = ConeGrid::new(&[0., 0.5, 1.]).unwrap();
            for i in 0..2 {
                grid.add(
                    i,
                    Left,
                    ConeRow {
                        a,
                        b: 0.,
                        rhs,
                        p: direction.iter().map(|&v| [v, 0., 0.]).collect(),
                    },
                )
                .unwrap();
            }
            let seed = grid.phase_one(x, x);
            if rhs == 0. {
                assert_eq!(seed, Err(PhaseFailure::BoundaryOnly));
            } else {
                assert_eq!(seed.unwrap(), [x; 3]);
            }
        }
    }
}

#[test]
fn shifted_parallel_phase() {
    let start = 1.5 + 2f64.powi(-51);
    for a in [0., -0.5] {
        for e in [0., 2f64.powi(-54)] {
            let mut grid = ConeGrid::new(&[0., 0.5, 1.]).unwrap();
            for i in 0..2 {
                grid.add(
                    i,
                    Left,
                    ConeRow {
                        a,
                        b: 0.,
                        rhs: a + e,
                        p: vec![[1., 0., -1.], [3., 0., -3.]],
                    },
                )
                .unwrap();
            }
            let seed = grid.phase_one(start, start + 2.);
            if e == 0. {
                assert_eq!(seed, Err(PhaseFailure::BoundaryOnly));
            } else {
                assert_eq!(seed.unwrap(), [start, start + 1., start + 2.]);
            }
        }
    }
}

#[test]
fn certified_deceleration_ramp() {
    let mut grid = ConeGrid::new(&[0., 0.5, 1., 1.5, 2., 2.5]).unwrap();
    for i in 0..5 {
        grid.add(
            i,
            Left,
            ConeRow {
                a: 0.,
                b: 0.,
                rhs: 1.,
                p: vec![[1., 0., 0.], [3., 0., 0.]],
            },
        )
        .unwrap();
    }
    let fixed = Interval::new(0.5, 0.5).unwrap();
    let r = grid.reachability(fixed, fixed).unwrap();
    assert_eq!(r.status, ConeStatus::Ok);
    for (i, &x) in r.x.iter().enumerate() {
        let expected = 0.5 + i.min(5 - i) as f64 / 10f64.sqrt();
        assert!((x - expected).abs() <= 4. * f64::EPSILON);
    }
    assert_eq!(r.x.len(), 6);
}

#[test]
fn multi_row_cancelling_affine_bound() {
    let p = [-1. + f64::EPSILON, 2., 1.];
    let fixed = Interval::new(0.5, 0.5).unwrap();
    let cases = [
        (1., vec![p.map(|x| x / 2.); 4]),
        (1., vec![p, [0., 1., -0.5]]),
        (
            5.,
            vec![
                [-3. + 2f64.powi(-50), 6., 3.],
                [-4. + 2f64.powi(-50), 8., 4.],
            ],
        ),
        (
            5.,
            vec![
                [-3. * (1. - 2f64.powi(-51)), 6., 3.],
                [-4. * (1. - 2f64.powi(-51)), 8., 4.],
            ],
        ),
    ];
    let mut jobs = Vec::new();
    for (a, p) in cases {
        let mut grid = ConeGrid::new(&[0., 0.5, 1.]).unwrap();
        grid.add_linear(
            1,
            Left,
            Row::new(1., 0., Bounds::new(-1., 0.25).unwrap()).unwrap(),
        )
        .unwrap();
        grid.add(
            0,
            Left,
            ConeRow {
                a,
                b: -2. * a,
                rhs: a,
                p,
            },
        )
        .unwrap();
        jobs.push((grid, fixed, fixed));
    }
    let check = |r: ConeReachability| {
        assert_eq!(r.status, ConeStatus::Ok);
        assert_eq!(r.x, [0.5; 3]);
        assert_eq!(r.u, [0.; 2]);
        assert!((r.seconds.unwrap() - 2f64.sqrt()).abs() <= f64::EPSILON);
    };
    for (grid, start, end) in &jobs {
        check(grid.reachability(*start, *end).unwrap());
    }
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        use chronopath::cuda::{ConeCuda, ReachPrecision};
        for precision in [ReachPrecision::F32, ReachPrecision::F64] {
            let gpu = ConeCuda::new(precision).unwrap();
            for r in gpu.solve_reachability(&jobs).unwrap() {
                check(r);
            }
        }
    }
}
