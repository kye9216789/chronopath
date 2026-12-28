use chronopath::{barrier::*, physical::Bounds, refine::*, validation::*};
fn b(m: f64) -> Bounds {
    Bounds::new(-m, m).unwrap()
}
fn model() -> Path {
    Path {
        axes: vec![Axis {
            tangent: [1., 0., 0., 0.],
            velocity: b(2.),
            acceleration: b(3.),
        }],
        efforts: vec![Effort {
            inertia: [0.; 3],
            quadratic: [0., 4., -4.],
            bias: [0.; 3],
            limits: b(0.8),
        }],
    }
}
const LIMITS: Limits = Limits {
    max_nodes: 100,
    max_refinements: 8,
    depth: 4,
};
fn op() -> Options {
    Options {
        mu: 0.03,
        ..Options::default()
    }
}
fn peak(p: &Snapshot) -> f64 {
    p.nodes
        .windows(2)
        .zip(p.solution.x.windows(2))
        .flat_map(|(s, x)| {
            (0..=1024).map(move |i| {
                let t = i as f64 / 1024.;
                let z = s[0] + t * (s[1] - s[0]);
                4. * z * (1. - z) * (x[0] + t * (x[1] - x[0]))
            })
        })
        .fold(0., f64::max)
}
#[test]
fn resolve() {
    let path = model();
    let run = |limits| {
        path.refine(&[0., 1.], &[Some(1.); 2], op(), limits)
            .unwrap()
    };
    let initial = run(Limits {
        max_refinements: 0,
        ..LIMITS
    });
    assert_eq!(initial.termination, Termination::RoundLimit);
    assert_eq!(peak(initial.last.as_ref().unwrap()), 1.);
    assert_eq!(
        run(Limits {
            max_nodes: 2,
            ..LIMITS
        })
        .termination,
        Termination::NodeLimit
    );
    let r = run(LIMITS);
    println!("{:?} {:?}", r.termination, r.history);
    assert_eq!(r.termination, Termination::Proven);
    let p = r.last.unwrap();
    println!("peak {}", peak(&p));
    assert!(peak(&p) <= 0.8);
    assert_eq!(p.solution.x[0], 1.);
    assert_eq!(*p.solution.x.last().unwrap(), 1.);
    let l = p.grid.linearize(op()).unwrap();
    assert_eq!(l.solution().x, p.solution.x);
}
#[test]
fn budgets() {
    let mut path = model();
    path.efforts[0].limits = b(1.01);
    let r = path
        .refine(
            &[0., 1.],
            &[Some(1.); 2],
            op(),
            Limits { depth: 0, ..LIMITS },
        )
        .unwrap();
    println!("{:?} {:?}", r.termination, r.history);
    assert_eq!(r.history[0].unresolved, 1);
    assert!(r.history.len() > 1);
    let r = path
        .refine(
            &[0., 0.5, 1.],
            &[Some(0.), None, Some(0.)],
            Options {
                max_iterations: 0,
                ..op()
            },
            LIMITS,
        )
        .unwrap();
    assert_eq!(
        r.termination,
        Termination::Nonconverged(Status::IterationLimit)
    );
    assert!(r.last.is_none());
    let r = path
        .refine(
            &[0., 0.25, 0.5, 0.75, 1.],
            &[Some(1.), None, Some(0.), None, Some(1.)],
            op(),
            LIMITS,
        )
        .unwrap();
    let p = r.last.unwrap();
    let i = p.nodes.iter().position(|&s| s == 0.5).unwrap();
    assert_eq!(p.fixed[i], Some(0.));
    assert_eq!(p.solution.x[i], 0.);
}

#[test]
fn no_float_midpoint() {
    let mut p = model();
    p.efforts.clear();
    p.axes[0].velocity = b(1.);
    p.axes[0].tangent = [1., 2f64.powi(-55), 0., 0.];
    // Rounded tangent at each node equals 1. Exact replay detects excess.
    let r = p
        .refine(&[1., 1f64.next_up()], &[Some(1.); 2], op(), LIMITS)
        .unwrap();
    assert_eq!(r.termination, Termination::Precision);
    assert_eq!(r.history[0].violations, 1);
}
#[test]
fn failed_next_solve_keeps_snapshot() {
    let mut p = model();
    p.efforts[0].bias = [0., 4., -4.];
    let r = p.refine(&[0., 1.], &[Some(1.); 2], op(), LIMITS).unwrap();
    assert!(matches!(
        r.termination,
        Termination::Solver(Failure::Phase(_))
    ));
    assert_eq!(r.last.unwrap().nodes, [0., 1.]);
}

#[test]
fn dedup_schemes_and_stalled_budget() {
    let mut path = model();
    path.efforts.clear();
    let nodes = [0., 0.25, 0.5, 0.75, 1.];
    let fixed = [Some(0.), None, None, None, Some(0.)];
    for (scheme, m) in [(Scheme::Collocation, 17), (Scheme::Interpolation, 25)] {
        let r = path
            .refine_with(
                &nodes,
                &fixed,
                Options {
                    tolerance: 1e-25,
                    ..op()
                },
                LIMITS,
                Settings {
                    scheme,
                    budget: Some(1e-6),
                    warm: true,
                },
            )
            .unwrap();
        let h = &r.history[0];
        assert_eq!(h.inequalities, m);
        assert_eq!(h.status, Status::Stalled);
        assert!(matches!(h.budget, Some(chronopath::budget::Budget::Met(_))));
        assert_eq!(r.termination, Termination::Proven);
    }
}

#[test]
fn warm_parity_and_precision_stop() {
    let mut p = model();
    p.efforts[0].limits = b(1.01);
    let run = |warm| {
        p.refine_with(
            &[0., 1.],
            &[Some(1.); 2],
            op(),
            Limits { depth: 0, ..LIMITS },
            Settings {
                warm,
                ..Settings::default()
            },
        )
        .unwrap()
    };
    let a = run(true);
    let b = run(false);
    assert!(a.history[1].warm);
    assert!(!b.history[1].warm);
    assert!((a.last.unwrap().solution.seconds - b.last.unwrap().solution.seconds).abs() < 1e-8);
    p.efforts.clear();
    p.axes[0].velocity = Bounds::new(-1., 1.).unwrap();
    p.axes[0].tangent = [1., 2f64.powi(-55), 0., 0.];
    let r = p.refine(&[0., 1.], &[Some(1.); 2], op(), LIMITS).unwrap();
    assert_eq!(r.termination, Termination::Precision);
    assert_eq!(r.history.len(), 1);
}

#[test]
fn partial_iterations_are_not_certified() {
    let mut p = model();
    p.efforts.clear();
    let nodes: Vec<_> = (0..=8).map(|i| i as f64 / 8.).collect();
    let mut fixed = [None; 9];
    fixed[0] = Some(0.);
    fixed[8] = Some(0.);
    for max_iterations in [1, 2] {
        let r = p
            .refine(
                &nodes,
                &fixed,
                Options {
                    max_iterations,
                    ..op()
                },
                LIMITS,
            )
            .unwrap();
        assert_eq!(
            r.termination,
            Termination::Nonconverged(Status::IterationLimit)
        );
        assert!(r.last.is_none());
    }
}
