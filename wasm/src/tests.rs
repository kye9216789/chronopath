use super::{cubic::Cubic, showcase::*, *};
use chronopath::grid::ReachGrid;
use serde_json::{Value, json};
use std::time::Instant;

#[test]
fn packed_batch_matches_core() {
    let nodes: Vec<_> = (0..=64).map(|i| i as f64 / 64.).collect();
    let n = nodes.len();
    let mut rows = vec![];
    for i in 0..256 {
        let a = 1. + i as f64 / 128.;
        rows.extend([1., 0., -a, a, 0., 1., 0., 1.].repeat(n));
    }
    let now = Instant::now();
    let result = solve_reachability_batch(&nodes, &rows, 256, 2, 0., 0.).unwrap();
    println!("256 lanes x 65 nodes x 2 rows: {:?}", now.elapsed());
    let stop = Interval::new(0., 0.).unwrap();
    assert_eq!(result.len(), 256 * (6 * n + 1));
    for (lane, record) in rows.chunks_exact(n * 8).zip(result.chunks_exact(6 * n + 1)) {
        let reference = ReachGrid::from_packed(&nodes, lane, 2)
            .unwrap()
            .reachability(stop, stop)
            .unwrap();
        assert_eq!(record[0], 0.);
        assert_eq!(record[1], reference.seconds.unwrap());
        assert_eq!(&record[2..2 + n], reference.x);
        assert_eq!(&record[2 + n..2 * n + 1], reference.u);
        for (pair, b) in record[2 * n + 1..]
            .chunks_exact(2)
            .zip(reference.controllable.iter().chain(&reference.reachable))
        {
            let b = b.unwrap();
            assert_eq!(pair, [b.lo, b.hi]);
        }
    }
}

#[test]
fn barrier_matches_grid() {
    let s = [0., 0.5, 1.];
    let rows = [1., 0., -2., 2.].repeat(3);
    let result = solve_barrier_single(&s, &rows, 1, 0., 0., 0.01).unwrap();
    let mut grid = Grid::new(&s, &[Some(0.), None, Some(0.)]).unwrap();
    for i in 0..2 {
        for side in [Endpoint::Left, Endpoint::Right] {
            grid.add(
                i,
                side,
                Row::new(1., 0., Bounds::new(-2., 2.).unwrap()).unwrap(),
            )
            .unwrap();
        }
    }
    let r = grid
        .barrier(Options {
            mu: 0.01,
            ..Options::default()
        })
        .unwrap();
    assert_eq!(&result[..3], r.x);
    assert_eq!(&result[3..5], [r.x[1], -r.x[1]]);
    assert_eq!(result[5], r.seconds);
    assert!(solve_barrier_single(&s, &rows, 1, 0., 0., 0.).is_err());
}

#[test]
fn malformed_and_failed_lanes() {
    assert!(solve_reachability_batch(&[], &[], 1, 1, 0., 0.).is_err());
    assert!(solve_reachability_batch(&[0., 1.], &[], usize::MAX, usize::MAX, 0., 0.).is_err());
    let mut rows = [1., 0., -2., 2.].repeat(9);
    rows[0] = f64::NAN;
    rows[12..16].copy_from_slice(&[0., 1., 1., 2.]);
    let result = solve_reachability_batch(&[0., 0.5, 1.], &rows, 3, 1, 0., 0.).unwrap();
    assert_eq!([result[0], result[19], result[38]], [5., 1., 0.]);
    assert!(result[1].is_nan() && result[20].is_nan() && result[39].is_finite());
}

#[test]
fn natural_spline_has_continuous_jets() {
    let limits = [3., 3.];
    let path = Cubic::natural(&[0., 1., 1., 0., 0., -1.], &limits, &limits).unwrap();
    assert_eq!(path.jets(0, 0, 0.), [0., 3., 0.]);
    assert_eq!(path.jets(0, 0, 0.5), [1., 0., -12.]);
    assert_eq!(path.jets(1, 0, 1.), [0., -3., 0.]);
    for j in 0..2 {
        assert_eq!(path.jets(0, j, 0.5), path.jets(1, j, 0.5));
    }
    assert_eq!(path.jets(1, 1, 0.75), [-0.5, -2., 0.]);
    assert!(Cubic::natural(&[0., 1.], &limits, &limits).is_err());
}

#[test]
fn exact_speed_witness_and_proof() {
    let run = |rounds| {
        serde_json::from_str::<Value>(
            &verify_and_refine_cubic(
                &[0., 1.],
                &[0., 1., 2., -4. / 3.],
                1,
                &[0., 1.],
                &[1.9],
                &[30.],
                1.,
                1.,
                rounds,
            )
            .unwrap(),
        )
        .unwrap()
    };
    let result = run(8);
    assert_eq!(result["initial"], "Violated");
    assert_eq!(result["witness"]["exactWitness"], "1/2");
    assert_eq!(result["witness"]["excess"], 2. - 1.9);
    assert_eq!(result["refinedGrid"], json!([0., 0.5, 1.]));
    assert_eq!(result["final"], "Proven");
    assert_eq!(run(0)["final"], "Violated");
}

#[test]
fn hidden_acceleration_and_adaptive_mesh() {
    let run = |rounds| {
        serde_json::from_str::<Value>(
            &waypoint_certificate(&[0., 1., 0.], 4, &[3.], &[3.], 0.005, rounds).unwrap(),
        )
        .unwrap()
    };
    let before = run(0);
    assert_eq!(before["gridSafe"], true);
    assert_eq!(before["encloseCertified"], false);
    assert_eq!(before["violations"][0]["sPeak"], 0.5);
    assert!(before["violations"][0]["peakRatio"].as_f64().unwrap() > 1.4);
    let after = run(8);
    assert_eq!(after["encloseCertified"], true);
    assert_eq!(after["violations"], json!([]));
    assert_eq!(after["addedGridPoints"], 3);
}
