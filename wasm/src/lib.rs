mod cubic;
mod showcase;

use chronopath::{
    barrier::{Options, Status as BarrierStatus},
    grid::{Endpoint, Grid},
    physical::{Bounds, Row},
    reachability::{Chain, Interval, Status},
};
use wasm_bindgen::prelude::*;

fn error(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

fn shape(nodes: &[f64], rows: &[f64], batch: usize, width: usize) -> Result<usize, String> {
    let stride = nodes
        .len()
        .checked_mul(width)
        .and_then(|n| n.checked_mul(4));
    if batch == 0
        || width == 0
        || nodes.len() < 2
        || stride.and_then(|n| n.checked_mul(batch)) != Some(rows.len())
    {
        return Err("expected rows[batch,node,row,4]".into());
    }
    Ok(rows.len() / batch)
}

#[wasm_bindgen]
pub fn solve_reachability_batch(
    nodes: &[f64],
    rows: &[f64],
    batch: usize,
    rows_per_stage: usize,
    x_start: f64,
    x_end: f64,
) -> Result<Vec<f64>, String> {
    let stride = shape(nodes, rows, batch, rows_per_stage)?;
    let start = Interval::new(x_start, x_start).map_err(error)?;
    let end = Interval::new(x_end, x_end).map_err(error)?;
    let spans: Vec<_> = nodes.windows(2).map(|w| 2. * (w[1] - w[0])).collect();
    if spans.iter().any(|h| !h.is_finite() || *h <= 0.) {
        return Err("expected finite increasing nodes".into());
    }
    let mut chain = Chain::default();
    let n = nodes.len();
    let mut output = Vec::new();
    for lane in rows.chunks_exact(stride) {
        let base = output.len();
        output.resize(base + 6 * n + 1, f64::NAN);
        let record = &mut output[base..];
        let r = match chain.packed(&spans, lane, rows_per_stage, start, end) {
            Ok(r) => r,
            Err(_) => {
                record[0] = 5.;
                continue;
            }
        };
        record[0] = match r.status {
            Status::Ok => 0.,
            Status::Infeasible => 1.,
            Status::GreedyStop => 2.,
            Status::Unbounded => 3.,
            Status::UnresolvedPredicate => 4.,
        };
        if let Some(t) = r.seconds {
            record[1] = t;
            record[2..2 + n].copy_from_slice(&r.x);
            record[2 + n..2 * n + 1].copy_from_slice(&r.u);
        }
        for (slot, bounds) in record[2 * n + 1..]
            .chunks_exact_mut(2)
            .zip(r.controllable.iter().chain(&r.reachable))
        {
            if let Some(b) = bounds {
                slot.copy_from_slice(&[b.lo, b.hi]);
            }
        }
    }
    Ok(output)
}

fn endpoints(n: usize, left: f64, right: f64) -> Vec<Option<f64>> {
    let mut fixed = vec![None; n];
    fixed[0] = Some(left);
    fixed[n - 1] = Some(right);
    fixed
}

fn barrier(grid: &Grid, mu: f64) -> Result<(Vec<f64>, f64), String> {
    let sol = grid
        .barrier(Options {
            mu,
            ..Options::default()
        })
        .map_err(error)?;
    if sol.status != BarrierStatus::Converged {
        return Err(error(sol.status));
    }
    Ok((sol.x, sol.seconds))
}

fn accelerations(nodes: &[f64], x: &[f64]) -> Vec<f64> {
    nodes
        .windows(2)
        .zip(x.windows(2))
        .map(|(s, z)| (z[1] - z[0]) / (2. * (s[1] - s[0])))
        .collect()
}

#[wasm_bindgen]
pub fn solve_barrier_single(
    nodes: &[f64],
    rows: &[f64],
    rows_per_stage: usize,
    x_start: f64,
    x_end: f64,
    mu: f64,
) -> Result<Vec<f64>, String> {
    shape(nodes, rows, 1, rows_per_stage)?;
    let mut grid = Grid::new(nodes, &endpoints(nodes.len(), x_start, x_end)).map_err(error)?;
    for (i, stage) in rows.chunks_exact(4 * rows_per_stage).enumerate() {
        for r in stage.chunks_exact(4) {
            let row =
                Row::new(r[0], r[1], Bounds::new(r[2], r[3]).map_err(error)?).map_err(error)?;
            if i > 0 {
                grid.add(i - 1, Endpoint::Right, row).map_err(error)?;
            }
            if i + 1 < nodes.len() {
                grid.add(i, Endpoint::Left, row).map_err(error)?;
            }
        }
    }
    let (mut x, t) = barrier(&grid, mu)?;
    x.extend(accelerations(nodes, &x));
    x.push(t);
    Ok(x)
}

#[cfg(test)]
mod tests;
