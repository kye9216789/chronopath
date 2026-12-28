use chronopath::{
    grid::{Endpoint, Grid},
    physical::{Bounds, Row},
    reachability::Interval,
};
use std::io::{self, Read};

fn replay(row: Row, side: Endpoint, span: f64, x: f64, y: f64, u: f64) -> bool {
    let q = |v| num_rational::BigRational::from_float(v).unwrap();
    let state = match side {
        Endpoint::Left => x,
        Endpoint::Right => y,
    };
    [(q(y) - q(x)) / q(span), q(u)].into_iter().all(|control| {
        let value = q(row.a) * control + q(row.b) * q(state);
        q(row.bounds.lower) <= value && value <= q(row.bounds.upper)
    })
}

fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let nodes: Vec<f64> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let fixed: Vec<Option<f64>> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|s| {
            if s == "None" {
                None
            } else {
                Some(s.parse().unwrap())
            }
        })
        .collect();
    let start: f64 = lines.next().unwrap().trim().parse().unwrap();
    let mut g = match Grid::new(&nodes, &fixed) {
        Ok(g) => g,
        Err(e) => {
            println!("GRID_ERR {e:?}");
            return;
        }
    };
    let mut originals = Vec::new();
    for line in lines {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let i: usize = parts[0].parse().unwrap();
        let side = if parts[1] == "L" {
            Endpoint::Left
        } else {
            Endpoint::Right
        };
        let a: f64 = parts[2].parse().unwrap();
        let b: f64 = parts[3].parse().unwrap();
        let lo: f64 = parts[4].parse().unwrap();
        let hi: f64 = parts[5].parse().unwrap();
        let row = match Bounds::new(lo, hi).and_then(|bnd| Row::new(a, b, bnd)) {
            Ok(r) => r,
            Err(e) => {
                println!("ROW_ERR {e:?}");
                return;
            }
        };
        if let Err(e) = g.add(i, side, row) {
            println!("ADD_ERR {e:?}");
            return;
        }
        originals.push((i, side, row));
    }
    if std::env::args().nth(1).as_deref() == Some("--phase-one") {
        match g.phase_one() {
            Ok(p) => println!("Strict {:?}", p.x),
            Err(e) => println!("{e:?}"),
        }
        return;
    }
    let p = g
        .reachability(
            Interval::new(start, start).unwrap(),
            Interval::new(0., f64::INFINITY).unwrap(),
        )
        .unwrap();
    if p.controllable.iter().all(Option::is_some) {
        println!("K_OK");
        for iv in p.controllable.iter().flatten() {
            println!("{:.17e} {:.17e}", iv.lo, iv.hi);
        }
    } else {
        println!("K_ERR Infeasible");
    }
    if let Some(seconds) = p.seconds {
        if !originals.iter().all(|&(i, side, row)| {
            let span = 2. * (nodes[i + 1] - nodes[i]);
            replay(row, side, span, p.x[i], p.x[i + 1], p.u[i])
        }) {
            println!("SOLVE_ERR UnresolvedPredicate");
            return;
        }
        println!("SOLVE_OK {:.17e}", seconds);
        println!(
            "{}",
            p.x.iter()
                .map(|v| format!("{v:.17e}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        println!(
            "{}",
            p.u.iter()
                .map(|v| format!("{v:.17e}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    } else {
        println!("SOLVE_ERR {:?}", p.status);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_checks_both_controls_at_original_endpoint() {
        for (side, bound) in [(Endpoint::Left, 2.), (Endpoint::Right, 3.)] {
            let row = Row::new(1., 1., Bounds::new(bound, bound).unwrap()).unwrap();
            assert!(replay(row, side, 1., 1., 2., 1.));
            assert!(!replay(row, side, 1., 1., 2., 1f64.next_up()));
            assert!(!replay(row, side, 1f64.next_up(), 1., 2., 1.));
        }
    }
}
