use chronopath::{
    grid::{Endpoint, Grid, ReachGrid},
    physical::{Bounds, Row},
    reachability::Interval,
};
use std::io::{self, Read};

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
    let mut reach = ReachGrid::new(&nodes).unwrap();
    for (i, x) in fixed.iter().enumerate() {
        if let Some(x) = x {
            reach.add(i, 0., 1., *x, *x).unwrap();
        }
    }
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
        let span = 2. * (nodes[i + 1] - nodes[i]);
        let (a, b, lo, hi) = match side {
            Endpoint::Left => (a, b, lo, hi),
            Endpoint::Right if a == 0. && b != 0. => {
                let (l, h) = if b > 0. { (lo, hi) } else { (hi, lo) };
                (span, 1., l / b, h / b)
            }
            Endpoint::Right => (b.mul_add(span, a), b, lo, hi),
        };
        if let Err(e) = reach.add(i, a, b, lo, hi) {
            println!("ADD_ERR {e:?}");
            return;
        }
    }
    if std::env::args().nth(1).as_deref() == Some("--phase-one") {
        match g.phase_one() {
            Ok(p) => println!("Strict {:?}", p.x),
            Err(e) => println!("{e:?}"),
        }
        return;
    }
    let p = reach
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
