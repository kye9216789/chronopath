use chronopath::{
    grid::{Endpoint, Grid},
    physical::{Bounds, Row},
};
use std::io::{self, Read};

// Input format:
// Line 1: nodes (space-separated f64)
// Line 2: fixed (space-separated: "None" or f64)
// Line 3: start (f64)
// Remaining lines: stage_idx side(L|R) a b lower upper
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
    }
    if std::env::args().nth(1).as_deref() == Some("--phase-one") {
        match g.phase_one() {
            Ok(p) => println!("Strict {:?}", p.x),
            Err(e) => println!("{e:?}"),
        }
        return;
    }
    match g.controllable() {
        Ok(k) => {
            println!("K_OK");
            for iv in &k {
                println!("{:.17e} {:.17e}", iv.lo, iv.hi);
            }
        }
        Err(e) => println!("K_ERR {e:?}"),
    }
    match g.solve(start) {
        Ok(p) => {
            println!("SOLVE_OK {:.17e}", p.seconds);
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
        }
        Err(e) => println!("SOLVE_ERR {e:?}"),
    }
}
