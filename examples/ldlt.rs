//! Read one diagonal, one off-diagonal and one or more RHS lines.
use chronopath::ldlt::Ldlt;
use std::io::{self, Read};
fn main() -> Result<(), String> {
    let mut input = String::new();
    io::stdin()
        .read_to_string(&mut input)
        .map_err(|e| e.to_string())?;
    let mut rows = input.lines().map(|s| {
        s.split_whitespace()
            .map(|v| v.parse::<f64>().map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()
    });
    let d = rows.next().ok_or("missing diagonal")??;
    let e = rows.next().ok_or("missing off diagonal")??;
    let f = Ldlt::factor(&d, &e).map_err(|e| format!("{e:?}"))?;
    for row in rows {
        let x = f.solve(&row?).map_err(|e| format!("{e:?}"))?;
        println!(
            "{}",
            x.iter()
                .map(|v| format!("{v:e}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    Ok(())
}
