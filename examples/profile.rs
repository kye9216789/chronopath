//! Machine-readable scalar comparison driver: V, a, start, end, grid...
use chronopath::{
    Error,
    grid::{Endpoint::Left, Grid},
    physical::{Bounds, Joint, rows},
};
fn run() -> Result<(), Error> {
    let args = std::env::args()
        .skip(1)
        .map(|v| v.parse::<f64>().map_err(|_| Error::InvalidInput))
        .collect::<Result<Vec<_>, _>>()?;
    let &[v, a, start, end, ref nodes @ ..] = args.as_slice() else {
        return Err(Error::InvalidInput);
    };
    if nodes.len() < 2 || start < 0. || end < 0. || end > v {
        return Err(Error::InvalidInput);
    }
    let mut fixed = vec![None; nodes.len()];
    fixed[nodes.len() - 1] = Some(end * end);
    let mut grid = Grid::new(nodes, &fixed)?;
    let joint = Joint {
        tangent: 1.,
        curvature: 0.,
        velocity: Bounds::new(-v, v)?,
        acceleration: Bounds::new(-a, a)?,
    };
    for (i, &s) in nodes[..nodes.len() - 1].iter().enumerate() {
        if std::env::var_os("CP_QUADRATIC").is_some() {
            let second = Joint {
                tangent: 2. * s - 1.,
                curvature: 2.,
                ..joint
            };
            for row in rows(&[second], &[])? {
                grid.add(i, Left, row)?;
            }
        }
        for row in rows(&[joint], &[])? {
            grid.add(i, Left, row)?;
        }
    }
    let p = grid.solve(start * start)?;
    for (k, x) in p.controllable.iter().zip(p.x) {
        println!("{} {} {}", k.lo, k.hi, x);
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        println!("{e:?}");
    }
}
