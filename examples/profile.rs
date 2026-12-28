use chronopath::{
    Error,
    grid::ReachGrid,
    physical::{Bounds, Joint, rows},
    reachability::{Interval, Status},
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
    let mut grid = ReachGrid::new(nodes)?;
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
                grid.add(i, row.a, row.b, row.bounds.lower, row.bounds.upper)?;
            }
        }
        for row in rows(&[joint], &[])? {
            grid.add(i, row.a, row.b, row.bounds.lower, row.bounds.upper)?;
        }
    }
    let point = |x: f64| Interval::new(x * x, x * x);
    let p = grid.reachability(point(start)?, point(end)?)?;
    match p.status {
        Status::Ok => {}
        Status::Infeasible => return Err(Error::Infeasible),
        Status::GreedyStop => return Err(Error::GreedyStop),
        _ => return Err(Error::Numerical),
    }
    for (k, x) in p.controllable.iter().zip(p.x) {
        let k = k.ok_or(Error::Numerical)?;
        println!("{} {} {}", k.lo, k.hi, x);
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        println!("{e:?}");
    }
}
