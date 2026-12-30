use super::{
    Face, Result,
    Status::{Infeasible, Unresolved},
    projection::{ALL, Stage, checked, eliminate, middle},
    value,
};

pub(super) fn witness(rows: &[Face], x: f64) -> Result<f64> {
    let r = checked(Stage::new(rows, false, 0.).slice(x, ALL)?)?;
    let u = middle(r);
    if !u.is_finite() {
        return Err(Unresolved);
    }
    for f in rows {
        if f.equality && f.t[1] != 0. && r.lo == r.hi {
            continue;
        }
        let (t, _, norm) = f.eval(x, u);
        if !t.is_finite() || !norm.is_finite() || t < norm {
            return Err(Unresolved);
        }
    }
    Ok(u)
}

pub(super) fn project(rows: &[Face], faces: &mut Vec<Face>) -> Result<bool> {
    if !rows.iter().any(|f| f.soc) {
        let (lo, hi): (Vec<_>, Vec<_>) = rows
            .iter()
            .filter(|r| r.t[1] != 0.)
            .partition(|r| r.t[1] > 0.);
        let pin = match (lo.as_slice(), hi.as_slice()) {
            ([a], [b]) if eliminate(a.t, b.t) == [0.; 3] => Some(a.t),
            _ => None,
        };
        let mut regular = true;
        for a in rows {
            if a.t[1] == 0. {
                let mut f = Face::plane([0., a.t[0], a.t[2]]);
                for &(slot, _, v) in &a.partials {
                    let mut partial = [0., v[0], v[2]];
                    if let Some([b, u, c]) = pin {
                        partial[1] -= v[1] * b / u;
                        partial[2] -= v[1] * c / u;
                    } else if !lo.is_empty() || !hi.is_empty() {
                        regular = false;
                    }
                    f.partials.push((slot, 0, partial))
                }
                faces.push(f)
            }
        }
        for a in lo {
            for &b in &hi {
                let [s, _, c] = eliminate(a.t, b.t);
                if s == 0. && c <= 0. {
                    if c < 0. {
                        return Err(Infeasible);
                    }
                    continue;
                }
                let scale = s.abs().max(c.abs());
                let mut f = Face::plane([0., s / scale, c / scale]);
                for (row, left) in [(a, true), (b, false)] {
                    for &(slot, _, v) in &row.partials {
                        let [ds, _, dc] = if left {
                            eliminate(v, b.t)
                        } else {
                            eliminate(a.t, v)
                        };
                        f.partials.push((slot, 0, [0., ds / scale, dc / scale]))
                    }
                }
                faces.push(f)
            }
        }
        return Ok(regular);
    }
    let stage = Stage::new(rows, false, 0.);
    let r = stage.project(ALL, ALL)?;
    let mut regular = true;
    for (x, sign) in [(r.lo, 1.), (r.hi, -1.)] {
        if !x.is_finite() {
            continue;
        }
        let mut f = Face::plane([0., sign, -sign * x]);
        let slice = match stage.extremal_slice(x) {
            Err(Infeasible) if r.lo < r.hi => {
                regular = false;
                faces.push(f);
                continue;
            }
            result => result?,
        };
        let mut result = Err(Unresolved);
        for u in [middle(slice), slice.lo, slice.hi] {
            if !u.is_finite() {
                continue;
            }
            match extremum(rows, x, u, sign, &mut f) {
                Ok(true) => {
                    result = Ok(true);
                    break;
                }
                Ok(false) => result = Ok(false),
                Err(e) if e != Unresolved => return Err(e),
                Err(_) => (),
            }
        }
        regular &= result?;
        faces.push(f);
    }
    Ok(regular)
}

fn extremum(rows: &[Face], x: f64, u: f64, sign: f64, out: &mut Face) -> Result<bool> {
    let mut active = vec![];
    for row in rows {
        let (t, z, norm) = row.eval(x, u);
        let scale = row.t[0].abs() * x.abs() + row.t[1].abs() * u.abs() + row.t[2].abs() + norm;
        let tol = 256. * f64::EPSILON * scale;
        if !scale.is_finite() || t - norm < -tol {
            return Err(Unresolved);
        }
        if t - norm > tol {
            continue;
        }
        if row.soc && !row.z.is_empty() && norm == 0. {
            return Ok(false);
        }
        let unit: Vec<_> = z.iter().map(|v| v / norm).collect();
        let grad =
            |i: usize| row.t[i] - row.z.iter().zip(&unit).map(|(v, w)| v[i] * w).sum::<f64>();
        active.push((row, grad(0), grad(1), unit))
    }
    let weights = match active.as_slice() {
        [(row, a, b, _)] if sign * a > 0. => {
            let scale_u = row.z.iter().fold(row.t[1].abs(), |n, v| n.hypot(v[1]));
            if b.abs() > 512. * f64::EPSILON * a.abs().max(scale_u) {
                return Ok(false);
            }
            if rows
                .iter()
                .any(|r| r.t[1] != 0. || r.z.iter().any(|v| v[1] != 0.))
            {
                let curvature =
                    row.z.iter().map(|v| v[1] * v[1]).sum::<f64>() - row.t[1] * row.t[1];
                if curvature <= 0. {
                    return Ok(false);
                }
            }
            vec![1. / a]
        }
        [(_, a, b, _), (_, c, d, _)] => {
            let det = a * d - b * c;
            if det.abs() <= 256. * f64::EPSILON * ((a * d).abs() + (b * c).abs())
                || sign * d / det <= 0.
                || -sign * b / det <= 0.
            {
                return Ok(false);
            }
            vec![d / det, -b / det]
        }
        _ => return Ok(false),
    };
    for ((f, _, _, unit), weight) in active.into_iter().zip(weights) {
        for &(slot, k, v) in &f.partials {
            let dq = value(v, x, u) * if k == 0 { 1. } else { -unit[k - 1] };
            out.partials.push((slot, 0, [0., 0., sign * weight * dq]))
        }
    }
    Ok(true)
}
