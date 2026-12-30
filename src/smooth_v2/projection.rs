use super::{
    Affine, Face, INF, Interval, Result,
    Status::{Infeasible, Unresolved},
};

pub(super) const ALL: Interval = Interval { lo: -INF, hi: INF };

pub(super) fn middle(r: Interval) -> f64 {
    match (r.lo.is_finite(), r.hi.is_finite()) {
        (true, true) => r.lo.midpoint(r.hi),
        (true, false) => r.lo + r.lo.abs().max(1.),
        (false, true) => r.hi - r.hi.abs().max(1.),
        _ => 0.,
    }
}
fn linear(r: &mut Interval, a: f64, b: f64) -> Result<()> {
    if !a.is_finite() || !b.is_finite() {
        return Err(Unresolved);
    }
    if a == 0. {
        if b < 0. {
            return Err(Infeasible);
        }
    } else {
        let x = -b / a;
        if !x.is_finite() || x == 0. && b != 0. {
            return Err(Unresolved);
        }
        if a > 0. {
            r.lo = r.lo.max(x)
        } else {
            r.hi = r.hi.min(x)
        }
    }
    Ok(())
}
fn quadratic(r: &mut Interval, [a, b, c]: Affine, h: f64, t: f64) -> Result<()> {
    linear(r, h, t)?;
    if a == 0. {
        return linear(r, 2. * b, c);
    }
    let d = (-a).mul_add(c, b * b) + b.mul_add(b, -(b * b));
    if !d.is_finite() {
        return Err(Unresolved);
    }
    if d < 0. {
        if a > 0. {
            return Ok(());
        }
        if d.abs() <= 32. * f64::EPSILON * (b * b).abs() {
            return Err(Unresolved);
        }
        return Err(Infeasible);
    }
    let q = -b - d.sqrt().copysign(b);
    let (p, s) = if d == 0. {
        (-b / a, -b / a)
    } else {
        (q / a, c / q)
    };
    if !p.is_finite() || !s.is_finite() {
        return Err(Unresolved);
    }
    let (lo, hi) = (p.min(s), p.max(s));
    if a < 0. {
        r.lo = r.lo.max(lo);
        r.hi = r.hi.min(hi)
    } else if h > 0. {
        r.lo = r.lo.max(hi)
    } else {
        r.hi = r.hi.min(lo)
    }
    Ok(())
}
#[derive(Clone)]
pub(super) struct Stage {
    planes: Vec<Affine>,
    cones: Vec<(Affine, [[f64; 3]; 3])>,
}

impl Stage {
    pub(super) fn new(faces: &[Face], rev: bool, margin: f64) -> Self {
        let mut stage = Self {
            planes: vec![],
            cones: vec![],
        };
        for f in faces {
            let map = |mut v: Affine| {
                if rev {
                    v.swap(0, 1)
                }
                v
            };
            let mut t = map(f.t);
            if margin > 0. {
                let peak =
                    f.t.iter()
                        .chain(f.z.iter().flatten())
                        .fold(0f64, |a, b| a.max(b.abs()));
                t[2] = (t[2] - margin * peak).next_down();
            }
            if f.z.iter().all(|v| v[0] == 0. && v[1] == 0.) {
                t[2] -= f.z.iter().fold(0f64, |n, v| n.hypot(v[2]));
                stage.planes.push(t);
                continue;
            }
            let g = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let mut sum = t[i] * t[j];
                    let mut error = t[i].mul_add(t[j], -sum);
                    for v in f.z.iter().copied().map(map) {
                        let product = v[i] * v[j];
                        let next = sum - product;
                        let diff = next - sum;
                        error +=
                            (sum - (next - diff)) - (product + diff) - v[i].mul_add(v[j], -product);
                        sum = next;
                    }
                    sum + error
                })
            });
            stage.cones.push((t, g))
        }
        stage
    }
    pub(super) fn forces_boundary(&self) -> bool {
        self.planes.iter().enumerate().any(|(i, a)| {
            self.planes[..i]
                .iter()
                .any(|b| a[1] * b[1] < 0. && eliminate(*a, *b) == [0.; 3])
        }) || self
            .cones
            .iter()
            .any(|(t, g)| *t == [0.; 3] || *g == [[0.; 3]; 3])
    }
    pub(super) fn extremal_slice(&self, x: f64) -> Result<Interval> {
        self.slice_at(x, ALL, true)
    }
    pub(super) fn slice(&self, x: f64, r: Interval) -> Result<Interval> {
        self.slice_at(x, r, false)
    }
    fn slice_at(&self, x: f64, mut r: Interval, projected: bool) -> Result<Interval> {
        for &[a, b, c] in &self.planes {
            if !projected || b != 0. {
                linear(&mut r, b, a.mul_add(x, c))?
            }
        }
        for &(t, g) in &self.cones {
            if projected && t[1] == 0. && g[1][1] == 0. {
                continue;
            }
            let b = g[1][0].mul_add(x, g[1][2]);
            let c = g[0][0].mul_add(x, 2. * g[0][2]).mul_add(x, g[2][2]);
            quadratic(&mut r, [g[1][1], b, c], t[1], t[0].mul_add(x, t[2]))?;
        }
        Ok(r)
    }
    fn domain(&self, mut r: Interval, other: Interval) -> Result<Interval> {
        let mut planes = self.planes.clone();
        if other.lo.is_finite() {
            planes.push([0., 1., -other.lo])
        }
        if other.hi.is_finite() {
            planes.push([0., -1., other.hi])
        }
        for &[a, b, c] in &planes {
            if b == 0. {
                linear(&mut r, a, c)?
            }
            if b > 0. {
                for &[d, e, f] in &planes {
                    if e < 0. {
                        let [u, _, w] = eliminate([a, b, c], [d, e, f]);
                        linear(&mut r, u, w)?
                    }
                }
            }
        }
        for &(t, g) in &self.cones {
            let a = g[1][1];
            if a > 0. {
                continue;
            }
            let axial = |i: usize| t[1] * g[1][i] - a * t[i];
            let (h, k) = (axial(0), axial(2));
            if a == 0. {
                if t[1] == 0. {
                    quadratic(&mut r, [g[0][0], g[0][2], g[2][2]], t[0], t[2])?
                } else if h == 0. && k == 0. {
                    quadratic(&mut r, [g[0][0], g[0][2], g[2][2]], 0., 0.)?
                } else {
                    linear(&mut r, h, k)?
                }
            } else {
                let p = |i: usize, j: usize| g[1][i] * g[1][j] - a * g[i][j];
                quadratic(&mut r, [p(0, 0), p(0, 2), p(2, 2)], h, k)?
            }
        }
        checked(r)
    }
    pub(super) fn project(&self, r: Interval, other: Interval) -> Result<Interval> {
        let domain = self.domain(r, other)?;
        let vertical = |sign: f64| {
            self.planes.iter().all(|t| sign * t[1] >= 0.)
                && self
                    .cones
                    .iter()
                    .all(|(t, g)| sign * t[1] >= 0. && g[1][1] >= 0.)
        };
        if self.cones.is_empty()
            || other.hi == INF && vertical(1.)
            || other.lo == -INF && vertical(-1.)
        {
            return Ok(domain);
        }
        let gap = |x| -> Result<f64> {
            match self.slice(x, other) {
                Ok(v) => Ok(v.hi - v.lo),
                Err(Infeasible) => Ok(-INF),
                Err(e) => Err(e),
            }
        };
        let bracket = |start: f64, sign: f64| -> Result<f64> {
            let mut step = start.abs().max(1.);
            let mut previous = match gap(start) {
                Err(Unresolved) if start == domain.lo || start == domain.hi => -INF,
                v => v?,
            };
            loop {
                let x = sign.mul_add(step, start);
                if !x.is_finite() {
                    return Err(Unresolved);
                }
                let current = gap(x)?;
                if current >= 0. || current <= previous {
                    return Ok(x);
                }
                previous = current;
                step *= 2.;
            }
        };
        let (mut l, mut h) = match (domain.lo.is_finite(), domain.hi.is_finite()) {
            (true, true) => (domain.lo, domain.hi),
            (true, false) => (domain.lo, bracket(domain.lo, 1.)?),
            (false, true) => (bracket(domain.hi, -1.)?, domain.hi),
            (false, false) => (bracket(0., -1.)?, bracket(0., 1.)?),
        };
        let mut w = l.midpoint(h);
        if gap(w)? < 0. {
            if gap(l).is_ok_and(|v| v >= 0.) {
                w = l
            } else if gap(h).is_ok_and(|v| v >= 0.) {
                w = h
            } else {
                for _ in 0..2048 {
                    w = l.midpoint(h);
                    if w == l || w == h || gap(w)? >= 0. {
                        break;
                    }
                    let (a, b) = (l.midpoint(w), w.midpoint(h));
                    let (fa, fb) = (gap(a)?, gap(b)?);
                    if fa <= fb {
                        l = a
                    }
                    if fb <= fa {
                        h = b
                    }
                }
                let v = gap(w)?;
                if v < 0. {
                    let s = self.slice(w, other)?;
                    return Err(
                        if -v > 128. * f64::EPSILON * s.lo.abs().max(s.hi.abs()).max(1.) {
                            Infeasible
                        } else {
                            Unresolved
                        },
                    );
                }
            }
        }
        let edge = |mut outer: f64| -> Result<f64> {
            let edge_limit = outer;
            let feasible = |x| match gap(x) {
                Ok(v) => Ok(v >= 0.),
                Err(Unresolved)
                    if x == domain.lo
                        || x == domain.hi
                        || (x - edge_limit).abs() <= 64. * f64::EPSILON * edge_limit.abs() =>
                {
                    Ok(false)
                }
                Err(e) => Err(e),
            };
            if feasible(outer)? {
                return Ok(outer);
            }
            let mut inner = w;
            loop {
                let m = inner.midpoint(outer);
                if m == inner || m == outer {
                    return Ok(inner);
                }
                if feasible(m)? { inner = m } else { outer = m }
            }
        };
        let bound = |limit: f64| -> Result<f64> {
            if limit.is_finite() {
                return edge(limit);
            }
            let sign = limit.signum();
            let mut ray = self.clone();
            for t in &mut ray.planes {
                t[2] = 0.
            }
            for (t, g) in &mut ray.cones {
                t[2] = 0.;
                g[2] = [0.; 3];
                for a in g {
                    a[2] = 0.
                }
            }
            let dy = Interval {
                lo: if other.lo.is_finite() { 0. } else { -INF },
                hi: if other.hi.is_finite() { 0. } else { INF },
            };
            match ray.slice(sign, dy) {
                Ok(v) if v.lo <= v.hi => return Ok(limit),
                Ok(_) | Err(Infeasible) => (),
                Err(e) => return Err(e),
            }
            let mut step = w.abs().max(1.);
            loop {
                let outer = sign.mul_add(step, w);
                if !outer.is_finite() {
                    return Err(Unresolved);
                }
                if gap(outer)? < 0. {
                    return edge(outer);
                }
                step *= 2.;
            }
        };
        Ok(Interval {
            lo: bound(domain.lo)?,
            hi: bound(domain.hi)?,
        })
    }
}
pub(super) fn checked(r: Interval) -> Result<Interval> {
    if r.lo > r.hi {
        if r.lo.next_down() <= r.hi.next_up()
            || r.lo - r.hi <= 16. * f64::EPSILON * r.lo.abs().max(r.hi.abs())
        {
            return Err(Unresolved);
        }
        return Err(Infeasible);
    }
    Ok(r)
}
pub(super) fn eliminate(a: Affine, b: Affine) -> Affine {
    std::array::from_fn(|i| {
        let p = a[1] * b[i];
        (-b[1]).mul_add(a[i], p) + a[1].mul_add(b[i], -p)
    })
}
