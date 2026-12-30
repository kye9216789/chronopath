use super::{bernstein::choose, *};
use std::ops::{Add, Mul, Sub};
#[derive(Clone, Copy, Debug)]
struct I(f64, f64);
fn point(x: f64) -> I {
    I(x, x)
}
impl I {
    fn valid(self) -> bool {
        self.0.is_finite() && self.1.is_finite() && self.0 <= self.1
    }
    fn outside(self, l: f64) -> bool {
        self.valid() && (self.0 > l || self.1 < -l)
    }
    fn within(self, l: f64) -> bool {
        self.valid() && self.0 >= -l && self.1 <= l
    }
    fn reciprocal(self) -> Self {
        Self(self.1.recip().next_down(), self.0.recip().next_up())
    }
}
impl Add for I {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        if b.0 == 0. && b.1 == 0. {
            return self;
        }
        if self.0 == 0. && self.1 == 0. {
            return b;
        }
        Self((self.0 + b.0).next_down(), (self.1 + b.1).next_up())
    }
}
impl Sub for I {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + I(-b.1, -b.0)
    }
}
impl Mul for I {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        if !self.valid() || !b.valid() {
            return I(f64::NAN, f64::NAN);
        }
        if (self.0 == 0. && self.1 == 0.) || (b.0 == 0. && b.1 == 0.) {
            return point(0.);
        }
        if self.0 == self.1 && b.0 == b.1 {
            let p = self.0 * b.0;
            if p.abs() >= 2. * f64::MIN_POSITIVE / f64::EPSILON && self.0.mul_add(b.0, -p) == 0. {
                return point(p);
            }
        }
        let v = [self.0 * b.0, self.0 * b.1, self.1 * b.0, self.1 * b.1];
        Self(
            v.into_iter().fold(f64::INFINITY, f64::min).next_down(),
            v.into_iter().fold(f64::NEG_INFINITY, f64::max).next_up(),
        )
    }
}
fn jets(c: [f64; 4], t: I) -> [I; 3] {
    let [_, a, b, c] = c.map(point);
    [
        a + t * (point(2.) * b + point(3.) * c * t),
        point(2.) * b + point(6.) * c * t,
        point(6.) * c,
    ]
}
fn geometry(s: &Spec, x: &[f64], p: usize, j: usize, pos: I) -> [I; 3] {
    let c = s.coeff(p, j).map(|i| x[i]);
    let t = pos - point(s.breaks[p]);
    let [q, r, _] = jets(c, t);
    let [a, b, d, e] = c.map(point);
    [a + t * (b + t * (d + t * e)), q, r]
}
fn jump(left: [I; 3], right: [I; 3]) -> [I; 3] {
    std::array::from_fn(|i| right[i] - left[i])
}
fn geometry_jump(s: &Spec, x: &[f64], p: usize, j: usize) -> [I; 3] {
    let pos = point(s.breaks[p]);
    jump(geometry(s, x, p - 1, j, pos), geometry(s, x, p, j, pos))
}
pub(super) fn regular_join(s: &Spec, x: &[f64], p: usize, j: usize) -> bool {
    geometry_jump(s, x, p, j).iter().all(|v| v.within(1e-10))
}
fn compose([q, r, t]: [I; 3], u: I, a: I) -> [I; 3] {
    [q, r * u, t * u * u + r * a]
}
fn continuous(diff: [I; 3]) -> bool {
    diff.iter().all(|v| v.within(1e-9))
}
pub(super) fn necessary(s: &Spec, x: &[f64]) -> Result<(), Status> {
    let [v, a, w, b] = std::array::from_fn(|i| x[3 * s.d + i]);
    if v < 0. || w < 0. || (v == 0. && a < 0.) || (w == 0. && b > 0.) {
        return Err(Status::Infeasible);
    }
    for j in 0..s.d {
        for (k, t, u, g) in [(0, 0., v, a), (s.breaks.len() - 2, 1., w, b)] {
            let [q, r, _] = jets(s.coeff(k, j).map(|i| x[i]), point(t) - point(s.breaks[k]));
            let vel = q * point(u);
            let acc = q * point(g) + r * point(u) * point(u);
            if !vel.valid() || !acc.valid() {
                return Err(Status::InsufficientAccuracy);
            }
            if vel.outside(x[j]) || acc.outside(x[s.d + j]) {
                return Err(Status::Infeasible);
            }
        }
        if (0..s.breaks.len() - 1).all(|k| s.coeff(k, j).map(|i| x[i]) == [s.breaks[k], 1., 0., 0.])
        {
            let diff = point(v) * point(v) - point(w) * point(w);
            if diff.outside(2. * x[s.d + j]) {
                return Err(Status::Infeasible);
            }
            for (u, g, end) in [(v, a, w), (w, b, v)] {
                if g == 0. && end == 0. {
                    let speed = point(u);
                    let distance = point(8.) * speed * speed * speed;
                    let available = point(9.) * point(x[2 * s.d + j]);
                    if distance.valid() && available.valid() && distance.0 > available.1 {
                        return Err(Status::Infeasible);
                    }
                }
            }
        }
    }
    Ok(())
}
type Hull = [Vec<I>; 4];
fn controls(c: [f64; 6], time: I) -> Hull {
    std::array::from_fn(|o| {
        let n = 5 - o;
        (0..=n)
            .map(|k| {
                let mut sum = point(0.);
                let mut power = point(1.);
                for j in 0..=k {
                    let factor = (j + 1..=j + o).product::<usize>() as f64;
                    sum = sum
                        + point(c[j + o])
                            * point(factor)
                            * power
                            * point(choose(k, j))
                            * point(choose(n, j)).reciprocal();
                    power = power * time;
                }
                sum
            })
            .collect()
    })
}
fn end_position(c: [f64; 6], time: I) -> I {
    c.into_iter()
        .rev()
        .fold(point(0.), |v, k| v * time + point(k))
}
pub(super) fn round_break(c: &mut [f64; 6], start: f64, end: f64, bound: f64) {
    let time = point(end) - point(start);
    let excess = end_position(*c, time).1 - bound;
    if excess > 0. {
        c[5] = (c[5] - 2. * excess / time.0.powi(5)).next_down();
    }
}
pub(super) fn round_terminal(c: &mut [f64; 6], start: f64, end: f64, rest_acceleration: bool) {
    let time = point(end) - point(start);
    let speed = &controls(*c, time)[1];
    let deficit = (-speed[4].0 * 0.25).max(if rest_acceleration { -speed[3].0 } else { 0. });
    if deficit > 0. {
        c[4] = (c[4] + (2. * deficit) / time.0.powi(3)).next_up();
    }
}
fn split(p: &[I]) -> (Vec<I>, Vec<I>) {
    let mut t = p.to_vec();
    let mut l = Vec::new();
    let mut r = Vec::new();
    for n in (1..=t.len()).rev() {
        l.push(t[0]);
        r.push(t[n - 1]);
        for i in 0..n - 1 {
            t[i] = (t[i] + t[i + 1]) * point(0.5)
        }
    }
    r.reverse();
    (l, r)
}
fn certify(
    s: &Spec,
    x: &[f64],
    pieces: &std::ops::RangeInclusive<usize>,
    h: &Hull,
    depth: u32,
    budget: &mut usize,
) -> bool {
    if *budget == 0 || h.iter().flatten().any(|v| !v.valid()) {
        return false;
    }
    *budget -= 1;
    let [pos, u, a, k] = h.each_ref().map(|v| {
        v.iter().fold(I(f64::INFINITY, f64::NEG_INFINITY), |t, p| {
            I(t.0.min(p.0), t.1.max(p.1))
        })
    });
    let piece = |v| {
        s.breaks
            .partition_point(|&b| b <= v)
            .saturating_sub(1)
            .min(s.breaks.len() - 2)
    };
    let mut ok = true;
    for p in piece(pos.0).max(*pieces.start())..=piece(pos.1).min(*pieces.end()) {
        for j in 0..s.d {
            if p > *pieces.start() && pos.0 <= s.breaks[p] {
                ok &= continuous(compose(geometry_jump(s, x, p, j), u, a));
            }
            let [q, r, t] = jets(s.coeff(p, j).map(|i| x[i]), pos - point(s.breaks[p]));
            let values = [
                q * u,
                r * u * u + q * a,
                t * u * u * u + point(3.) * r * u * a + q * k,
            ];
            for (o, v) in values.into_iter().enumerate() {
                if !v.valid() {
                    return false;
                }
                ok &= v.within(x[o * s.d + j]);
            }
        }
    }
    if ok {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let mut l: Hull = Default::default();
    let mut r: Hull = Default::default();
    for i in 0..4 {
        (l[i], r[i]) = split(&h[i])
    }
    certify(s, x, pieces, &l, depth - 1, budget) && certify(s, x, pieces, &r, depth - 1, budget)
}
pub fn verify(s: &Spec, x: &[f64], duration: f64, tr: &Trajectory) -> bool {
    let n = s.grid.len();
    if s.validate(x).is_err()
        || tr.knots_t.len() != n
        || tr.local_seconds.len() != n - 1
        || tr.velocity.len() != n
        || tr.acceleration.len() != n
        || tr.knots_t[0] != 0.
        || tr.knots_t[n - 1] != duration
        || !finite(&tr.knots_t)
        || !finite(&tr.velocity)
        || !finite(&tr.acceleration)
    {
        return false;
    }
    if [
        tr.velocity[0],
        tr.acceleration[0],
        tr.velocity[n - 1],
        tr.acceleration[n - 1],
    ] != x[3 * s.d..3 * s.d + 4]
        || s.stops
            .iter()
            .any(|&i| tr.velocity[i] != 0. || tr.acceleration[i] != 0.)
    {
        return false;
    }
    for (i, p) in s.spans.iter().enumerate() {
        let c = tr.local_seconds[i];
        let time = point(tr.knots_t[i + 1]) - point(tr.knots_t[i]);
        if !finite(&c) || time.0 <= 0. {
            return false;
        }
        let hull = controls(c, time);
        let [v, a, w, b] = [
            tr.velocity[i],
            tr.acceleration[i],
            tr.velocity[i + 1],
            tr.acceleration[i + 1],
        ];
        if v < 0. || w < 0. || c[0] != p.l || c[1] != v || 2. * c[2] != a {
            return false;
        }
        for (o, end) in [p.r, w, b].into_iter().enumerate() {
            if !(*hull[o].last().unwrap() - point(end)).within(1e-9) {
                return false;
            }
        }
        if let Some(next) = s.spans.get(i + 1) {
            let last = *p.pieces.end();
            let first = *next.pieces.start();
            let pos = end_position(c, time);
            if !pos.valid()
                || pos.1 > s.breaks[last + 1]
                || (last > *p.pieces.start() && pos.0 < s.breaks[last])
            {
                return false;
            }
            let u = *hull[1].last().unwrap();
            let acc = *hull[2].last().unwrap();
            for j in 0..s.d {
                let left = compose(geometry(s, x, last, j, pos), u, acc);
                let right = compose(geometry(s, x, first, j, point(p.r)), point(w), point(b));
                if !continuous(jump(left, right)) {
                    return false;
                }
            }
        }
        let structural = [
            v == 0.,
            v == 0. && a == 0.,
            false,
            w == 0. && b == 0.,
            w == 0.,
        ];
        for (t, ctrl) in hull[1].iter().enumerate() {
            if structural[t] {
                if !ctrl.within(1e-9) || (t >= 3 && ctrl.0 < 0.) {
                    return false;
                }
            } else if ctrl.0 < 0. {
                return false;
            }
        }
        if !certify(s, x, &p.pieces, &hull, 24, &mut 8192) {
            return false;
        }
    }
    true
}
