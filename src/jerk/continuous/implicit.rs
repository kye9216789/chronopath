use super::{
    band::{Band, Factor},
    bernstein::{Clock, Jet},
    solve::System,
    *,
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Interior,
    Left,
    Right,
}
#[derive(Clone, Debug)]
pub struct Trajectory {
    pub knots_t: Vec<f64>,
    pub local_seconds: Vec<[f64; 6]>,
    pub sides: Vec<Side>,
    pub velocity: Vec<f64>,
    pub acceleration: Vec<f64>,
}
#[derive(Clone, Default)]
pub(super) struct Row(Vec<(usize, f64)>, std::collections::HashMap<usize, usize>);
impl Row {
    pub fn add(&mut self, i: usize, a: f64) {
        if a == 0. {
            return;
        }
        if let Some(&pos) = self.1.get(&i) {
            self.0[pos].1 += a
        } else {
            self.1.insert(i, self.0.len());
            self.0.push((i, a))
        }
    }
    fn dot(&self, x: &[f64]) -> f64 {
        self.0.iter().fold(0., |v, &(i, a)| a.mul_add(x[i], v))
    }
    fn scatter(&self, a: f64, y: &mut [f64]) {
        for &(i, t) in &self.0 {
            y[i] = a.mul_add(t, y[i])
        }
    }
    fn merge(&mut self, b: &Self, k: f64) {
        for &(i, a) in &b.0 {
            self.add(i, k * a)
        }
    }
}
pub(super) fn powers(ds: f64, [v, a, h, w, b]: [f64; 5], l: f64) -> [f64; 6] {
    [
        l,
        v,
        a * 0.5,
        (10. * ds - h * (6. * v + 4. * w) + h * h * (0.5 * b - 1.5 * a)) / h.powi(3),
        (-15. * ds + h * (8. * v + 7. * w) + h * h * (1.5 * a - b)) / h.powi(4),
        (6. * ds - h * (3. * v + 3. * w) + h * h * 0.5 * (b - a)) / h.powi(5),
    ]
}
pub(super) struct Maps {
    pub a: Vec<Row>,
    pub c: Vec<Row>,
    pub time: Vec<(usize, f64, f64)>,
    pub hours: Vec<usize>,
}
impl Maps {
    fn local(&mut self, s: &Spec, i: usize, out: usize, y: Jet) {
        for (t, &g) in y.g.iter().enumerate() {
            if let Some(id) = s.spans[i].ids[t] {
                self.a[id].add(out, g)
            } else if let Some(id) = s.boundary(i, t) {
                self.c[out].add(id, g)
            }
        }
    }
}
pub(super) fn outputs(s: &Spec, x: &[f64], z: &[f64]) -> (Trajectory, Vec<f64>, Maps) {
    let mut tr = Trajectory {
        knots_t: vec![0.],
        local_seconds: vec![],
        sides: vec![],
        velocity: vec![],
        acceleration: vec![],
    };
    let mut y = vec![0.; s.output_len()];
    let mut maps = Maps {
        a: vec![Row::default(); s.width],
        c: vec![Row::default(); y.len()],
        time: vec![(0, 0., 0.); y.len()],
        hours: vec![],
    };
    for (i, p) in s.spans.iter().enumerate() {
        let local = s.local(i, x, z);
        tr.velocity.push(local[0]);
        tr.acceleration.push(local[1]);
        if i + 1 == s.spans.len() {
            tr.velocity.push(local[3]);
            tr.acceleration.push(local[4])
        }
        let mut c = powers(p.r - p.l, local, p.l);
        if local[3] == 0. {
            verify::round_terminal(&mut c, y[0], y[0] + z[p.h], local[4] == 0.)
        }
        tr.local_seconds.push(c);
        y[0] += z[p.h];
        tr.knots_t.push(y[0]);
        maps.hours.push(p.h);
    }
    let m = s.samples();
    let half = m / 2;
    let mut cursor = 0;
    for t in 0..=m {
        let sample = t == m;
        let f = if sample {
            s.fraction
        } else {
            (t % half) as f64 / (2 * (half - 1)) as f64 + if t >= half { 0.5 } else { 0. }
        };
        let time = f * y[0];
        let left = t == half - 1 || f == 1.;
        if sample {
            cursor = 0
        }
        while cursor + 1 < s.spans.len()
            && (tr.knots_t[cursor + 1] < time || (!left && tr.knots_t[cursor + 1] == time))
        {
            cursor += 1
        }
        let i = cursor;
        let p = &s.spans[i];
        let local = s.local(i, x, z);
        let h = local[2];
        let r = if time == tr.knots_t[i + 1] {
            1.
        } else {
            (time - tr.knots_t[i]) / h
        };
        tr.sides.push(if time == tr.knots_t[i + 1] {
            Side::Left
        } else if time == tr.knots_t[i] {
            Side::Right
        } else {
            Side::Interior
        });
        let [mut pos, v, a, k, snap] = Clock::new(local, p.r - p.l, s.degree).state(r, p.l);
        if r == 1. {
            pos.v = p.r
        }
        let piece = s
            .breaks
            .partition_point(|&b| b <= pos.v)
            .saturating_sub(1)
            .min(s.breaks.len() - 2);
        let offset = pos - Jet::constant(s.breaks[piece]);
        let mut emit = |maps: &mut Maps, out: usize, val: Jet, rate: f64| {
            y[out] = val.v;
            maps.local(s, i, out, val);
            maps.a[p.h].add(out, -r * rate);
            maps.time[out] = (i, f, rate);
        };
        if !sample {
            emit(&mut maps, 1 + t, v * v, 2. * v.v * a.v);
            emit(&mut maps, 1 + m + t, a, k.v)
        }
        for j in 0..s.d {
            let ids = s.coeff(piece, j);
            let c = ids.map(|id| x[id]);
            let out = 1 + 2 * m + t * s.d + j;
            let basis = if sample {
                [
                    Jet::constant(1.),
                    offset,
                    offset * offset,
                    offset * offset * offset,
                ]
            } else {
                [
                    Jet::default(),
                    k,
                    v * a * 6. + offset * k * 2.,
                    v * v * v * 6. + offset * v * a * 18. + offset * offset * k * 3.,
                ]
            };
            let mut val = Jet::default();
            for u in 0..=s.degree {
                val = val + basis[u] * c[u]
            }
            let q = c[1] + offset.v * (2. * c[2] + 3. * c[3] * offset.v);
            let qq = 2. * c[2] + 6. * c[3] * offset.v;
            let rate = if sample {
                q * v.v
            } else {
                q * snap.v + qq * (4. * v.v * k.v + 3. * a.v * a.v) + 36. * c[3] * v.v * v.v * a.v
            };
            emit(&mut maps, out, val, rate);
            for u in 0..=s.degree {
                maps.c[out].add(ids[u], basis[u].v)
            }
        }
    }
    (tr, y, maps)
}
pub(super) struct Products {
    h: Band,
    f: Factor,
    maps: Maps,
    b: Vec<Row>,
    a: Vec<Row>,
    mixed: Vec<Row>,
}
impl Products {
    pub fn build(
        s: &Spec,
        x: &[f64],
        z: &[f64],
        maps: Maps,
        diag: &mut Diagnostics,
    ) -> Option<Self> {
        let sys = System::evaluate(s, x, z, s.mu, true)?;
        let f = sys.h.factor(0., Some(s))?;
        diag.condition = f.condition(false);
        diag.scaled_condition = f.condition(true);
        diag.min_pivot = f.pivots.iter().map(|p| p.d).fold(f64::INFINITY, f64::min);
        if !diag.condition.is_finite()
            || !diag.scaled_condition.is_finite()
            || diag.condition.max(diag.scaled_condition) > 1e12
        {
            return None;
        }
        let reduce = |rows: &[Row]| {
            let mut out = vec![Row::default(); rows.len()];
            for (i, row) in rows.iter().enumerate() {
                out[i].merge(row, f.scale[i])
            }
            for p in &f.pivots[..f.reduced] {
                let row = std::mem::take(&mut out[p.i]);
                for &(j, l) in &p.edges {
                    out[j].merge(&row, -l)
                }
                out[p.i] = row;
            }
            out
        };
        let a = reduce(&maps.a);
        let b = reduce(&sys.mixed);
        if a.iter()
            .chain(&b)
            .chain(&maps.c)
            .any(|r| r.0.iter().any(|(_, v)| !v.is_finite()))
        {
            return None;
        }
        Some(Self {
            h: sys.h,
            f,
            maps,
            b,
            a,
            mixed: sys.mixed,
        })
    }
    pub fn apply(&self, v: &[f64], transpose: bool, m: usize) -> Option<Vec<f64>> {
        let mut y = vec![0.; m];
        let f = &self.f;
        let maps = &self.maps;
        let (input, output, original) = if transpose {
            (&self.a, &self.b, &maps.a)
        } else {
            (&self.b, &self.a, &self.mixed)
        };
        let mut prefix = vec![0.; maps.hours.len() + 1];
        let mut time = vec![0.; f.scale.len()];
        if transpose {
            for (i, c) in maps.c.iter().enumerate() {
                c.scatter(v[i], &mut y);
                let (j, frac, rate) = maps.time[i];
                prefix[j] -= rate * v[i];
                *prefix.last_mut()? += frac * rate * v[i];
            }
            let mut t = prefix[maps.hours.len()] + v[0];
            for (i, &id) in maps.hours.iter().enumerate().rev() {
                time[id] = t;
                t += prefix[i]
            }
        } else {
            for (out, c) in y.iter_mut().zip(&maps.c) {
                *out = c.dot(v)
            }
        }
        let rhs: Vec<_> = original
            .iter()
            .zip(&time)
            .map(|(r, t)| r.dot(v) + t)
            .collect();
        for (x, e) in time.iter_mut().zip(&f.scale) {
            *x *= e
        }
        for p in &f.pivots[..f.reduced] {
            for &(j, l) in &p.edges {
                time[j] -= l * time[p.i]
            }
        }
        let mut sol: Vec<_> = input.iter().zip(&time).map(|(r, t)| r.dot(v) + t).collect();
        for p in &f.pivots[..f.reduced] {
            sol[p.i] /= p.d
        }
        f.solve_tail(&mut sol, f.reduced);
        for (row, &x) in output.iter().zip(&sol) {
            row.scatter(-x, &mut y)
        }
        for p in f.pivots[..f.reduced].iter().rev() {
            for &(j, l) in &p.edges {
                sol[p.i] = (-l).mul_add(sol[j], sol[p.i])
            }
        }
        for (x, e) in sol.iter_mut().zip(&f.scale) {
            *x *= e
        }
        let r = self.h.residual(&rhs, &sol);
        if f.error(&rhs, &sol, &r)? > 64. * f64::EPSILON {
            let (dx, _) = f.refined(&self.h, &r)?;
            for (i, (t, d)) in sol.iter_mut().zip(dx).enumerate() {
                *t += d;
                if transpose {
                    self.mixed[i].scatter(-d, &mut y)
                } else {
                    maps.a[i].scatter(-d, &mut y)
                }
            }
            if f.error(&rhs, &sol, &self.h.residual(&rhs, &sol))? > 64. * f64::EPSILON {
                return None;
            }
        }
        if !transpose {
            for (i, &id) in maps.hours.iter().enumerate() {
                prefix[i + 1] = prefix[i] - sol[id]
            }
            let total = *prefix.last()?;
            y[0] = total;
            for (out, &(j, frac, rate)) in y.iter_mut().zip(&maps.time) {
                *out += rate * (frac * total - prefix[j])
            }
        }
        Some(y)
    }
}
