pub use grid::PreparedBounded;
mod grid;
mod projection;
mod solve;
mod terminal;

use crate::barrier::Options;
pub use crate::cone::Interval;
use Status::{InvalidInput, NumericalFailure, Unresolved};
use solve::Problem;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok = 0,
    InvalidInput = 1,
    Infeasible = 2,
    BoundaryOnly = 3,
    Unbounded = 4,
    Unresolved = 5,
    NonConverged = 6,
    NumericalFailure = 7,
}
type Result<T> = std::result::Result<T, Status>;
const INF: f64 = f64::INFINITY;
const POS: Interval = Interval { lo: 0., hi: INF };

#[derive(Debug, Clone)]
pub struct Layout {
    h: Vec<f64>,
    rows: Vec<[i32; 4]>,
    m: usize,
    d: usize,
    options: Options,
    squared: bool,
}

impl Layout {
    pub fn new(h: &[f64], m: usize, rows: &[[i32; 4]], options: Options) -> Result<Self> {
        let n = h.len().checked_add(1).ok_or(InvalidInput)?;
        let k = rows.len().checked_sub(m).ok_or(InvalidInput)?;
        if n < 2
            || n > i32::MAX as usize
            || rows.len() > i32::MAX as usize
            || h.iter().any(|v| !v.is_finite() || *v <= 0.)
            || !options.mu.is_finite()
            || options.mu <= 0.
            || !options.tolerance.is_finite()
            || options.tolerance <= 0.
            || options.max_iterations == 0
            || options.max_iterations > u32::MAX as usize
        {
            return Err(InvalidInput);
        }
        let mut r = 0i32;
        for (j, &[i, s, b, c]) in rows.iter().enumerate() {
            if i < 0
                || !(0..=3).contains(&s)
                || (if s < 2 {
                    i as usize >= n - 1
                } else {
                    i as usize != n - 1
                })
                || c < 0
                || b != r
                || (j < m && c != 0)
                || (j != 0 && j != m && rows[j - 1][..2] > rows[j][..2])
            {
                return Err(InvalidInput);
            }
            r = r.checked_add(c).ok_or(InvalidInput)?;
        }
        let d = 4u64 + 4 * m as u64 + 3 * (k as u64 + r as u64);
        if d.max(5 * n as u64 - 1) > u32::MAX as u64
            || d.max(5 * n as u64 - 1) > isize::MAX as u64 / 8
        {
            return Err(InvalidInput);
        }
        Ok(Self {
            h: h.to_vec(),
            m,
            rows: rows.to_vec(),
            options,
            d: d as usize,
            squared: false,
        })
    }
    pub fn input_width(&self) -> usize {
        self.d
    }
    pub fn output_width(&self) -> usize {
        2 * (self.h.len() + 1)
    }
    pub fn state_width(&self) -> usize {
        5 * (self.h.len() + 1) - 1
    }
    pub fn descriptors(&self) -> &[[i32; 4]] {
        &self.rows
    }
    pub fn spans(&self) -> &[f64] {
        &self.h
    }
    pub fn linear_count(&self) -> usize {
        self.m
    }
    pub fn options(&self) -> Options {
        self.options
    }
    pub fn squared_endpoints(&self) -> bool {
        self.squared
    }
    fn batch(&self, p: &[f64]) -> Result<usize> {
        let b = p.len() / self.d;
        if b == 0
            || b > u32::MAX as usize
            || b * self.d != p.len()
            || b > (isize::MAX as usize / 8) / self.state_width()
        {
            return Err(InvalidInput);
        }
        Ok(b)
    }
}

#[derive(Debug)]
pub struct Batch {
    pub y: Vec<f64>,
    pub status: Vec<i32>,
    pub state: Vec<f64>,
}
#[derive(Debug)]
pub struct Products {
    pub out: Vec<f64>,
    pub product_status: Vec<i32>,
}

pub fn solve_batch(layout: &Layout, p: &[f64]) -> Result<Batch> {
    let b = layout.batch(p)?;
    let (w, s) = (layout.output_width(), layout.state_width());
    let mut batch = Batch {
        y: vec![f64::NAN; b * w],
        status: vec![0; b],
        state: vec![0.; b * s],
    };
    for (j, lane) in p.chunks_exact(layout.d).enumerate() {
        let result = Problem::new(layout, lane).and_then(|problem| problem.solve());
        match result {
            Ok((y, state)) => {
                batch.y[j * w..][..w].copy_from_slice(&y);
                batch.state[j * s..][..s].copy_from_slice(&state);
            }
            Err(e) => batch.status[j] = e as i32,
        }
    }
    Ok(batch)
}

pub fn products_batch(
    layout: &Layout,
    p: &[f64],
    state: &[f64],
    status: &[i32],
    mode: i32,
    seed: &[f64],
) -> Result<Products> {
    let b = layout.batch(p)?;
    let s = layout.state_width();
    let (a, w) = match mode {
        1 => (layout.d, layout.output_width()),
        2 => (layout.output_width(), layout.d),
        _ => return Err(InvalidInput),
    };
    if status.len() != b
        || state.len() != s * b
        || seed.len() != a * b
        || status.iter().any(|v| !(0..=7).contains(v))
    {
        return Err(InvalidInput);
    }
    let mut products = Products {
        out: vec![0.; b * w],
        product_status: status.to_vec(),
    };
    for (j, lane) in p.chunks_exact(layout.d).enumerate() {
        if status[j] != 0 {
            continue;
        }
        let result = Problem::new(layout, lane)
            .and_then(|problem| problem.product(&state[j * s..][..s], mode, &seed[j * a..][..a]));
        match result {
            Ok(v) => products.out[j * w..][..w].copy_from_slice(&v),
            Err(_) => products.product_status[j] = NumericalFailure as i32,
        }
    }
    Ok(products)
}

type Affine = [f64; 3];
fn value([a, b, c]: Affine, x: f64, y: f64) -> f64 {
    a.mul_add(x, b.mul_add(y, c))
}
#[derive(Clone)]
struct Face {
    t: Affine,
    z: Vec<Affine>,
    soc: bool,
    equality: bool,
    partials: Vec<(usize, usize, Affine)>,
    physical: Option<Physical>,
}
#[derive(Clone)]
struct Physical {
    h: f64,
    side: usize,
    t: Affine,
    z: Vec<Affine>,
}

impl Face {
    fn plane(t: Affine) -> Self {
        Self {
            t,
            z: vec![],
            soc: false,
            equality: false,
            partials: vec![],
            physical: None,
        }
    }
    fn projection_plane(&self, row: Option<usize>) -> Affine {
        let fallback = row.map_or(self.t, |i| self.z[i]);
        if let Some(p) = &self.physical {
            let [a, b, c] = row.map_or(p.t, |i| p.z[i]);
            if a != 0. {
                let mut t = [-a, a, c * p.h];
                t[p.side] = b.mul_add(p.h, t[p.side]);
                if t.iter().all(|v| v.is_finite()) && (c == 0. || t[2] != 0.) {
                    return t;
                }
            }
        }
        fallback
    }
    fn eval(&self, x: f64, y: f64) -> (f64, Vec<f64>, f64) {
        let (t, z) = if let Some(p) = &self.physical {
            let u = (y - x) / p.h;
            let v = if p.side == 0 { x } else { y };
            let eval = |[a, b, c]: Affine| a.mul_add(u, b * v) + c;
            (eval(p.t), p.z.iter().copied().map(eval).collect::<Vec<_>>())
        } else {
            (
                value(self.t, x, y),
                self.z.iter().map(|&a| value(a, x, y)).collect(),
            )
        };
        let norm = z.iter().fold(0f64, |n, &v| n.hypot(v));
        (t, z, norm)
    }
    fn from_row(layout: &Layout, p: &[f64], j: usize, sign: f64) -> Result<Self> {
        let [i, s, b, c] = layout.rows[j].map(|v| v as usize);
        let soc = j >= layout.m;
        let start = 4 + 4 * layout.m;
        let q = if soc {
            start + 3 * (j - layout.m)
        } else {
            4 + 4 * j
        };
        let rhs = q + if sign > 0. || soc { 2 } else { 3 };
        let z0 = start + 3 * (layout.rows.len() - layout.m) + 3 * b;
        let mut row = crate::cone::ConeRow {
            a: sign * p[q],
            b: sign * p[q + 1],
            rhs: -sign * p[rhs],
            p: p[z0..z0 + 3 * c]
                .chunks_exact(3)
                .map(|r| [r[0], r[1], r[2]])
                .collect(),
        };
        if ![row.a, row.b, row.rhs]
            .iter()
            .chain(row.p.iter().flatten())
            .all(|a| a.is_finite())
            || s == 2 && (row.a != 0. || row.p.iter().any(|z| z[0] != 0.))
        {
            return Err(InvalidInput);
        }
        let scale = row.normalize();
        let h = layout.h.get(i).copied().unwrap_or(1.);
        let transform = |[a, b, c]: Affine| {
            if s == 3 {
                return [b, a, c];
            }
            if s == 2 {
                return [0., b, c];
            }
            let mut v = [-a / h, a / h, c];
            v[s] += b;
            v
        };
        let raw = [row.a, row.b, row.rhs];
        if s < 2
            && std::iter::once(&raw).chain(&row.p).any(|&[a, b, _]| {
                let slope = a / h;
                (a != 0. && slope == 0.)
                    || (b != 0. && transform([a, b, 0.])[0] + transform([a, b, 0.])[1] == 0.)
            })
        {
            return Err(Unresolved);
        }
        let mut face = Self::plane(transform(raw));
        face.soc = soc;
        face.equality = !soc && p[q + 2] == p[q + 3];
        face.z = row.p.iter().copied().map(transform).collect();
        if s < 2 {
            face.physical = Some(Physical {
                h,
                side: s,
                t: raw,
                z: row.p,
            })
        }
        for (slot, k, weight) in [(q, 0, sign), (q + 1, 1, sign), (rhs, 2, -sign)] {
            let mut v = [0.; 3];
            v[k] = weight * scale;
            face.partials.push((slot, 0, transform(v)));
        }
        for l in 0..3 * c {
            let mut v = [0.; 3];
            v[l % 3] = scale;
            face.partials.push((z0 + l, 1 + l / 3, transform(v)));
        }
        if !face
            .t
            .iter()
            .chain(face.z.iter().flatten())
            .all(|v| v.is_finite())
        {
            return Err(Unresolved);
        }
        Ok(face)
    }
}
