//! Implicit derivative of the stationary point at fixed grid and μ.
use super::*;
mod wide;
use crate::grid::q;
use wide::{Wide, export};

const CANCELLATION_BITS: i64 = 8;

#[derive(Debug, PartialEq)]
pub enum Error {
    Forward(Failure),
    NotConverged(Status),
    /// Forward tolerance met, but the derivative residual limit was exceeded.
    InsufficientAccuracy,
    Domain,
    Range,
}
impl From<Failure> for Error {
    fn from(e: Failure) -> Self {
        Self::Forward(e)
    }
}

/// Row order is stage-major, then insertion order. Columns are a,b,lower,upper.
#[derive(Debug, Clone)]
pub struct Parameters {
    pub rows: Vec<[f64; 4]>,
    /// Squared-speed coordinates. Free nodes and zero stops are masked.
    pub fixed: Vec<f64>,
}
#[derive(Debug, Clone)]
pub struct Profile {
    pub x: Vec<f64>,
    pub u: Vec<f64>,
    pub seconds: f64,
}
/// Two free stationarity equations against four row parameters.
struct Block {
    row: crate::physical::Row,
    i: usize,
    mixed: [[f64; 4]; 2],
    at: usize,
    opposite: Option<f64>,
}

impl Block {
    fn scaled_tangent(&self, k: usize, da: f64, db: f64, scale: Wide) -> Option<Wide> {
        let row = self.row;
        if row.a == 0. {
            return None;
        }
        let [_, b, low, high] = self.mixed[k];
        let residual = Wide::difference_of_products(row.a, db, row.b, da) * b;
        let lower = Wide::of(low) * row.bounds.lower * da;
        let upper = Wide::of(high) * row.bounds.upper * da;
        let limit = scale * row.a;
        if limit.larger(residual) && limit.larger(lower) && limit.larger(upper) {
            Some((residual - (lower + upper)) / row.a)
        } else {
            None
        }
    }

    #[cold]
    fn endpoint_tangent(&self, k: usize, da: f64, db: f64, span: f64, x: &[f64]) -> Option<Wide> {
        let signed_da = if self.at == 1 { da } else { -da };
        let (slope, residual) = Wide::quotient(signed_da, span);
        let endpoint = Wide::of(db) + slope + residual;
        if !endpoint.loses_bits(Wide::of(db), CANCELLATION_BITS) {
            return None;
        }
        let [_, b, low, high] = self.mixed[k];
        let opposite = if k == self.at {
            (Wide::of(low) + Wide::of(high)) * x[self.i + 1 - k]
        } else {
            Wide::of(self.opposite?)
        };
        let selected = endpoint * b;
        let mixed = selected + opposite * signed_da / span;
        if mixed.loses_bits(selected, CANCELLATION_BITS)
            && let Some(scaled) = self.scaled_tangent(k, da, db, selected)
        {
            return Some(scaled);
        }
        Some(mixed)
    }
}

/// Immutable pairing of the grid, final solution and final Hessian.
pub type Linearization<'a> = OwnedLinearization;
pub struct OwnedLinearization {
    fixed: Vec<Option<f64>>,
    spans: Vec<f64>,
    p: Solution,
    h: Equilibrated,
    blocks: Vec<Block>,
    // Entry k multiplies the fixed coordinate opposite free side k.
    cross: Vec<[f64; 2]>,
    time: Vec<f64>,
}

fn checked(v: f64) -> Result<f64, Error> {
    if v == 0. || v.is_normal() {
        Ok(v)
    } else {
        Err(Error::Range)
    }
}
pub struct Solved {
    grid: Grid,
    solution: Solution,
}

impl Solved {
    pub fn assess(&self, target: f64) -> crate::budget::Budget {
        self.grid.assess(&self.solution, target)
    }
    pub fn solution(&self) -> &Solution {
        &self.solution
    }

    pub fn linearize(&self) -> Result<OwnedLinearization, Error> {
        self.grid.linearize_solution(self.solution.clone())
    }
}

impl Grid {
    pub fn prepare(self, options: Options) -> Result<Solved, Failure> {
        let solution = self.barrier(options)?;
        Ok(Solved {
            grid: self,
            solution,
        })
    }

    pub fn linearize(&self, options: Options) -> Result<Linearization<'_>, Error> {
        self.linearize_solution(self.barrier(options)?)
    }

    fn linearize_solution(&self, p: Solution) -> Result<OwnedLinearization, Error> {
        if p.scaled_residual > Options::default().tolerance && p.status == Status::Converged {
            return Err(Error::InsufficientAccuracy);
        }
        if p.status != Status::Converged {
            return Err(Error::NotConverged(p.status));
        }
        let model = Problem::new(self).map_err(Failure::from)?;
        let newton = Newton::new(&model, p.mu)?;
        let s = newton.slacks(&p.x).ok_or(Error::Domain)?;
        let h = Equilibrated::new(&newton.system(&p.x, &s)?)?;
        let mut time = vec![0.; p.x.len()];
        let mut cross = vec![[0.; 2]; self.spans.len()];
        let mut blocks = Vec::new();
        for (i, &span) in self.spans.iter().enumerate() {
            let x = [p.x[i], p.x[i + 1]];
            let v = x.map(f64::sqrt);
            let sum = v[0] + v[1];
            for k in 0..2 {
                if x[k] == 0. {
                    continue;
                }
                let g = 0.5 * (span / sum) / sum / v[k];
                if !g.is_normal() {
                    return Err(Error::Range);
                }
                time[i + k] = checked(time[i + k] - g)?;
                if self.fixed[i + k].is_none() && v[1 - k] > 0. && self.fixed[i + 1 - k].is_some() {
                    cross[i][k] = checked(g / v[1 - k] / sum)?;
                }
            }
            for r in &self.stages[i] {
                let at = match r.at {
                    Endpoint::Left => 0,
                    Endpoint::Right => 1,
                };
                let u = (q(x[1]) - q(x[0])) / q(span);
                let y = q(r.row.a) * &u + q(r.row.b) * q(x[at]);
                let l = &y - q(r.bounds().lower);
                let t = q(r.bounds().upper) - &y;
                let actual = r.value(x[0], x[1]).map_err(|_| Error::Range)?;
                for (exact, fp) in [
                    (&l, actual - r.bounds().lower),
                    (&t, r.bounds().upper - actual),
                ] {
                    if !fp.is_normal()
                        || fp <= 0.
                        || number(exact).map_err(|_| Error::Range)? <= 0.
                        || (number(exact).map_err(|_| Error::Range)? / fp - 1.).abs()
                            > f64::EPSILON.sqrt()
                    {
                        return Err(Error::Domain);
                    }
                }
                let da = [-q(1.) / q(span), q(1.) / q(span)];
                let db = [q((at == 0) as u8 as f64), q((at == 1) as u8 as f64)];
                let c = [0, 1].map(|k| q(r.row.a) * &da[k] + q(r.row.b) * &db[k]);
                let w = q(p.mu) / &t - q(p.mu) / &l;
                let low = q(p.mu) / &l / &l;
                let high = q(p.mu) / &t / &t;
                let curvature = &low + &high;
                let mut mixed = [[0.; 4]; 2];
                let mut opposite = None;
                for k in 0..2 {
                    if self.fixed[i + k].is_some() {
                        continue;
                    }
                    let a = &curvature * &c[k];
                    let entries = [
                        &a * &u + &w * &da[k],
                        &a * q(x[at]) + &w * &db[k],
                        -&low * &c[k],
                        -&high * &c[k],
                    ];
                    for (out, value) in mixed[k].iter_mut().zip(entries) {
                        *out = number(&value).map_err(|_| Error::Range)?;
                    }
                    if k != at {
                        let signed_span = if at == 1 { span } else { -span };
                        let state = Wide::of(mixed[k][1]);
                        let difference = Wide::of(mixed[k][0]) * signed_span - state;
                        if difference.loses_bits(state, CANCELLATION_BITS - 2) {
                            opposite = number(&(-&a * q(x[k]) - &w)).ok();
                        }
                    }
                    if self.fixed[i + 1 - k].is_some_and(|z| z > 0.) {
                        cross[i][k] = checked(
                            cross[i][k] + number(&(&a * &c[1 - k])).map_err(|_| Error::Range)?,
                        )?;
                    }
                }
                blocks.push(Block {
                    row: r.row,
                    i,
                    mixed,
                    at,
                    opposite,
                });
            }
        }
        Ok(OwnedLinearization {
            fixed: self.fixed.clone(),
            spans: self.spans.clone(),
            p,
            h,
            blocks,
            cross,
            time,
        })
    }
}

impl OwnedLinearization {
    pub fn solution(&self) -> &Solution {
        &self.p
    }
    pub fn condition(&self) -> f64 {
        self.h.condition
    }
    pub fn zeros(&self) -> Parameters {
        Parameters {
            rows: vec![[0.; 4]; self.blocks.len()],
            fixed: vec![0.; self.p.x.len()],
        }
    }
    /// Export each of x, u and time with at most one binary64 epsilon
    /// times its group peak in final conversion error.
    pub fn jvp(&self, d: &Parameters) -> Result<Profile, Error> {
        if d.fixed.len() != self.p.x.len() || d.rows.len() != self.blocks.len() {
            return Err(Error::Domain);
        }
        let mut rhs = vec![Wide::default(); d.fixed.len()];
        for (i, &v) in d.fixed.iter().enumerate() {
            checked(v)?;
            if v != 0. && !self.fixed[i].is_some_and(|x| x > 0.) {
                return Err(Error::Domain);
            }
        }
        for (block, row) in self.blocks.iter().zip(&d.rows) {
            let [da, db, dl, du] = *row;
            for &v in row {
                checked(v)?;
            }
            let span = self.spans[block.i];
            for (k, &[a, b, low, high]) in block.mixed.iter().enumerate() {
                let state_term = Wide::of(db) * b;
                let mut mixed = Wide::of(da) * a + state_term;
                if mixed.loses_bits(state_term, CANCELLATION_BITS)
                    && let Some(tangent) = block.endpoint_tangent(k, da, db, span, &self.p.x)
                {
                    mixed = tangent;
                }
                let r = &mut rhs[block.i + k];
                *r = *r - mixed - Wide::of(dl) * low - Wide::of(du) * high;
            }
        }
        for (i, c) in self.cross.iter().enumerate() {
            for k in 0..2 {
                rhs[i + k] = rhs[i + k] - Wide::of(d.fixed[i + 1 - k]) * c[k];
            }
        }
        let mut x = self.h.sensitivity(&rhs)?;
        let mut seconds = Wide::default();
        for (i, v) in x.iter_mut().enumerate() {
            *v = *v + Wide::of(d.fixed[i]);
            seconds = seconds + *v * self.time[i];
        }
        let u: Vec<_> = x
            .windows(2)
            .zip(&self.spans)
            .map(|(w, &h)| (w[1] - w[0]) / h)
            .collect();
        Ok(Profile {
            x: export(&x)?,
            u: export(&u)?,
            seconds: export(&[seconds])?[0],
        })
    }

    #[cold]
    fn loss_partial(&self, loss: &Profile, i: usize) -> Wide {
        let edge = |j: usize| Wide::quotient(loss.u[j], self.spans[j]);
        let (left, left_error) = i.checked_sub(1).map(edge).unwrap_or_default();
        let (right, right_error) = if i < loss.u.len() {
            edge(i)
        } else {
            Default::default()
        };
        let (edges, edge_error) = left.add_with_error(Wide::default() - right);
        let (state, state_error) =
            Wide::of(loss.x[i]).add_with_error(Wide::of(loss.seconds) * self.time[i]);
        (state + edges) + ((left_error - right_error) + edge_error + state_error)
    }

    /// Pull back a scalar loss on (x,u,T). Locked coordinates return zero.
    /// Final conversion is checked separately for each parameter column
    /// and the prescribed-node vector, as for JVP.
    pub fn vjp(&self, loss: &Profile) -> Result<Parameters, Error> {
        let n = self.p.x.len();
        if loss.x.len() != n || loss.u.len() != n - 1 {
            return Err(Error::Domain);
        }
        let time = Wide::of(checked(loss.seconds)?);
        let mut rhs = Vec::with_capacity(n);
        let mut incoming = Wide::default();
        for (i, (&v, &g)) in loss.x.iter().zip(&self.time).enumerate() {
            let outgoing = match loss.u.get(i) {
                Some(&w) => Wide::of(checked(w)?) / self.spans[i],
                None => Wide::default(),
            };
            let state = Wide::of(checked(v)?) + time * g;
            let mut total = state + incoming - outgoing;
            if total.loses_bits(incoming, CANCELLATION_BITS)
                || total.loses_bits(outgoing, CANCELLATION_BITS)
            {
                total = self.loss_partial(loss, i);
            }
            rhs.push(total);
            incoming = outgoing;
        }
        let mut fixed = vec![Wide::default(); n];
        for (i, f) in self.fixed.iter().enumerate() {
            if let Some(x) = f {
                if *x > 0. {
                    fixed[i] = rhs[i];
                }
                rhs[i] = Wide::default();
            }
        }
        let lambda = self.h.sensitivity(&rhs)?;
        let mut out = self.zeros();
        for j in 0..4 {
            let column: Vec<_> = self
                .blocks
                .iter()
                .map(|b| {
                    Wide::default() - lambda[b.i] * b.mixed[0][j] - lambda[b.i + 1] * b.mixed[1][j]
                })
                .collect();
            for (row, v) in out.rows.iter_mut().zip(export(&column)?) {
                row[j] = v;
            }
        }
        for (i, c) in self.cross.iter().enumerate() {
            for k in 0..2 {
                let r = &mut fixed[i + 1 - k];
                *r = *r - lambda[i + k] * c[k];
            }
        }
        out.fixed = export(&fixed)?;
        Ok(out)
    }
}
