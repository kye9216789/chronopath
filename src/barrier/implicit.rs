//! Implicit derivative of the stationary point at fixed grid and μ.
use super::*;
mod wide;
use crate::grid::q;
use wide::{Wide, export};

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
    i: usize,
    mixed: [[f64; 4]; 2],
    at: usize,
    gap: Option<f64>,
}
/// Immutable pairing of the grid, final solution and final Hessian.
pub struct Linearization<'a> {
    grid: &'a Grid,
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
impl Grid {
    pub fn linearize(&self, options: Options) -> Result<Linearization<'_>, Error> {
        let p = self.barrier(options)?;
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
                    if self.fixed[i + 1 - k].is_some_and(|z| z > 0.) {
                        cross[i][k] = checked(
                            cross[i][k] + number(&(&a * &c[1 - k])).map_err(|_| Error::Range)?,
                        )?;
                    }
                }
                blocks.push(Block {
                    i,
                    mixed,
                    at,
                    gap: number(&w).ok(),
                });
            }
        }
        Ok(Linearization {
            grid: self,
            p,
            h,
            blocks,
            cross,
            time,
        })
    }
}

impl Linearization<'_> {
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
            if v != 0. && !self.grid.fixed[i].is_some_and(|x| x > 0.) {
                return Err(Error::Domain);
            }
        }
        for (block, row) in self.blocks.iter().zip(&d.rows) {
            let [da, db, dl, du] = *row;
            for &v in row {
                checked(v)?;
            }
            let span = self.grid.spans[block.i];
            let signed_da = if block.at == 1 { da } else { -da };
            for (k, &[a, b, low, high]) in block.mixed.iter().enumerate() {
                let state_term = Wide::of(db) * b;
                let mut mixed = Wide::of(da) * a + state_term;
                if mixed.loses_eight_bits(state_term)
                    && signed_da.is_sign_negative() != db.is_sign_negative()
                    && let Some(gap) = if k == block.at { Some(0.) } else { block.gap }
                {
                    let (slope, residual) = Wide::quotient(signed_da, span);
                    let endpoint = Wide::of(db) + slope + residual;
                    let state = self.p.x[block.i + 1 - block.at];
                    let opposite = (Wide::of(low) + Wide::of(high)) * state - Wide::of(gap);
                    if endpoint.loses_eight_bits(Wide::of(db)) {
                        mixed = endpoint * b + opposite * signed_da / span;
                    }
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
            .zip(&self.grid.spans)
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
        let edge = |j: usize| Wide::quotient(loss.u[j], self.grid.spans[j]);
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
                Some(&w) => Wide::of(checked(w)?) / self.grid.spans[i],
                None => Wide::default(),
            };
            let state = Wide::of(checked(v)?) + time * g;
            let mut total = state + incoming - outgoing;
            if total.loses_eight_bits(incoming) || total.loses_eight_bits(outgoing) {
                total = self.loss_partial(loss, i);
            }
            rhs.push(total);
            incoming = outgoing;
        }
        let mut fixed = vec![Wide::default(); n];
        for (i, f) in self.grid.fixed.iter().enumerate() {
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
