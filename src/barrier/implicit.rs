//! Implicit derivative of the stationary point at fixed grid and μ.
use super::*;
use crate::grid::q;

#[derive(Debug, PartialEq)]
pub enum Error {
    Forward(Failure),
    NotConverged(Status),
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
        if p.status != Status::Converged || p.scaled_residual > Options::default().tolerance {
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
                blocks.push(Block { i, mixed });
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
    pub fn jvp(&self, d: &Parameters) -> Result<Profile, Error> {
        if d.fixed.len() != self.p.x.len() || d.rows.len() != self.blocks.len() {
            return Err(Error::Domain);
        }
        let mut rhs = vec![0.; d.fixed.len()];
        for (i, &v) in d.fixed.iter().enumerate() {
            checked(v)?;
            if v != 0. && !self.grid.fixed[i].is_some_and(|x| x > 0.) {
                return Err(Error::Domain);
            }
        }
        for (block, row) in self.blocks.iter().zip(&d.rows) {
            for (k, m) in block.mixed.iter().enumerate() {
                for (&a, &b) in m.iter().zip(row) {
                    rhs[block.i + k] -= a * checked(b)?;
                }
            }
        }
        for (i, c) in self.cross.iter().enumerate() {
            for k in 0..2 {
                rhs[i + k] -= c[k] * d.fixed[i + 1 - k];
            }
        }
        let mut x = self.h.solve(&rhs)?.direction;
        let mut seconds = 0.;
        for (i, v) in x.iter_mut().enumerate() {
            *v = checked(*v + d.fixed[i])?;
            seconds += *v * self.time[i];
        }
        let u = x
            .windows(2)
            .zip(&self.grid.spans)
            .map(|(w, h)| checked((w[1] - w[0]) / h))
            .collect::<Result<_, _>>()?;
        Ok(Profile {
            x,
            u,
            seconds: checked(seconds)?,
        })
    }
}

impl Linearization<'_> {
    /// Pull back a scalar loss on (x,u,T). Locked coordinates return zero.
    pub fn vjp(&self, loss: &Profile) -> Result<Parameters, Error> {
        let n = self.p.x.len();
        if loss.x.len() != n || loss.u.len() != n - 1 {
            return Err(Error::Domain);
        }
        let mut rhs = loss.x.clone();
        checked(loss.seconds)?;
        for (r, &g) in rhs.iter_mut().zip(&self.time) {
            *r = checked(checked(*r)? + loss.seconds * g)?;
        }
        for (i, (&w, &span)) in loss.u.iter().zip(&self.grid.spans).enumerate() {
            let t = checked(checked(w)? / span)?;
            rhs[i] = checked(rhs[i] - t)?;
            rhs[i + 1] = checked(rhs[i + 1] + t)?;
        }
        let mut out = self.zeros();
        for (i, f) in self.grid.fixed.iter().enumerate() {
            if let Some(x) = f {
                if *x > 0. {
                    out.fixed[i] = rhs[i];
                }
                rhs[i] = 0.;
            }
        }
        let lambda = self.h.solve(&rhs)?.direction;
        for (b, row) in self.blocks.iter().zip(&mut out.rows) {
            for (k, m) in b.mixed.iter().enumerate() {
                for (r, &a) in row.iter_mut().zip(m) {
                    *r = checked(*r - lambda[b.i + k] * a)?;
                }
            }
        }
        for (i, c) in self.cross.iter().enumerate() {
            for k in 0..2 {
                let r = &mut out.fixed[i + 1 - k];
                *r = checked(*r - lambda[i + k] * c[k])?;
            }
        }
        Ok(out)
    }
}
