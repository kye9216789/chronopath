use crate::{Error, finite};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    pub lower: f64,
    pub upper: f64,
}
impl Bounds {
    pub fn new(lower: f64, upper: f64) -> Result<Self, Error> {
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(Error::InvalidInput);
        }
        Ok(Self { lower, upper })
    }
    pub(crate) fn extended(lower: f64, upper: f64) -> Result<Self, Error> {
        if lower <= upper && lower < f64::INFINITY && upper > f64::NEG_INFINITY {
            Ok(Self { lower, upper })
        } else {
            Err(Error::InvalidInput)
        }
    }
    fn validate(self) -> Result<(), Error> {
        Self::new(self.lower, self.upper).map(|_| ())
    }
    pub fn contains(self, value: f64) -> bool {
        self.lower <= value && value <= self.upper
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Joint {
    pub tangent: f64,
    pub curvature: f64,
    pub velocity: Bounds,
    pub acceleration: Bounds,
}

#[derive(Debug, Clone, Copy)]
pub struct Torque {
    pub inertia: f64,
    pub quadratic: f64,
    pub bias: f64,
    pub limits: Bounds,
}

#[derive(Debug, Clone, Copy)]
pub struct Row {
    pub a: f64,
    pub b: f64,
    pub bounds: Bounds,
}
impl Row {
    pub(crate) fn accepts(self, x: f64, u: f64) -> bool {
        let b = self.b * x;
        let v = self.a.mul_add(u, b);
        let scale = b.abs().max((self.a * u).abs()).max(1.);
        let tol = 1e-9 * scale;
        v.is_finite()
            && tol.is_finite()
            && v >= self.bounds.lower - tol
            && v <= self.bounds.upper + tol
    }

    pub fn new(a: f64, b: f64, bounds: Bounds) -> Result<Self, Error> {
        bounds.validate()?;
        Self::extended(a, b, bounds)?.check_constant()
    }
    pub(crate) fn extended(a: f64, b: f64, bounds: Bounds) -> Result<Self, Error> {
        if !a.is_finite() || !b.is_finite() {
            return Err(Error::InvalidInput);
        }
        Ok(Self { a, b, bounds })
    }
    pub(crate) fn check_constant(self) -> Result<Self, Error> {
        if self.a == 0. && self.b == 0. && !self.bounds.contains(0.) {
            return Err(Error::Infeasible);
        }
        Ok(self)
    }
}

pub fn rows(joints: &[Joint], torques: &[Torque]) -> Result<Vec<Row>, Error> {
    node_rows(joints, torques, false)
}

pub(crate) fn node_rows(
    joints: &[Joint],
    torques: &[Torque],
    stop: bool,
) -> Result<Vec<Row>, Error> {
    if joints.is_empty() {
        return Err(Error::InvalidInput);
    }
    let mut result = Vec::new();
    for &j in joints {
        j.velocity.validate()?;
        let acceleration = Row::new(j.tangent, j.curvature, j.acceleration)?;
        if let Some(row) = velocity_row(j.tangent, j.velocity, stop)? {
            result.push(row);
        }
        result.push(acceleration);
    }
    append_torques(&mut result, torques)?;
    Ok(result)
}
pub(crate) fn velocity_row(
    tangent: f64,
    velocity: Bounds,
    stop: bool,
) -> Result<Option<Row>, Error> {
    if stop || tangent == 0. {
        if !velocity.contains(0.) {
            return Err(Error::Infeasible);
        }
    } else {
        let l = velocity.lower / tangent;
        let r = velocity.upper / tangent;
        if (l == 0. && velocity.lower != 0.) || (r == 0. && velocity.upper != 0.) {
            return Err(Error::Numerical);
        }
        if velocity.lower < velocity.upper && l == r {
            return Err(Error::Numerical);
        }
        let lo = l.min(r).max(0.);
        let hi = l.max(r);
        if hi < 0. {
            return Err(Error::Infeasible);
        }
        let square = |v: f64| {
            let x = finite(v * v)?;
            if v != 0. && !x.is_normal() {
                return Err(Error::Numerical);
            }
            Ok(x)
        };
        return Ok(Some(Row::new(
            0.,
            1.,
            Bounds::new(square(lo)?, square(hi)?)?,
        )?));
    }
    Ok(None)
}
pub(crate) fn append_torques(result: &mut Vec<Row>, torques: &[Torque]) -> Result<(), Error> {
    for &t in torques {
        t.limits.validate()?;
        if !t.bias.is_finite() {
            return Err(Error::InvalidInput);
        }
        let bounds = Bounds::new(
            finite(t.limits.lower - t.bias)?,
            finite(t.limits.upper - t.bias)?,
        )?;
        if t.limits.lower < t.limits.upper && bounds.lower == bounds.upper {
            return Err(Error::Numerical);
        }
        result.push(Row::new(t.inertia, t.quadratic, bounds)?);
    }
    Ok(())
}
