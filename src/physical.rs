//! Path coordinate in m, revolute positions in rad, prismatic in m.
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
    fn validate(self) -> Result<(), Error> {
        Self::new(self.lower, self.upper).map(|_| ())
    }
    pub fn contains(self, value: f64) -> bool {
        self.lower <= value && value <= self.upper
    }
}

/// One joint's derivatives with respect to path position.
#[derive(Debug, Clone, Copy)]
pub struct Joint {
    pub tangent: f64,
    pub curvature: f64,
    pub velocity: Bounds,
    pub acceleration: Bounds,
}

/// Path-projected inverse dynamics in N m (revolute) or N (prismatic).
/// tau = inertia*u + quadratic*x + bias. Coefficients may couple joints.
#[derive(Debug, Clone, Copy)]
pub struct Torque {
    pub inertia: f64,
    pub quadratic: f64,
    pub bias: f64,
    pub limits: Bounds,
}

/// A two-sided stage constraint: bounds.lower <= a*u + b*x <= bounds.upper.
#[derive(Debug, Clone, Copy)]
pub struct Row {
    pub a: f64,
    pub b: f64,
    pub bounds: Bounds,
}
impl Row {
    pub fn new(a: f64, b: f64, bounds: Bounds) -> Result<Self, Error> {
        bounds.validate()?;
        if !a.is_finite() || !b.is_finite() {
            return Err(Error::InvalidInput);
        }
        if a == 0. && b == 0. && !bounds.contains(0.) {
            return Err(Error::Infeasible);
        }
        Ok(Self { a, b, bounds })
    }
}

/// Constraints for one sampled pose. Torque rows are optional.
pub fn rows(joints: &[Joint], torques: &[Torque]) -> Result<Vec<Row>, Error> {
    node_rows(joints, torques, false)
}

/// A locked stop has identically zero velocity. Retain its acceleration
/// and effort rows, including any touching constants.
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
