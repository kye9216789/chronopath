use super::{Affine, Failure::Unsupported, I, Result, interval};

pub type Bounds = [f64; 2];
pub type Bound = Bounds;
pub type Vector = [Bound; 3];
pub type Matrix = [Vector; 3];

#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub offset_m: Vector,
    pub rotation: [[i8; 3]; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct JointJet {
    pub q: Bounds,
    pub q_s: Bounds,
    pub q_ss: Bounds,
}

#[derive(Debug)]
pub struct SerialChain<'a> {
    pub joints: &'a [Frame],
    pub cup: Frame,
    pub gravity_world_m_s2: Vector,
    pub mass_kg: Bounds,
}

#[derive(Debug)]
pub struct Kinematics {
    pub child_to_parent: Vec<Matrix>,
    pub r_wc: Matrix,
    pub p_w: Vector,
    pub p_s: Vector,
    pub p_ss: Vector,
    pub cup_xyz_newtons: [Affine; 3],
}

const ZERO: I = I(0., 0.);
const ONE: I = I(1., 1.);

fn bounds(x: I) -> Bounds {
    [x.0, x.1]
}

fn neg(x: I) -> I {
    I(-x.1, -x.0)
}

fn unit_range(x: I) -> I {
    I(x.0.max(-1.), x.1.min(1.))
}

pub(crate) fn sin_cos(q: I) -> Result<(I, I)> {
    interval(bounds(q))?;
    if q.0 < -8. || q.1 > 8. {
        return Err(Unsupported);
    }
    if q == ZERO {
        return Ok((ZERO, ONE));
    }
    let mid = I::point((q.0 + q.1) * 0.5)?;
    let delta = q.sub(mid)?;
    let radius = delta.1.max(-delta.0);
    let t = mid.div_positive(I::point(8.)?)?;
    let minus_square = neg(t.mul(t)?);
    let (mut s, mut c) = (ONE, ONE);
    for k in (1..=10).rev() {
        let n = 2 * k;
        s = ONE.add(
            minus_square
                .mul(s)?
                .div_positive(I::point((n * (n + 1)) as f64)?)?,
        )?;
        c = ONE.add(
            minus_square
                .mul(c)?
                .div_positive(I::point((n * (n - 1)) as f64)?)?,
        )?;
    }
    const TAYLOR_REMAINDER: I = I(-2e-20, 2e-20);
    s = t.mul(s)?.add(TAYLOR_REMAINDER)?;
    c = c.add(TAYLOR_REMAINDER)?;
    for _ in 0..3 {
        let sc = s.mul(c)?;
        (s, c) = (
            unit_range(sc.add(sc)?),
            unit_range(c.mul(c)?.sub(s.mul(s)?)?),
        );
    }
    let spread = I(-radius, radius);
    Ok((unit_range(s.add(spread)?), unit_range(c.add(spread)?)))
}

#[derive(Clone, Copy)]
struct Jet {
    value: I,
    d: I,
    dd: I,
}

impl Jet {
    const fn fixed(value: I) -> Self {
        Self {
            value,
            d: ZERO,
            dd: ZERO,
        }
    }

    fn neg(self) -> Self {
        Self {
            value: neg(self.value),
            d: neg(self.d),
            dd: neg(self.dd),
        }
    }

    fn add(self, rhs: Self) -> Result<Self> {
        Ok(Self {
            value: self.value.add(rhs.value)?,
            d: self.d.add(rhs.d)?,
            dd: self.dd.add(rhs.dd)?,
        })
    }

    fn mul(self, rhs: Self) -> Result<Self> {
        let cross = self.d.mul(rhs.d)?;
        Ok(Self {
            value: self.value.mul(rhs.value)?,
            d: self.d.mul(rhs.value)?.add(self.value.mul(rhs.d)?)?,
            dd: self
                .dd
                .mul(rhs.value)?
                .add(self.value.mul(rhs.dd)?)?
                .add(cross.add(cross)?)?,
        })
    }
}

type Rotation = [[Jet; 3]; 3];
const Z: Jet = Jet::fixed(ZERO);
const O: Jet = Jet::fixed(ONE);
const IDENTITY: Rotation = [[O, Z, Z], [Z, O, Z], [Z, Z, O]];

fn values(r: Rotation) -> Matrix {
    r.map(|row| row.map(|v| bounds(v.value)))
}

impl JointJet {
    fn rotation(self) -> Result<Rotation> {
        let d = interval(self.q_s)?;
        let dd = interval(self.q_ss)?;
        let (s, c) = sin_cos(interval(self.q)?)?;
        let d2 = d.mul(d)?;
        let sine = Jet {
            value: s,
            d: c.mul(d)?,
            dd: c.mul(dd)?.sub(s.mul(d2)?)?,
        };
        let cosine = Jet {
            value: c,
            d: neg(s.mul(d)?),
            dd: neg(s.mul(dd)?.add(c.mul(d2)?)?),
        };
        Ok([[cosine, sine.neg(), Z], [sine, cosine, Z], [Z, Z, O]])
    }
}

impl Frame {
    fn compose(self, local: Rotation) -> Result<Rotation> {
        let mut out = [[Z; 3]; 3];
        for (row, dest) in self.rotation.iter().zip(&mut out) {
            if row.iter().map(|&x| i32::from(x).pow(2)).sum::<i32>() != 1 {
                return Err(Unsupported);
            }
            let col = row.iter().position(|&x| x != 0).ok_or(Unsupported)?;
            *dest = if row[col] == 1 {
                local[col]
            } else {
                local[col].map(Jet::neg)
            };
        }
        let [[a, b, c], [d, e, f], [g, h, i]] = self.rotation;
        if a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g) != 1 {
            return Err(Unsupported);
        }
        Ok(out)
    }
}

fn advance(r: &mut Rotation, p: &mut [Jet; 3], offset: Vector, relative: Rotation) -> Result<()> {
    let [x, y, z] = offset;
    let t = [interval(x)?, interval(y)?, interval(z)?];
    for (row, origin) in r.iter_mut().zip(p) {
        let mut next = [Z; 3];
        for ((axis, shift), local) in row.iter().zip(t).zip(relative) {
            *origin = origin.add(axis.mul(Jet::fixed(shift))?)?;
            for (entry, factor) in next.iter_mut().zip(local) {
                *entry = entry.add(axis.mul(factor)?)?;
            }
        }
        for entry in &mut next {
            entry.value = unit_range(entry.value);
        }
        *row = next;
    }
    Ok(())
}

impl SerialChain<'_> {
    pub fn enclose(&self, jets: &[JointJet]) -> Result<Kinematics> {
        let mass = interval(self.mass_kg)?;
        if mass.0 <= 0. || jets.is_empty() || self.joints.len() != jets.len() {
            return Err(Unsupported);
        }
        let [gx, gy, gz] = self.gravity_world_m_s2;
        let gravity = [interval(gx)?, interval(gy)?, interval(gz)?];
        let mut r = IDENTITY;
        let mut p = [Z; 3];
        let mut child_to_parent = Vec::with_capacity(jets.len());
        for (frame, jet) in self.joints.iter().zip(jets) {
            let relative = frame.compose(jet.rotation()?)?;
            child_to_parent.push(values(relative));
            advance(&mut r, &mut p, frame.offset_m, relative)?;
        }
        advance(
            &mut r,
            &mut p,
            self.cup.offset_m,
            self.cup.compose(IDENTITY)?,
        )?;
        let force = |col: usize| -> Result<Affine> {
            let (mut a, mut b, mut c) = (ZERO, ZERO, ZERO);
            for ((row, position), g) in r.iter().zip(p).zip(gravity) {
                let axis = row[col].value;
                a = a.add(axis.mul(position.d)?)?;
                b = b.add(axis.mul(position.dd)?)?;
                c = c.sub(axis.mul(g)?)?;
            }
            Ok(Affine {
                u: bounds(mass.mul(a)?),
                x: bounds(mass.mul(b)?),
                bias: bounds(mass.mul(c)?),
            })
        };
        Ok(Kinematics {
            child_to_parent,
            r_wc: values(r),
            p_w: p.map(|v| bounds(v.value)),
            p_s: p.map(|v| bounds(v.d)),
            p_ss: p.map(|v| bounds(v.dd)),
            cup_xyz_newtons: [force(0)?, force(1)?, force(2)?],
        })
    }
}

#[cfg(test)]
mod tests;
