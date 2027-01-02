use super::{Affine, I, Result, Unsupported, interval};

pub type Bound = [f64; 2];
pub type Vector = [Bound; 3];
pub type Matrix = [Vector; 3];

#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub child_to_parent: Matrix,
    pub q_s: Bound,
    pub q_ss: Bound,
}

#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub mass_kg: Bound,
    pub com_m: Vector,
    pub inertia_at_com_kg_m2: Matrix,
}

#[derive(Clone, Copy, Debug)]
pub enum Passive {
    None,
    MatchedViscousCancellation { damping_nm_s_per_rad: Bound },
    Unsupported,
}

#[derive(Clone, Copy, Debug)]
pub struct Link<'a> {
    pub parent_offset: Vector,
    pub bodies: &'a [Body],
    pub armature_kg_m2: Bound,
    pub friction_loss_nm: Bound,
    pub passive: Passive,
}

const ZERO: I = I(0., 0.);

fn nonnegative(b: Bound) -> Result<I> {
    let v = interval(b)?;
    if v.0 < 0. { Err(Unsupported) } else { Ok(v) }
}

#[derive(Clone, Copy)]
struct V([I; 3]);

impl V {
    const ZERO: Self = Self([ZERO; 3]);

    fn read([x, y, z]: Vector) -> Result<Self> {
        Ok(Self([interval(x)?, interval(y)?, interval(z)?]))
    }

    fn add(self, rhs: Self) -> Result<Self> {
        let [a, b, c] = self.0;
        let [x, y, z] = rhs.0;
        Ok(Self([a.add(x)?, b.add(y)?, c.add(z)?]))
    }

    fn scale(self, k: I) -> Result<Self> {
        let [a, b, c] = self.0;
        Ok(Self([a.mul(k)?, b.mul(k)?, c.mul(k)?]))
    }

    fn dot(self, rhs: Self) -> Result<I> {
        let [a, b, c] = self.0;
        let [x, y, z] = rhs.0;
        Ok(a.mul(x)?.add(b.mul(y)?)?.add(c.mul(z)?)?)
    }

    fn cross(self, rhs: Self) -> Result<Self> {
        let [a, b, c] = self.0;
        let [x, y, z] = rhs.0;
        Ok(Self([
            b.mul(z)?.sub(c.mul(y)?)?,
            c.mul(x)?.sub(a.mul(z)?)?,
            a.mul(y)?.sub(b.mul(x)?)?,
        ]))
    }
}

#[derive(Clone, Copy)]
struct M([V; 3]);

impl M {
    fn read([a, b, c]: Matrix) -> Result<Self> {
        Ok(Self([V::read(a)?, V::read(b)?, V::read(c)?]))
    }

    fn rotation(matrix: Matrix) -> Result<Self> {
        let r = Self::read(matrix)?;
        for v in r.0 {
            let n = v.dot(v)?;
            if n.0 > 1. || n.1 < 1. {
                return Err(Unsupported);
            }
        }
        let [a, b, c] = r.0;
        for (x, y) in a.cross(b)?.0.into_iter().zip(c.0) {
            if x.0 > y.1 || x.1 < y.0 {
                return Err(Unsupported);
            }
        }
        Ok(r)
    }

    fn inertia(matrix: Matrix) -> Result<Self> {
        let m = Self::read(matrix)?;
        for (i, row) in matrix.iter().enumerate() {
            if row[i][0] < 0. {
                return Err(Unsupported);
            }
            for (j, &entry) in row.iter().enumerate().take(i) {
                if entry != matrix[j][i] {
                    return Err(Unsupported);
                }
            }
        }
        let [a, b, c] = m.0;
        let half_trace = a.0[0].add(b.0[1])?.add(c.0[2])?.mul(I(0.5, 0.5))?;
        let mut second = m.0;
        for (i, row) in second.iter_mut().enumerate() {
            for (j, entry) in row.0.iter_mut().enumerate() {
                *entry = if i == j {
                    half_trace.sub(*entry)?
                } else {
                    ZERO.sub(*entry)?
                };
            }
            if row.0[i].1 < 0. {
                return Err(Unsupported);
            }
        }
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let off = second[i].0[j];
            if second[i].0[i].mul(second[j].0[j])?.1 < off.mul(off)?.0 {
                return Err(Unsupported);
            }
        }
        let [x, y, z] = second;
        if x.dot(y.cross(z)?)?.1 < 0. {
            return Err(Unsupported);
        }
        Ok(m)
    }

    fn apply(self, v: V) -> Result<V> {
        let [a, b, c] = self.0;
        Ok(V([a.dot(v)?, b.dot(v)?, c.dot(v)?]))
    }

    fn transpose(self) -> Self {
        Self(std::array::from_fn(|i| V(self.0.map(|row| row.0[i]))))
    }
}

#[derive(Clone, Copy)]
struct Acceleration {
    u: V,
    x: V,
    bias: V,
}

struct State {
    omega_s: V,
    alpha_x: V,
    origin: Acceleration,
}

impl State {
    fn at_offset(&self, r: V) -> Result<Acceleration> {
        let tangent = self.omega_s.cross(r)?;
        Ok(Acceleration {
            u: self.origin.u.add(tangent)?,
            x: self
                .origin
                .x
                .add(self.alpha_x.cross(r)?)?
                .add(self.omega_s.cross(tangent)?)?,
            bias: self.origin.bias,
        })
    }

    fn child(&self, offset: V, to_child: M, qs: I, qss: I) -> Result<Self> {
        let parent_spin = to_child.apply(self.omega_s)?;
        let relative = V([ZERO, ZERO, qs]);
        let a = self.at_offset(offset)?;
        Ok(Self {
            omega_s: parent_spin.add(relative)?,
            alpha_x: to_child
                .apply(self.alpha_x)?
                .add(V([ZERO, ZERO, qss]))?
                .add(parent_spin.cross(relative)?)?,
            origin: Acceleration {
                u: to_child.apply(a.u)?,
                x: to_child.apply(a.x)?,
                bias: to_child.apply(a.bias)?,
            },
        })
    }
}

#[derive(Clone, Copy)]
struct Wrench {
    force: V,
    moment: V,
}

impl Wrench {
    const ZERO: Self = Self {
        force: V::ZERO,
        moment: V::ZERO,
    };

    fn accumulate(&mut self, offset: V, force: V, moment: V) -> Result<()> {
        self.force = self.force.add(force)?;
        self.moment = self.moment.add(moment)?.add(offset.cross(force)?)?;
        Ok(())
    }
}

struct Joint {
    offset: V,
    rotation: M,
    loads: [Wrench; 3],
    rotor: [I; 3],
}

impl Joint {
    fn advance(state: &mut State, link: &Link<'_>, motion: &Motion) -> Result<Self> {
        if link.bodies.is_empty() || interval(link.friction_loss_nm)? != ZERO {
            return Err(Unsupported);
        }
        match link.passive {
            Passive::None => (),
            Passive::MatchedViscousCancellation {
                damping_nm_s_per_rad,
            } => {
                nonnegative(damping_nm_s_per_rad)?;
            }
            Passive::Unsupported => return Err(Unsupported),
        }
        let offset = V::read(link.parent_offset)?;
        let rotation = M::rotation(motion.child_to_parent)?;
        let qs = interval(motion.q_s)?;
        let qss = interval(motion.q_ss)?;
        let armature = nonnegative(link.armature_kg_m2)?;
        *state = state.child(offset, rotation.transpose(), qs, qss)?;
        let mut loads = [Wrench::ZERO; 3];
        for body in link.bodies {
            let mass = nonnegative(body.mass_kg)?;
            let com = V::read(body.com_m)?;
            let inertia = M::inertia(body.inertia_at_com_kg_m2)?;
            if mass.1 == 0.
                && inertia
                    .0
                    .iter()
                    .any(|r| r.0.iter().any(|v| v.0 > 0. || v.1 < 0.))
            {
                return Err(Unsupported);
            }
            let a = state.at_offset(com)?;
            let momentum = inertia.apply(state.omega_s)?;
            let spin = inertia
                .apply(state.alpha_x)?
                .add(state.omega_s.cross(momentum)?)?;
            loads[0].accumulate(com, a.u.scale(mass)?, momentum)?;
            loads[1].accumulate(com, a.x.scale(mass)?, spin)?;
            loads[2].accumulate(com, a.bias.scale(mass)?, V::ZERO)?;
        }
        Ok(Self {
            offset,
            rotation,
            loads,
            rotor: [armature.mul(qs)?, armature.mul(qss)?, ZERO],
        })
    }

    fn project(self, propagated: &mut [Wrench; 3]) -> Result<Affine> {
        let mut coefficients = [[0.; 2]; 3];
        for (i, child) in propagated.iter_mut().enumerate() {
            let force = self.loads[i].force.add(child.force)?;
            let moment = self.loads[i].moment.add(child.moment)?;
            let torque = moment.0[2].add(self.rotor[i])?;
            coefficients[i] = [torque.0, torque.1];
            let parent_force = self.rotation.apply(force)?;
            *child = Wrench {
                force: parent_force,
                moment: self
                    .rotation
                    .apply(moment)?
                    .add(self.offset.cross(parent_force)?)?,
            };
        }
        let [u, x, bias] = coefficients;
        Ok(Affine { u, x, bias })
    }
}

pub fn torque_nm(gravity: Vector, links: &[Link<'_>], motion: &[Motion]) -> Result<Vec<Affine>> {
    if links.is_empty() || links.len() != motion.len() {
        return Err(Unsupported);
    }
    let mut state = State {
        omega_s: V::ZERO,
        alpha_x: V::ZERO,
        origin: Acceleration {
            u: V::ZERO,
            x: V::ZERO,
            bias: V::read(gravity)?.scale(I(-1., -1.))?,
        },
    };
    let mut joints = Vec::with_capacity(links.len());
    for (link, jet) in links.iter().zip(motion) {
        joints.push(Joint::advance(&mut state, link, jet)?);
    }
    let mut propagated = [Wrench::ZERO; 3];
    let mut torques = Vec::with_capacity(links.len());
    for joint in joints.into_iter().rev() {
        torques.push(joint.project(&mut propagated)?);
    }
    torques.reverse();
    Ok(torques)
}

#[cfg(test)]
mod tests;
